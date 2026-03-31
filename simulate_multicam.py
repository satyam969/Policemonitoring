import cv2
import numpy as np
from ultralytics import YOLOWorld
from monitor_advanced import ReIDManager, AdvancedTimeMonitor

def process_camera_stream(video_path, output_path, reid_manager, camera_name):
    # Same logic as main but returns the monitor
    model = YOLOWorld('yolov8s-world.pt')
    model.set_classes(["traffic police officer", "police officer in white uniform", "police with reflective jacket"])
    
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    monitor = AdvancedTimeMonitor(fps=fps, grace_period_sec=2.0)
    
    roi_pts = np.array([
        [int(width * 0.1), int(height * 0.95)],
        [int(width * 0.9), int(height * 0.95)],
        [int(width * 0.7), int(height * 0.4)],
        [int(width * 0.3), int(height * 0.4)]
    ], np.int32)
    
    frame_idx = 0
    print(f"\nStarting {camera_name} on {video_path}...")
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        output_frame = frame.copy()
        
        cv2.polylines(output_frame, [roi_pts], isClosed=True, color=(255, 0, 0), thickness=2)
        cv2.putText(output_frame, camera_name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
        
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        active_gids_in_roi, all_active_gids = [], []
        
        if results and len(results) > 0:
             boxes = results[0].boxes
             if boxes and boxes.id is not None:
                 track_ids = boxes.id.int().cpu().tolist()
                 bboxes = boxes.xyxy.cpu().numpy()
                 for idx_box, trk_id in enumerate(track_ids):
                     x1, y1, x2, y2 = map(int, bboxes[idx_box])
                     crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                     
                     # ByteTrack IDs reset per camera/process, we prepend camera name to isolate them
                     cam_specific_trk_id = f"{camera_name}_{trk_id}"
                     gid = reid_manager.get_global_id(cam_specific_trk_id, crop)
                     all_active_gids.append(gid)
                     
                     bottom_center = (int((x1 + x2) / 2), y2)
                     in_roi = cv2.pointPolygonTest(roi_pts, bottom_center, False) >= 0
                     
                     if in_roi:
                         active_gids_in_roi.append(gid)
                         box_color = (0, 255, 255)
                     else:
                         box_color = (0, 0, 255)
                     
                     time_sec = monitor.get_time_sec(gid)
                     label = f"GID:{gid} Time:{time_sec:.1f}s"
                     cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)
                     cv2.putText(output_frame, label, (x1, max(y1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                                 
        monitor.update(frame_idx, active_gids_in_roi, all_active_gids)
        out.write(output_frame)
        
        if frame_idx % 60 == 0:
            print(f"{camera_name} Processed {frame_idx} frames...")
            
        if frame_idx >= 150:
            break

    cap.release()
    out.release()
    print(f"--- Final Report ({camera_name}) ---")
    for gid, rec in monitor.records.items():
        print(f"{camera_name} Global Tracking ID: {gid} | Total Active Sec in ROI: {rec['total_frames_in_roi']/fps:.2f}")

if __name__ == "__main__":
    reid_manager = ReIDManager(sim_threshold=0.82)
    # Simulate Camera 1 and Camera 2 picking up the SAME scene/people but processed independently
    process_camera_stream("test_video.mp4", "cam1_output.mp4", reid_manager, "Cam1")
    process_camera_stream("test_video.mp4", "cam2_output.mp4", reid_manager, "Cam2")
