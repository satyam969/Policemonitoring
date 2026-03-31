import cv2
import time
from ultralytics import YOLOWorld

class TimeMonitor:
    def __init__(self, fps, grace_period_sec=2.0):
        self.fps = fps
        self.grace_period_frames = int(grace_period_sec * fps)
        
        # Dictionary to store tracking state
        self.records = {}
    
    def update(self, current_frame_idx, active_ids):
        # Update active IDs
        for trk_id in active_ids:
            if trk_id not in self.records:
                self.records[trk_id] = {
                    'first_seen_frame': current_frame_idx,
                    'last_seen_frame': current_frame_idx,
                    'total_frames': 1,
                    'is_active': True
                }
            else:
                rec = self.records[trk_id]
                if not rec['is_active']:
                    rec['is_active'] = True
                else:
                    rec['total_frames'] += (current_frame_idx - rec['last_seen_frame'])
                rec['last_seen_frame'] = current_frame_idx
                
        # Handle grace period for missing IDs
        for trk_id, rec in self.records.items():
            if rec['is_active'] and trk_id not in active_ids:
                frames_missed = current_frame_idx - rec['last_seen_frame']
                if frames_missed > self.grace_period_frames:
                    rec['is_active'] = False
                    
    def get_time_sec(self, trk_id):
        if trk_id in self.records:
            return self.records[trk_id]['total_frames'] / self.fps
        return 0.0

def main(video_path, output_path):
    print("Initializing YOLO-World...")
    model = YOLOWorld('yolov8s-world.pt')
    
    # Define custom classes
    classes = ["traffic police officer", "police officer in white uniform", "police with reflective jacket"]
    model.set_classes(classes)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30.0
        
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    monitor = TimeMonitor(fps=fps, grace_period_sec=2.0)
    frame_idx = 0
    
    print(f"Starting tracking on {video_path}...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        
        # Run tracking
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        active_ids_this_frame = []
        
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                active_ids_this_frame.extend(track_ids)

        # Update monitoring
        monitor.update(frame_idx, active_ids_this_frame)
        
        # Draw on frame
        if results and len(results) > 0:
             boxes = results[0].boxes
             if boxes and boxes.id is not None:
                 track_ids = boxes.id.int().cpu().tolist()
                 bboxes = boxes.xyxy.cpu().numpy()
                 for idx_box, trk_id in enumerate(track_ids):
                     x1, y1, x2, y2 = map(int, bboxes[idx_box])
                     
                     time_sec = monitor.get_time_sec(trk_id)
                     label = f"ID:{trk_id} Time:{time_sec:.1f}s"
                     
                     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                     cv2.putText(frame, label, (x1, max(y1-10, 0)),
                                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        out.write(frame)
        
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    out.release()
    print("Processing complete!")
    print("\n--- Final Presence Time Report ---")
    for trk_id, rec in monitor.records.items():
        total_time_sec = rec['total_frames'] / fps
        print(f"Tracking ID: {trk_id} | Total Duration: {total_time_sec:.2f} seconds")

if __name__ == "__main__":
    main("test_video.mp4", "output_video.mp4")
