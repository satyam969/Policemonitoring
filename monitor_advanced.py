import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLOWorld

class ReIDManager:
    def __init__(self, sim_threshold=0.85):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Remove the classification head to get the 512-dim embedding
        self.encoder = nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
        self.encoder.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.global_id_counter = 1
        self.global_embeddings = {} # gid -> tensor
        self.track_to_global = {}   # trk_id -> gid
        self.sim_threshold = sim_threshold
        
    def get_embedding(self, cv2_crop):
        rgb_img = cv2.cvtColor(cv2_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        img_t = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.encoder(img_t).flatten()
            feat = feat / feat.norm(p=2) # L2 normalize
        return feat

    def get_global_id(self, trk_id, frame_crop):
        if frame_crop.size == 0 or frame_crop.shape[0] < 10 or frame_crop.shape[1] < 10:
            # Fallback if crop is invalid
            if trk_id in self.track_to_global:
                return self.track_to_global[trk_id]
            return self.global_id_counter
            
        if trk_id in self.track_to_global:
            return self.track_to_global[trk_id]
            
        emb = self.get_embedding(frame_crop)
        best_sim = -1.0
        best_gid = -1
        
        for gid, g_emb in self.global_embeddings.items():
            sim = torch.dot(emb, g_emb).item()
            if sim > best_sim:
                best_sim = sim
                best_gid = gid
                
        if best_sim > self.sim_threshold:
            # Match!
            self.track_to_global[trk_id] = best_gid
            # Moving average update
            new_emb = (self.global_embeddings[best_gid] + emb) / 2
            self.global_embeddings[best_gid] = new_emb / new_emb.norm(p=2)
            return best_gid
        else:
            # New Global ID
            new_gid = self.global_id_counter
            self.global_id_counter += 1
            self.global_embeddings[new_gid] = emb
            self.track_to_global[trk_id] = new_gid
            return new_gid

class AdvancedTimeMonitor:
    def __init__(self, fps, grace_period_sec=2.0):
        self.fps = fps
        self.grace_period_frames = int(grace_period_sec * fps)
        self.records = {} # global_id -> state
    
    def update(self, current_frame_idx, active_gids_in_roi, all_active_gids):
        # Update records for all IDs present in the frame
        for gid in all_active_gids:
            in_roi = (gid in active_gids_in_roi)
            if gid not in self.records:
                self.records[gid] = {
                    'first_seen_frame': current_frame_idx,
                    'last_seen_frame': current_frame_idx,
                    'total_frames_in_roi': 1 if in_roi else 0,
                    'is_active': in_roi
                }
            else:
                rec = self.records[gid]
                
                if in_roi:
                    # Increment time if inside the working zone
                    if rec['is_active']:
                        rec['total_frames_in_roi'] += (current_frame_idx - rec['last_seen_frame'])
                    else:
                        rec['is_active'] = True
                    rec['last_seen_frame'] = current_frame_idx
                else:
                    # Update visibility but don't add time
                    rec['last_seen_frame'] = current_frame_idx

        # Check grace periods
        for gid, rec in self.records.items():
            if rec['is_active'] and gid not in active_gids_in_roi:
                frames_missed = current_frame_idx - rec['last_seen_frame']
                if frames_missed > self.grace_period_frames:
                    rec['is_active'] = False
                    
    def get_time_sec(self, gid):
        if gid in self.records:
            return self.records[gid]['total_frames_in_roi'] / self.fps
        return 0.0

def main(video_path, output_path):
    print("Initializing Advanced Logic (YOLO-World + ReID)...")
    model = YOLOWorld('yolov8s-world.pt')
    classes = ["traffic police officer", "police officer in white uniform", "police with reflective jacket"]
    model.set_classes(classes)
    
    reid_manager = ReIDManager(sim_threshold=0.82)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None: fps = 30.0
        
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    monitor = AdvancedTimeMonitor(fps=fps, grace_period_sec=2.0)
    
    # Define ROI Polygon: typical trapezoidal road shape covering the lower center
    roi_pts = np.array([
        [int(width * 0.1), int(height * 0.95)],
        [int(width * 0.9), int(height * 0.95)],
        [int(width * 0.7), int(height * 0.4)],
        [int(width * 0.3), int(height * 0.4)]
    ], np.int32)
    
    frame_idx = 0
    print(f"Starting advanced tracking on {video_path}...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        output_frame = frame.copy()
        
        # Overlay the ROI Polygon (green translucent)
        overlay = output_frame.copy()
        cv2.fillPoly(overlay, [roi_pts], (0, 100, 0))
        cv2.addWeighted(overlay, 0.3, output_frame, 0.7, 0, output_frame)
        cv2.polylines(output_frame, [roi_pts], isClosed=True, color=(0, 255, 0), thickness=2)
        
        # Tracking
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        active_gids_in_roi = []
        all_active_gids = []
        
        if results and len(results) > 0:
             boxes = results[0].boxes
             if boxes and boxes.id is not None:
                 track_ids = boxes.id.int().cpu().tolist()
                 bboxes = boxes.xyxy.cpu().numpy()
                 
                 for idx_box, trk_id in enumerate(track_ids):
                     x1, y1, x2, y2 = map(int, bboxes[idx_box])
                     
                     # Extract crop for ReID
                     crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                     
                     # Get Global ID using crop
                     gid = reid_manager.get_global_id(trk_id, crop)
                     all_active_gids.append(gid)
                     
                     # Check ROI using bottom center
                     bottom_center = (int((x1 + x2) / 2), y2)
                     in_roi = cv2.pointPolygonTest(roi_pts, bottom_center, False) >= 0
                     
                     if in_roi:
                         active_gids_in_roi.append(gid)
                         box_color = (0, 255, 255) # Yellow when working inside ROI
                     else:
                         box_color = (0, 0, 255)   # Red when outside ROI
                     
                     time_sec = monitor.get_time_sec(gid)
                     label = f"Global ID:{gid} Time:{time_sec:.1f}s"
                     
                     cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)
                     cv2.circle(output_frame, bottom_center, 4, box_color, -1)
                     cv2.putText(output_frame, label, (x1, max(y1-10, 0)),
                                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                                 
        monitor.update(frame_idx, active_gids_in_roi, all_active_gids)
        out.write(output_frame)
        
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    out.release()
    print("Processing complete!")
    print("\n--- Final Presence Time Report (ROI Working Zone) ---")
    for gid, rec in monitor.records.items():
        total_time_sec = rec['total_frames_in_roi'] / fps
        print(f"Global Tracking ID: {gid} | Total Active Working Duration: {total_time_sec:.2f} seconds")

if __name__ == "__main__":
    main("test_video.mp4", "output_video_advanced.mp4")
