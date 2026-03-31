import cv2
import os

video_path = r'C:\Users\satya\.gemini\antigravity\scratch\traffic_police_monitor\output_video.mp4'
output_dir = r'C:\Users\satya\.gemini\antigravity\brain\3d5c52b8-d7dc-4dfd-8375-0d9914ec31d4'

cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frames_to_extract = [int(total_frames * 0.2), int(total_frames * 0.5), int(total_frames * 0.8)]

print(f"Total frames: {total_frames}. Extracting at indices: {frames_to_extract}")

for i, f_idx in enumerate(frames_to_extract):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if ret:
        out_path = os.path.join(output_dir, f'demo_frame_{i+1}.jpg')
        cv2.imwrite(out_path, frame)
        print(f"Saved {out_path}")

cap.release()
print("Frames extracted!")
