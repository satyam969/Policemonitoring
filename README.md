# Traffic Police Monitoring System

An automated computer vision pipeline built with Python, YOLO-World, and ByteTrack to detect, track, and monitor the working durations of Indian traffic police officers in road environments. 

## Features
- **Zero-Shot Detection**: Utilizes Ultralytics' YOLO-World to natively detect traffic police officers utilizing open-vocabulary prompts (no custom dataset training required).
- **Persistent Tracking**: Incorporates ByteTrack for consistent ID assignment across video frames, handling dynamic environments and temporary occlusions gracefully.
- **Time Monitoring**: Accurately tracks the duration (in seconds) that an officer is actively managing traffic, utilizing an advanced presence logic algorithm that affords brief grace periods for tracking drops.
- **Region of Interest (ROI) Filtering**: Employs polygon-based working zones to ensure officers are only timed while within designated intersection regions.
- **Multi-Camera Re-Identification (ReID)**: Leverages a PyTorch ResNet-18 feature extractor mapped to Cosine Similarity metrics to associate officers seamlessly across disparate or overlapping camera viewpoints.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/satyam969/Policemonitoring.git
   cd Policemonitoring
   ```
2. Create and activate a Virtual Environment:
   ```bash
   python -m venv venv
   # On Windows: .\venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
- Base Monitor script (Detection & Tracking): `python monitor.py`
- Advanced Monitor script (with ROI & ReID): `python monitor_advanced.py`
- Multi-Camera Tracking Simulation: `python simulate_multicam.py`
