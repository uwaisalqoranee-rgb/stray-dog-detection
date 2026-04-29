# 🐕 Stray Dog Detection & Monitoring System - User Guide

## Project Overview

This project is an **AI-Driven Real-Time Stray Dog Detection and Public Safety Monitoring System** developed as a Final Year Project by **Group 6**. The system uses **YOLOv12** deep learning model for object detection, combined with a **Streamlit** dashboard for real-time visualization and analytics.

---

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Project Structure](#project-structure)
3. [Installation & Setup](#installation--setup)
4. [Running the Dashboard](#running-the-dashboard)
5. [Dashboard Features](#dashboard-features)
6. [Training the Model](#training-the-model)
7. [Dataset Preparation](#dataset-preparation)
8. [Configuration Settings](#configuration-settings)
9. [Troubleshooting](#troubleshooting)

---

## System Requirements

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended for training)
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: At least 5GB free space for model weights and datasets
- **Webcam**: USB webcam (for live detection mode)

### Software Requirements
- **Python**: Version 3.8 or higher
- **Operating System**: Windows 10/11

---

## Project Structure

```
Mini Project_Group6/
├── dashboard.py           # Main Streamlit dashboard application
├── train.py               # Model training script
├── split.py               # Dataset splitting utility (70/20/10 split)
├── data.yaml              # Dataset configuration for YOLO training
├── yolo11n.pt             # YOLOv11 nano pretrained model
├── yolo12s.pt             # YOLOv12 small pretrained model (base model)
├── runs/                  # Training outputs
│   └── detect/
│       └── stray_dog_yolo12s/
│           └── weights/
│               └── best.pt    # Trained model weights
├── realtime_detection     # Real-time detection utilities
├── reshuffle_dataset      # Dataset reshuffling utilities
└── test_model             # Model testing utilities
```

---

## Installation & Setup

### Step 1: Install Python Dependencies

Open a terminal/command prompt and navigate to the project directory:

```bash
cd "c:\Users\Benimaru Shinmon\Desktop\UPM\CCSE\SEM 7\AI\ASSIGMENT AI\Mini Project_Group6"
```

Install the required packages:

```bash
pip install streamlit opencv-python pandas numpy plotly ultralytics
```

### Step 2: Verify Model Weights

Ensure the trained model weights exist at:
```
runs/detect/stray_dog_yolo12s/weights/best.pt
```

> **Note**: If the model weights are not present, you need to train the model first. See [Training the Model](#training-the-model) section.

---

## Running the Dashboard

### Quick Start

To launch the Stray Dog Detection Dashboard, run the following command:

```bash
streamlit run dashboard.py
```

The dashboard will automatically open in your default web browser at `http://localhost:8501`.

### Alternative Launch Method

If the above command doesn't work, try:

```bash
python -m streamlit run dashboard.py
```

---

## Dashboard Features

The dashboard provides three main modes accessible from the sidebar:

### 1. 📊 Dashboard Mode (Analytics Overview)

This is the default view showing:

- **Key Metrics Row**:
  - 🔴 Stray Dogs Today - Total stray dogs detected today
  - 🟢 Accompanied Dogs Today - Dogs with owners detected
  - 📊 Detection Events Today - Total detection events
  - 📍 Current Hotspot - Location with most stray dog sightings

- **Charts & Visualizations**:
  - 📈 Detections Over Time (Last 72 Hours) - Line chart showing detection trends
  - 📍 Detections by Location - Bar chart comparing locations
  - 🗺️ Location Activity Map - Interactive map showing hotspot intensity
  - ⚠️ Recent Alerts - Latest stray dog alerts

### 2. 📹 Live Detection Mode

Real-time camera feed with AI detection:

1. Select a camera from the sidebar dropdown
2. Adjust detection parameters:
   - **Confidence Threshold** (0.1 - 1.0): Minimum confidence for detection
   - **Proximity Threshold** (50 - 500 px): Distance to determine if dog is with owner
3. Click **▶️ Start Detection** to begin
4. Click **⏹️ Stop Detection** to stop

**Detection Labels**:
- 🟢 **Green Box**: "Dog (With Owner)" - Dog within proximity of a human
- 🔴 **Red Box**: "STRAY DOG" - Dog detected without nearby human

### 3. 📋 Event Log Mode

Historical detection records with:

- **Filters**:
  - Filter by Location (multi-select)
  - Date Range selector
  - Show only stray detections checkbox

- **Statistics Summary**:
  - Total Events
  - Total Strays
  - Total Accompanied

- **Export Feature**: Download detection logs as CSV

---

## Training the Model

### Prerequisites

1. Ensure you have a CUDA-compatible GPU
2. Dataset must be prepared with images and labels (see [Dataset Preparation](#dataset-preparation))

### Training Command

```bash
python train.py
```

### Training Parameters (Configured in `train.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `epochs` | 200 | Number of training epochs |
| `imgsz` | 640 | Image size for training |
| `batch` | 8 | Batch size (reduce if memory error) |
| `device` | 0 | GPU device ID |
| `patience` | 50 | Early stopping patience |
| `augment` | True | Enable data augmentation |
| `conf` | 0.25 | Confidence threshold |

### Training Output

After training completes, the best model will be saved at:
```
runs/detect/stray_dog_yolo12s/weights/best.pt
```

---

## Dataset Preparation

### Dataset Structure

The dataset should be organized as follows:

```
Mini Project/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### Class Labels (data.yaml)

```yaml
names:
  0: stray_dog
  1: negative
nc: 2
```

- **Class 0**: `stray_dog` - Dogs detected in the image
- **Class 1**: `negative` - Persons/humans detected

### Dataset Splitting

Use `split.py` to reshuffle and split the dataset:

```bash
python split.py
```

Default split ratio: **70% Train / 20% Validation / 10% Test**

---

## Configuration Settings

### Camera Configuration

Located in `dashboard.py`:

```python
CAMERA_CONFIG = {
    0: {"name": "Camera 1", "location": "Main Entrance", "coords": (3.0273, 101.7917)},
    1: {"name": "Camera 2", "location": "Park Area", "coords": (3.0280, 101.7925)},
    2: {"name": "Camera 3", "location": "Residential Zone", "coords": (3.0265, 101.7910)},
}
```

### Detection Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PROXIMITY_THRESHOLD` | 200 px | Distance to classify dog with owner |
| `CONFIDENCE_THRESHOLD` | 0.5 | Minimum detection confidence |
| `MODEL_PATH` | `runs/detect/stray_dog_yolo12s/weights/best.pt` | Path to trained model |

---

## Troubleshooting

### Common Issues & Solutions

#### 1. "Model not found" Error
```
❌ Model not found at: runs/detect/stray_dog_yolo12s/weights/best.pt
```
**Solution**: Train the model first using `python train.py` or ensure the model weights file exists.

#### 2. Camera Not Opening
```
❌ Could not open camera
```
**Solution**: 
- Check if the webcam is properly connected
- Try a different camera index (0, 1, or 2)
- Close other applications using the camera

#### 3. CUDA Out of Memory
**Solution**: Reduce batch size in `train.py`:
```python
batch=4,  # or even lower
```

#### 4. Streamlit Not Found
**Solution**: Install Streamlit:
```bash
pip install streamlit
```

#### 5. Module Not Found Errors
**Solution**: Install missing dependencies:
```bash
pip install streamlit opencv-python pandas numpy plotly ultralytics
```

---

## Quick Reference

| Action | Command |
|--------|---------|
| Run Dashboard | `streamlit run dashboard.py` |
| Train Model | `python train.py` |
| Split Dataset | `python split.py` |

---

## Contact

**Group 6 - Final Year Project 2024**

*Stray Dog Control: AI-Driven Real-Time Detection and Public Safety Monitoring System*

---

> **Note for Evaluator**: The dashboard requires a trained YOLO model to function properly in Live Detection mode. The Dashboard mode can display sample/historical data even without a connected camera.
