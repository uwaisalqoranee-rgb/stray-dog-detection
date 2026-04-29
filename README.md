# 🐕 Stray Dog Detection & Monitoring System

AI-driven, real-time stray dog detection and public-safety monitoring built with **YOLOv12** and **Streamlit**. The model classifies any detected dog as either **stray** (no human nearby) or **with owner** (a human is within a configurable proximity threshold).

> Final Year Project — Group 6, UPM CCSE.

---

## ✨ Features

- 📊 **Analytics dashboard** — KPIs, time-series, location bar chart, hotspot map, recent alerts.
- 📷 **Image / Video Upload** — runs the trained model on a file you upload (works in the cloud).
- 📹 **Live Webcam Detection** — real-time inference on a local USB webcam (run locally).
- 📈 **Model Performance** — confusion matrix, PR / F1 / P / R curves, training results, validation samples.
- 📋 **Event Log** — filterable detection history with CSV export.

---

## 📁 Repo Layout

```
.
├── dashboard.py                                # main Streamlit app
├── train.py                                    # YOLO training script
├── split.py                                    # dataset splitter (70/20/10)
├── data.yaml                                   # dataset config for training
├── requirements.txt                            # Python deps
├── packages.txt                                # apt deps for Streamlit Cloud
├── .streamlit/config.toml                      # Streamlit settings
├── userguide.md                                # detailed user guide
└── runs/detect/stray_dog_yolo12s/
    ├── weights/best.pt                         # trained YOLOv12s model (~19 MB)
    ├── confusion_matrix.png                    # perf artifact
    ├── confusion_matrix_normalized.png         # perf artifact
    ├── BoxPR_curve.png                         # PR curve
    ├── BoxF1_curve.png                         # F1 curve
    ├── BoxP_curve.png / BoxR_curve.png         # P, R curves
    ├── results.png / results.csv               # training metrics
    └── val_batch*_pred.jpg                     # sample predictions
```

The trained weights (`best.pt`) are committed so anyone can run inference without retraining.

---

## 🚀 Quick Start (Local)

Prerequisites: **Python 3.9+**, plus a USB webcam if you want live detection.

```bash
# 1. Clone
git clone https://github.com/<your-username>/stray-dog-detection.git
cd stray-dog-detection

# 2. Install
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# 3. Run
streamlit run dashboard.py
```

The app opens automatically at <http://localhost:8501>.

> 💡 **Local users** — to enable webcam mode, replace `opencv-python-headless` with `opencv-python` in `requirements.txt` before installing. Headless OpenCV is used by default so the same code runs on Streamlit Cloud.

---

## ☁️ Deploy to Streamlit Community Cloud (free)

1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **New app** → pick this repo → main file = `dashboard.py` → **Deploy**.
4. Streamlit installs `requirements.txt` and `packages.txt` automatically and gives you a public URL.

In the cloud version, the **Live Webcam** mode is automatically disabled with a friendly notice — visitors should use **📷 Image / Video Upload** to test the model.

### Alternative: Hugging Face Spaces

1. Create a new Space → SDK: **Streamlit**.
2. Push this repo to the Space's git remote.
3. The app builds and serves at `https://huggingface.co/spaces/<user>/<space>`.

---

## 🧠 Model

| Item | Value |
|---|---|
| Architecture | YOLOv12s (small) |
| Classes | `0: stray_dog`, `1: negative` (humans) |
| Logic | A detected dog is labeled **stray** if no human is within `PROXIMITY_THRESHOLD` pixels, otherwise **with owner**. |
| Confidence default | 0.5 (slider in sidebar) |
| Proximity default | 200 px (slider in sidebar) |

Training metrics are bundled in [`runs/detect/stray_dog_yolo12s/`](runs/detect/stray_dog_yolo12s) and visualized in the **📈 Model Performance** tab of the dashboard.

### Retraining

```bash
python train.py
```

See [`userguide.md`](userguide.md) for dataset structure and training parameters.

---

## 🐛 Troubleshooting

| Symptom | Fix |
|---|---|
| `Model not found at runs/detect/stray_dog_yolo12s/weights/best.pt` | Make sure the `runs/` folder was checked out. On clone, run `git lfs pull` if you used LFS. |
| Webcam mode shows a cloud warning | Expected on hosted apps — use Image/Video Upload, or run locally. |
| `cv2` import error on Linux | `apt install libgl1 libglib2.0-0` (already declared in `packages.txt`). |
| Video processing is slow on Streamlit Cloud | Lower the **Max frames** input in the Upload tab. Cloud CPUs are limited. |

More in [`userguide.md`](userguide.md).

---

## 📜 License

Released for academic use. See `LICENSE` if added.

---

## 👥 Credits

**Group 6** — UPM CCSE, Sem 7 AI Mini Project. Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and [Streamlit](https://streamlit.io).
