import streamlit as st
import cv2
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import deque
import plotly.express as px
import plotly.graph_objects as go
from ultralytics import YOLO
import time
import os
import platform
import tempfile
from pathlib import Path
from PIL import Image

# ============================================
# CONFIGURATION
# ============================================
# Camera configurations with preset locations
CAMERA_CONFIG = {
    0: {"name": "Camera 1", "location": "Main Entrance", "coords": (3.0273, 101.7917)},
    1: {"name": "Camera 2", "location": "Park Area", "coords": (3.0280, 101.7925)},
    2: {"name": "Camera 3", "location": "Residential Zone", "coords": (3.0265, 101.7910)},
}

# Detection settings
PROXIMITY_THRESHOLD = 200
CONFIDENCE_THRESHOLD = 0.5
MODEL_PATH = 'runs/detect/stray_dog_yolo12s/weights/best.pt'
ARTIFACTS_DIR = Path('runs/detect/stray_dog_yolo12s')
IS_CLOUD = not platform.system() == 'Windows'  # webcam capture is Windows-only here

# ============================================
# UTILITY FUNCTIONS
# ============================================
def calculate_distance(center1, center2):
    return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)

def get_box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def process_frame(model, frame, proximity_threshold, confidence):
    """Process a single frame and return detections"""
    results = model.predict(frame, conf=confidence, verbose=False)
    
    dogs = []
    humans = []
    stray_dogs = []
    accompanied_dogs = []
    
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            coords = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            center = get_box_center(coords)
            
            if cls == 0:  # dog
                dogs.append({'coords': coords, 'center': center, 'conf': conf})
            elif cls == 1:  # person
                humans.append({'coords': coords, 'center': center, 'conf': conf})
    
    # Draw on frame and classify dogs
    for human in humans:
        x1, y1, x2, y2 = map(int, human['coords'])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 2)
        cv2.putText(frame, f"Person {human['conf']:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
    
    for dog in dogs:
        x1, y1, x2, y2 = map(int, dog['coords'])
        
        min_distance = float('inf')
        for human in humans:
            distance = calculate_distance(dog['center'], human['center'])
            min_distance = min(min_distance, distance)
        
        if humans and min_distance < proximity_threshold:
            label = "Dog (With Owner)"
            color = (0, 255, 0)
            accompanied_dogs.append(dog)
        else:
            label = "STRAY DOG"
            color = (0, 0, 255)
            stray_dogs.append(dog)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, f"{label} {dog['conf']:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame, len(dogs), len(humans), len(stray_dogs), len(accompanied_dogs)

@st.cache_resource
def load_model():
    """Load YOLO model once and cache it across reruns."""
    if not os.path.exists(MODEL_PATH):
        return None
    return YOLO(MODEL_PATH)

def process_video_file(model, input_path, output_path, proximity_threshold, confidence,
                      progress_cb=None, max_frames=None):
    """Run detection over a video file, write annotated output, return summary stats."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_dogs = total_humans = total_strays = total_accompanied = 0
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or (max_frames and frame_idx >= max_frames):
            break
        annotated, dogs, humans, strays, accompanied = process_frame(
            model, frame, proximity_threshold, confidence
        )
        writer.write(annotated)
        total_dogs += dogs
        total_humans += humans
        total_strays += strays
        total_accompanied += accompanied
        frame_idx += 1
        if progress_cb and total > 0:
            progress_cb(min(frame_idx / total, 1.0))

    cap.release()
    writer.release()
    return {
        'frames': frame_idx,
        'dogs': total_dogs,
        'humans': total_humans,
        'strays': total_strays,
        'accompanied': total_accompanied,
    }

def generate_sample_data():
    """Generate sample historical data for demonstration"""
    data = []
    locations = ["Main Entrance", "Park Area", "Residential Zone"]
    
    for i in range(100):
        timestamp = datetime.now() - timedelta(hours=np.random.randint(0, 72))
        location = np.random.choice(locations)
        stray_count = np.random.poisson(2)
        accompanied_count = np.random.poisson(1)
        human_count = np.random.poisson(3)
        
        if stray_count > 0 or accompanied_count > 0:
            data.append({
                'timestamp': timestamp,
                'location': location,
                'stray_dogs': stray_count,
                'accompanied_dogs': accompanied_count,
                'total_dogs': stray_count + accompanied_count,
                'humans': human_count
            })
    
    return pd.DataFrame(data).sort_values('timestamp')

# ============================================
# STREAMLIT APP
# ============================================
st.set_page_config(
    page_title="Stray Dog Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Theme tokens (dark) ----
ACCENT_RED = "#ef4444"
ACCENT_GREEN = "#22c55e"
ACCENT_GRAY = "#a1a1aa"
TEXT = "#fafafa"
MUTED = "#a1a1aa"
BORDER = "#27272a"
SURFACE = "#18181b"
BG = "#0a0a0a"
GRID = "#27272a"
ALERT_RED_BG = "rgba(239, 68, 68, 0.1)"
ALERT_RED_BORDER = "rgba(239, 68, 68, 0.3)"
ALERT_GREEN_BG = "rgba(34, 197, 94, 0.08)"
ALERT_GREEN_BORDER = "rgba(34, 197, 94, 0.3)"

st.markdown(
    f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: {TEXT};
    }}
    .stApp {{ background-color: {BG}; }}
    .block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1400px; }}

    h1 {{
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
        color: {TEXT} !important;
        margin-bottom: 0.25rem !important;
    }}
    h2 {{
        font-size: 1.25rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em !important;
        color: {TEXT} !important;
        margin-top: 1.5rem !important;
    }}
    h3 {{
        font-size: 1rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.005em !important;
        color: {TEXT} !important;
        text-transform: uppercase;
        font-size: 0.8125rem !important;
        letter-spacing: 0.05em !important;
        color: {MUTED} !important;
        margin-top: 1.25rem !important;
        margin-bottom: 0.5rem !important;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: {SURFACE};
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] .block-container {{ padding-top: 2rem; }}
    [data-testid="stSidebar"] h1 {{
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase;
        color: {MUTED} !important;
        margin-bottom: 1.5rem !important;
    }}
    [data-testid="stSidebar"] label {{
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {MUTED} !important;
    }}

    /* Metric cards */
    [data-testid="stMetric"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 1.25rem 1.25rem 1rem 1.25rem;
    }}
    [data-testid="stMetricLabel"] p {{
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {MUTED} !important;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.875rem !important;
        font-weight: 600 !important;
        color: {TEXT} !important;
        letter-spacing: -0.02em !important;
    }}

    /* Divider lines */
    hr {{ border-color: {BORDER}; margin: 1.5rem 0 !important; }}

    /* Buttons */
    .stButton > button {{
        border-radius: 6px;
        border: 1px solid {BORDER};
        font-weight: 500;
        font-size: 0.875rem;
        padding: 0.5rem 1rem;
        background: {SURFACE};
        color: {TEXT};
        transition: all 0.15s ease;
    }}
    .stButton > button:hover {{
        border-color: {TEXT};
        background: {SURFACE};
    }}
    .stDownloadButton > button {{
        border-radius: 6px;
        background: {TEXT};
        color: white;
        border: none;
        font-weight: 500;
    }}

    /* Alerts — flat, not loud */
    .stAlert {{
        border-radius: 6px;
        border: 1px solid {BORDER};
        background: {SURFACE} !important;
        font-size: 0.875rem;
    }}
    div[data-baseweb="notification"] {{ border-radius: 6px !important; }}

    /* Plotly chart container */
    .js-plotly-plot {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 0.5rem;
    }}

    /* Dataframe */
    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
        overflow: hidden;
    }}

    /* File uploader */
    [data-testid="stFileUploader"] section {{
        border: 1px dashed {BORDER};
        border-radius: 8px;
        background: {SURFACE};
    }}

    /* Header subtitle */
    .app-subtitle {{
        color: {MUTED};
        font-size: 0.9375rem;
        margin-bottom: 1.5rem;
        margin-top: 0;
    }}
    .app-divider {{
        border: none;
        border-top: 1px solid {BORDER};
        margin: 0 0 2rem 0;
    }}

    /* Status pill */
    .status-pill {{
        display: inline-block;
        padding: 0.25rem 0.625rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        letter-spacing: 0.02em;
    }}
    .status-pill.live {{
        background: {ALERT_RED_BG};
        color: {ACCENT_RED};
        border: 1px solid {ALERT_RED_BORDER};
    }}
    .status-pill.ok {{
        background: {ALERT_GREEN_BG};
        color: {ACCENT_GREEN};
        border: 1px solid {ALERT_GREEN_BORDER};
    }}
    .status-pill.muted {{
        background: {BG};
        color: {MUTED};
        border: 1px solid {BORDER};
    }}

    /* Sidebar info card */
    .sidebar-info {{
        background: {BG};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 0.875rem 1rem;
        font-size: 0.8125rem;
        color: {MUTED};
        line-height: 1.5;
    }}
    .sidebar-info b {{ color: {TEXT}; font-weight: 600; }}

    /* Footer */
    .app-footer {{
        margin-top: 4rem;
        padding-top: 1.5rem;
        border-top: 1px solid {BORDER};
        color: {MUTED};
        font-size: 0.8125rem;
        text-align: left;
    }}
</style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if 'detection_log' not in st.session_state:
    st.session_state.detection_log = generate_sample_data()
if 'total_strays_detected' not in st.session_state:
    st.session_state.total_strays_detected = 0
if 'alerts' not in st.session_state:
    st.session_state.alerts = deque(maxlen=10)

# ---- Sidebar ----
st.sidebar.title("Configuration")

selected_camera = st.sidebar.selectbox(
    "Camera source",
    options=list(CAMERA_CONFIG.keys()),
    format_func=lambda x: f"{CAMERA_CONFIG[x]['name']} — {CAMERA_CONFIG[x]['location']}",
)

st.sidebar.markdown("###### Detection thresholds")
confidence = st.sidebar.slider("Confidence", 0.1, 1.0, CONFIDENCE_THRESHOLD, 0.05)
proximity = st.sidebar.slider("Proximity (px)", 50, 500, PROXIMITY_THRESHOLD, 10)

st.sidebar.markdown("###### View")
mode = st.sidebar.radio(
    "Mode",
    [
        "Overview",
        "Detect on File",
        "Live Webcam",
        "Model Performance",
        "Event Log",
    ],
    label_visibility="collapsed",
)

cam_info = CAMERA_CONFIG[selected_camera]
st.sidebar.markdown(
    f"""<div class="sidebar-info">
<b>{cam_info['name']}</b><br>
{cam_info['location']}<br>
{cam_info['coords'][0]:.4f}, {cam_info['coords'][1]:.4f}
</div>""",
    unsafe_allow_html=True,
)

# ---- Header ----
st.markdown("# Stray Dog Detection")
st.markdown(
    '<p class="app-subtitle">Real-time computer vision system for monitoring stray and accompanied dogs across surveillance cameras.</p>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="app-divider">', unsafe_allow_html=True)

if mode == "Overview":
    df = st.session_state.detection_log
    today = datetime.now().date()
    today_data = df[pd.to_datetime(df['timestamp']).dt.date == today]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        total_strays_today = int(today_data['stray_dogs'].sum()) if len(today_data) > 0 else 0
        st.metric("Stray dogs today", total_strays_today)
    with col2:
        total_accompanied = int(today_data['accompanied_dogs'].sum()) if len(today_data) > 0 else 0
        st.metric("Accompanied dogs today", total_accompanied)
    with col3:
        st.metric("Detection events today", len(today_data))
    with col4:
        hotspot = df.groupby('location')['stray_dogs'].sum().idxmax() if len(df) > 0 else "—"
        st.metric("Current hotspot", hotspot)

    plot_layout = dict(
        height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=BORDER),
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Detections over time")
        if len(df) > 0:
            df_time = df.copy()
            df_time['hour'] = pd.to_datetime(df_time['timestamp']).dt.floor('H')
            hourly = df_time.groupby('hour').agg({'stray_dogs': 'sum', 'accompanied_dogs': 'sum'}).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hourly['hour'], y=hourly['stray_dogs'], mode='lines+markers', name='Stray',
                line=dict(color=ACCENT_RED, width=2), marker=dict(size=5),
                fill='tozeroy', fillcolor='rgba(239,68,68,0.12)'))
            fig.add_trace(go.Scatter(
                x=hourly['hour'], y=hourly['accompanied_dogs'], mode='lines+markers', name='Accompanied',
                line=dict(color=ACCENT_GREEN, width=2), marker=dict(size=5),
                fill='tozeroy', fillcolor='rgba(34,197,94,0.10)'))
            fig.update_layout(**plot_layout)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No data available.")

    with col2:
        st.markdown("### Detections by location")
        if len(df) > 0:
            location_data = df.groupby('location').agg(
                {'stray_dogs': 'sum', 'accompanied_dogs': 'sum'}
            ).reset_index()
            fig = px.bar(
                location_data, x='location', y=['stray_dogs', 'accompanied_dogs'],
                barmode='group',
                color_discrete_map={'stray_dogs': ACCENT_RED, 'accompanied_dogs': ACCENT_GREEN},
                labels={'value': 'Count', 'location': 'Location', 'variable': ''},
            )
            fig.update_layout(**plot_layout)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No data available.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Location activity")
        if len(df) > 0:
            map_data = []
            for _, config in CAMERA_CONFIG.items():
                loc_name = config['location']
                count = int(df[df['location'] == loc_name]['stray_dogs'].sum())
                map_data.append({
                    'lat': config['coords'][0], 'lon': config['coords'][1],
                    'location': loc_name, 'stray_count': max(count, 1),
                })
            map_df = pd.DataFrame(map_data)
            fig = px.scatter_mapbox(
                map_df, lat='lat', lon='lon', size='stray_count', color='stray_count',
                hover_name='location', color_continuous_scale='Reds', size_max=28, zoom=14,
            )
            fig.update_layout(
                mapbox_style="carto-darkmatter", height=340,
                margin=dict(l=0, r=0, t=0, b=0), coloraxis_showscale=False,
                paper_bgcolor=SURFACE,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No location data available.")

    with col2:
        st.markdown("### Recent alerts")
        recent_strays = df[df['stray_dogs'] > 0].sort_values('timestamp', ascending=False).head(5)
        if len(recent_strays) > 0:
            rows = []
            for _, row in recent_strays.iterrows():
                time_str = pd.to_datetime(row['timestamp']).strftime("%b %d, %H:%M")
                rows.append(
                    f"<div style='padding:0.75rem 1rem;border:1px solid {BORDER};"
                    f"border-left:3px solid {ACCENT_RED};border-radius:6px;background:{SURFACE};"
                    f"margin-bottom:0.5rem;font-size:0.875rem;'>"
                    f"<b>{int(row['stray_dogs'])} stray dog{'s' if row['stray_dogs']!=1 else ''}</b> "
                    f"<span style='color:{MUTED}'>at {row['location']} · {time_str}</span></div>"
                )
            st.markdown("".join(rows), unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div style='padding:1rem;border:1px solid {BORDER};border-radius:6px;"
                f"background:{SURFACE};color:{MUTED};font-size:0.875rem;'>No recent stray alerts.</div>",
                unsafe_allow_html=True,
            )

elif mode == "Live Webcam":
    st.markdown(f"## Live feed — {CAMERA_CONFIG[selected_camera]['name']}")
    st.caption(f"{CAMERA_CONFIG[selected_camera]['location']}")

    if IS_CLOUD:
        st.markdown(
            f"<div style='padding:1rem;border:1px solid {BORDER};border-left:3px solid {ACCENT_GRAY};"
            f"border-radius:6px;background:{SURFACE};font-size:0.875rem;color:{MUTED};'>"
            f"Webcam capture is only available when running this app locally. Cloud-hosted instances "
            f"cannot access a visitor's camera. Use <b>Detect on File</b> instead, or clone the repo "
            f"and run <code>streamlit run dashboard.py</code> on your own machine.</div>",
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns([2, 1])

    with col1:
        video_placeholder = st.empty()
        status_placeholder = st.empty()

    with col2:
        st.markdown("### Live statistics")
        dogs_metric = st.empty()
        humans_metric = st.empty()
        stray_metric = st.empty()
        alert_placeholder = st.empty()

    col_btn1, col_btn2 = st.columns(2)
    start_btn = col_btn1.button("Start detection", use_container_width=True)
    stop_btn = col_btn2.button("Stop detection", use_container_width=True)

    if start_btn:
        if not os.path.exists(MODEL_PATH):
            st.error(f"Model not found at `{MODEL_PATH}`. Run training or place `best.pt` at the path.")
        else:
            try:
                model = load_model()
                cam_backend = cv2.CAP_DSHOW if platform.system() == 'Windows' else cv2.CAP_ANY
                cap = cv2.VideoCapture(selected_camera, cam_backend)

                if not cap.isOpened():
                    st.error("Could not open camera. Check that no other app is using it.")
                else:
                    status_placeholder.markdown(
                        '<span class="status-pill live">LIVE</span>', unsafe_allow_html=True
                    )

                    frame_count = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            status_placeholder.markdown(
                                '<span class="status-pill muted">SIGNAL LOST</span>',
                                unsafe_allow_html=True,
                            )
                            break

                        if frame_count % 3 == 0:
                            processed_frame, dogs, humans, strays, accompanied = process_frame(
                                model, frame, proximity, confidence
                            )

                            dogs_metric.metric("Dogs detected", dogs)
                            humans_metric.metric("People detected", humans)
                            stray_metric.metric("Potential strays", strays)

                            if strays > 0:
                                alert_placeholder.markdown(
                                    f"<div style='padding:0.75rem 1rem;border:1px solid {ALERT_RED_BORDER};"
                                    f"border-left:3px solid {ACCENT_RED};border-radius:6px;"
                                    f"background:{ALERT_RED_BG};color:{ACCENT_RED};font-size:0.875rem;"
                                    f"font-weight:500;'>{strays} stray dog{'s' if strays!=1 else ''} detected.</div>",
                                    unsafe_allow_html=True,
                                )
                                new_event = {
                                    'timestamp': datetime.now(),
                                    'location': CAMERA_CONFIG[selected_camera]['location'],
                                    'stray_dogs': strays,
                                    'accompanied_dogs': accompanied,
                                    'total_dogs': dogs,
                                    'humans': humans,
                                }
                                st.session_state.detection_log = pd.concat([
                                    st.session_state.detection_log,
                                    pd.DataFrame([new_event]),
                                ], ignore_index=True)
                            else:
                                alert_placeholder.markdown(
                                    f"<div style='padding:0.75rem 1rem;border:1px solid {BORDER};"
                                    f"border-left:3px solid {ACCENT_GREEN};border-radius:6px;"
                                    f"background:{SURFACE};color:{ACCENT_GREEN};font-size:0.875rem;"
                                    f"font-weight:500;'>No strays detected.</div>",
                                    unsafe_allow_html=True,
                                )

                            frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                        frame_count += 1
                        time.sleep(0.03)

            except Exception as e:
                st.error(f"Error: {str(e)}")
            finally:
                if 'cap' in locals():
                    cap.release()

elif mode == "Detect on File":
    st.markdown("## Detect on a file")
    st.caption(
        "Upload an image or short video. The model will mark stray dogs in red, "
        "dogs with owners in green, and people in grey."
    )

    model = load_model()
    if model is None:
        st.error(f"Trained model not found at `{MODEL_PATH}`.")
        st.caption("Train the model with `python train.py` or place `best.pt` at the path above.")
    else:
        uploaded = st.file_uploader(
            "Choose an image or video",
            type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "mov", "avi", "mkv"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            suffix = Path(uploaded.name).suffix.lower()
            is_video = suffix in {".mp4", ".mov", ".avi", ".mkv"}

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded.read())
                tmp_in_path = tmp_in.name

            if is_video:
                col_a, col_b = st.columns([3, 1])
                with col_b:
                    max_frames = st.number_input(
                        "Max frames", min_value=30, max_value=2000, value=300, step=30,
                        help="Lower values process faster.",
                    )
                run = col_a.button("Run detection", use_container_width=True)

                if run:
                    out_path = tmp_in_path.replace(suffix, "_out.mp4")
                    progress = st.progress(0.0, text="Processing...")
                    stats = process_video_file(
                        model, tmp_in_path, out_path, proximity, confidence,
                        progress_cb=lambda p: progress.progress(p, text=f"Processing... {int(p*100)}%"),
                        max_frames=int(max_frames),
                    )
                    progress.empty()

                    if stats is None:
                        st.error("Could not read the video file.")
                    else:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Frames processed", stats['frames'])
                        m2.metric("Dog detections", stats['dogs'])
                        m3.metric("People detections", stats['humans'])
                        m4.metric("Stray detections", stats['strays'])

                        with open(out_path, 'rb') as f:
                            video_bytes = f.read()
                        st.video(video_bytes)
                        st.download_button(
                            "Download annotated video",
                            data=video_bytes,
                            file_name=f"detected_{uploaded.name.rsplit('.', 1)[0]}.mp4",
                            mime="video/mp4",
                        )
            else:
                image = Image.open(tmp_in_path).convert("RGB")
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                annotated, dogs, humans, strays, accompanied = process_frame(
                    model, frame, proximity, confidence
                )

                col_in, col_out = st.columns(2)
                col_in.markdown("###### Original")
                col_in.image(image, use_container_width=True)
                col_out.markdown("###### Detections")
                col_out.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Dogs", dogs)
                m2.metric("People", humans)
                m3.metric("Strays", strays)
                m4.metric("With owner", accompanied)

                if strays > 0:
                    st.markdown(
                        f"<div style='padding:0.75rem 1rem;border:1px solid {ALERT_RED_BORDER};"
                        f"border-left:3px solid {ACCENT_RED};border-radius:6px;background:{ALERT_RED_BG};"
                        f"color:{ACCENT_RED};font-size:0.875rem;font-weight:500;margin-top:1rem;'>"
                        f"{strays} stray dog{'s' if strays != 1 else ''} detected — no human within {proximity}px.</div>",
                        unsafe_allow_html=True,
                    )
                elif dogs > 0:
                    st.markdown(
                        f"<div style='padding:0.75rem 1rem;border:1px solid {BORDER};"
                        f"border-left:3px solid {ACCENT_GREEN};border-radius:6px;background:{SURFACE};"
                        f"color:{ACCENT_GREEN};font-size:0.875rem;font-weight:500;margin-top:1rem;'>"
                        f"All detected dogs appear to be accompanied.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div style='padding:0.75rem 1rem;border:1px solid {BORDER};border-radius:6px;"
                        f"background:{SURFACE};color:{MUTED};font-size:0.875rem;margin-top:1rem;'>"
                        f"No dogs detected in this image.</div>",
                        unsafe_allow_html=True,
                    )

elif mode == "Model Performance":
    st.markdown("## Model performance")
    st.caption(f"YOLOv12s · trained artifacts from `{ARTIFACTS_DIR}`")

    if not ARTIFACTS_DIR.exists():
        st.error(f"Training artifacts folder not found at `{ARTIFACTS_DIR}`.")
    else:
        results_csv = ARTIFACTS_DIR / "results.csv"
        if results_csv.exists():
            try:
                metrics_df = pd.read_csv(results_csv)
                metrics_df.columns = [c.strip() for c in metrics_df.columns]
                final = metrics_df.iloc[-1]
                m1, m2, m3, m4 = st.columns(4)
                for col, key, label in [
                    (m1, 'metrics/precision(B)', 'Precision'),
                    (m2, 'metrics/recall(B)', 'Recall'),
                    (m3, 'metrics/mAP50(B)', 'mAP@0.5'),
                    (m4, 'metrics/mAP50-95(B)', 'mAP@0.5–0.95'),
                ]:
                    if key in final.index:
                        col.metric(label, f"{final[key]:.3f}")
            except Exception as e:
                st.caption(f"Could not parse results.csv: {e}")
                metrics_df = None
        else:
            metrics_df = None

        st.markdown("### Confusion matrix")
        cm_a, cm_b = st.columns(2)
        cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
        cm_norm_path = ARTIFACTS_DIR / "confusion_matrix_normalized.png"
        if cm_path.exists():
            cm_a.image(str(cm_path), caption="Counts", use_container_width=True)
        if cm_norm_path.exists():
            cm_b.image(str(cm_norm_path), caption="Normalized", use_container_width=True)

        st.markdown("### Evaluation curves")
        curve_files = [
            ("BoxPR_curve.png", "Precision–Recall"),
            ("BoxF1_curve.png", "F1 vs. Confidence"),
            ("BoxP_curve.png", "Precision vs. Confidence"),
            ("BoxR_curve.png", "Recall vs. Confidence"),
        ]
        cols = st.columns(2)
        for i, (fname, title) in enumerate(curve_files):
            p = ARTIFACTS_DIR / fname
            if p.exists():
                cols[i % 2].image(str(p), caption=title, use_container_width=True)

        st.markdown("### Training history")
        results_png = ARTIFACTS_DIR / "results.png"
        if results_png.exists():
            st.image(
                str(results_png),
                caption="Loss and metric curves across training epochs",
                use_container_width=True,
            )

        if metrics_df is not None:
            with st.expander("Per-epoch metrics"):
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        st.markdown("### Validation samples")
        val_imgs = sorted(ARTIFACTS_DIR.glob("val_batch*_pred.jpg"))
        if val_imgs:
            for img_path in val_imgs[:3]:
                st.image(str(img_path), caption=img_path.name, use_container_width=True)
        else:
            st.caption("No validation prediction samples found.")

elif mode == "Event Log":
    st.markdown("## Event log")

    col1, col2, col3 = st.columns(3)
    with col1:
        location_filter = st.multiselect(
            "Location",
            options=sorted(set(st.session_state.detection_log['location'])),
            default=sorted(set(st.session_state.detection_log['location'])),
        )
    with col2:
        date_range = st.date_input(
            "Date range",
            value=(datetime.now().date() - timedelta(days=7), datetime.now().date()),
        )
    with col3:
        st.markdown("###### &nbsp;")
        show_strays_only = st.checkbox("Strays only", value=False)

    filtered_df = st.session_state.detection_log.copy()
    filtered_df = filtered_df[filtered_df['location'].isin(location_filter)]
    if len(date_range) == 2:
        filtered_df = filtered_df[
            (pd.to_datetime(filtered_df['timestamp']).dt.date >= date_range[0])
            & (pd.to_datetime(filtered_df['timestamp']).dt.date <= date_range[1])
        ]
    if show_strays_only:
        filtered_df = filtered_df[filtered_df['stray_dogs'] > 0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Total events", len(filtered_df))
    m2.metric("Total strays", int(filtered_df['stray_dogs'].sum()))
    m3.metric("Total accompanied", int(filtered_df['accompanied_dogs'].sum()))

    display_df = filtered_df.sort_values('timestamp', ascending=False).copy()
    display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')

    st.dataframe(
        display_df[['timestamp', 'location', 'stray_dogs', 'accompanied_dogs', 'humans']],
        use_container_width=True,
        hide_index=True,
        column_config={
            'timestamp': 'Time',
            'location': 'Location',
            'stray_dogs': st.column_config.NumberColumn('Strays'),
            'accompanied_dogs': st.column_config.NumberColumn('With owner'),
            'humans': st.column_config.NumberColumn('People'),
        },
    )

    csv = filtered_df.to_csv(index=False)
    st.download_button(
        "Export as CSV",
        data=csv,
        file_name=f"stray_dog_detections_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

st.markdown(
    '<div class="app-footer">Stray Dog Detection System · UPM CCSE Group 6 · Built with YOLOv12 and Streamlit</div>',
    unsafe_allow_html=True,
)
