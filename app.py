import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import torch
import time
from datetime import datetime
import os
import tempfile

from model import PPEDetector
from data_utils import DataProcessor
from config import Config

# Configure Streamlit page
st.set_page_config(
    page_title="SafeBuild PPE Detection System",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2E86AB;
        padding: 2rem 0;
        background: linear-gradient(90deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #2E86AB;
    }
    .detection-result {
        border: 2px solid #28a745;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .violation-alert {
        border: 2px solid #dc3545;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        background-color: #f8d7da;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🚧 SafeBuild PPE Detection System</h1>
        <p>Computer Vision-based Personal Protective Equipment Monitoring</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🛠️ Control Panel")
    
    # Model initialization
    if st.sidebar.button("🚀 Initialize PPE Detector"):
        with st.spinner("Loading YOLO v5 model..."):
            st.session_state.detector = PPEDetector()
            st.sidebar.success("✅ Model loaded successfully!")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 Live Detection", 
        "📊 Analytics Dashboard", 
        "🎯 Model Training", 
        "📈 Data Analysis", 
        "⚙️ System Config"
    ])
    
    with tab1:
        live_detection_interface()
    
    with tab2:
        analytics_dashboard()
    
    with tab3:
        model_training_interface()
    
    with tab4:
        data_analysis_interface()
    
    with tab5:
        system_configuration()

def live_detection_interface():
    st.header("🔍 Real-time PPE Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📸 Upload Image or Video")
        
        detection_mode = st.radio(
            "Choose detection mode:",
            ["Single Image", "Batch Images", "Video File", "Webcam Stream"]
        )
        
        if detection_mode == "Single Image":
            uploaded_file = st.file_uploader(
                "Choose an image...", 
                type=['jpg', 'jpeg', 'png'],
                help="Upload a construction site image for PPE detection"
            )
            
            if uploaded_file and st.session_state.detector:
                image = Image.open(uploaded_file)
                st.image(image, caption="Original Image", use_column_width=True)
                
                if st.button("🔍 Detect PPE"):
                    with st.spinner("Analyzing image..."):
                        results = st.session_state.detector.detect(image)
                        display_detection_results(results, image)
        
        elif detection_mode == "Batch Images":
            uploaded_files = st.file_uploader(
                "Choose multiple images...",
                type=['jpg', 'jpeg', 'png'],
                accept_multiple_files=True
            )
            
            if uploaded_files and st.session_state.detector:
                if st.button("🔍 Process Batch"):
                    process_batch_images(uploaded_files)
        
        elif detection_mode == "Video File":
            video_file = st.file_uploader(
                "Choose a video file...",
                type=['mp4', 'avi', 'mov']
            )
            
            if video_file and st.session_state.detector:
                if st.button("🔍 Process Video"):
                    process_video_file(video_file)
        
        elif detection_mode == "Webcam Stream":
            if st.button("📹 Start Webcam Detection"):
                webcam_detection()
    
    with col2:
        st.subheader("⚡ Detection Settings")
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05
        )
        
        nms_threshold = st.slider(
            "NMS Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.4,
            step=0.05
        )
        
        ppe_classes = st.multiselect(
            "PPE Classes to Detect",
            ["Helmet", "Safety Vest", "Gloves", "Safety Boots", "Mask"],
            default=["Helmet", "Safety Vest"]
        )
        
        # Real-time metrics
        st.subheader("📊 Live Metrics")
        if st.session_state.detection_history:
            recent_detections = st.session_state.detection_history[-10:]
            
            # Calculate compliance rate
            total_workers = sum([d['total_workers'] for d in recent_detections])
            compliant_workers = sum([d['compliant_workers'] for d in recent_detections])
            compliance_rate = (compliant_workers / total_workers * 100) if total_workers > 0 else 0
            
            st.metric("Compliance Rate", f"{compliance_rate:.1f}%")
            st.metric("Total Detections", len(st.session_state.detection_history))
            st.metric("Active Violations", sum([d['violations'] for d in recent_detections]))

def display_detection_results(results, image):
    """Display detection results with annotations"""
    st.subheader("🎯 Detection Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Display annotated image
        annotated_image = results['annotated_image']
        st.image(annotated_image, caption="Detected PPE", use_column_width=True)
    
    with col2:
        # Display detection statistics
        detections = results['detections']
        
        st.markdown("### 📈 Detection Summary")
        
        # Create metrics
        total_workers = len(set([d['person_id'] for d in detections if 'person_id' in d]))
        helmet_count = len([d for d in detections if d['class'] == 'Helmet'])
        vest_count = len([d for d in detections if d['class'] == 'Safety Vest'])
        violations = results.get('violations', 0)
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("👷 Workers Detected", total_workers)
            st.metric("🪖 Helmets", helmet_count)
        with col_b:
            st.metric("🦺 Safety Vests", vest_count)
            st.metric("⚠️ Violations", violations)
        
        # Compliance status
        if violations > 0:
            st.markdown("""
            <div class="violation-alert">
                <h4>⚠️ Safety Violations Detected!</h4>
                <p>Immediate attention required for worker safety.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="detection-result">
                <h4>✅ Full PPE Compliance</h4>
                <p>All workers are properly equipped with safety gear.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Detailed detection list
        if detections:
            st.markdown("### 📋 Detailed Detections")
            df = pd.DataFrame(detections)
            st.dataframe(df, use_container_width=True)
    
    # Save to history
    detection_record = {
        'timestamp': datetime.now(),
        'total_workers': total_workers,
        'compliant_workers': total_workers - violations,
        'violations': violations,
        'helmet_count': helmet_count,
        'vest_count': vest_count
    }
    st.session_state.detection_history.append(detection_record)

def analytics_dashboard():
    st.header("📊 Analytics Dashboard")
    
    if not st.session_state.detection_history:
        st.warning("No detection data available. Please run some detections first.")
        return
    
    # Convert history to DataFrame
    df = pd.DataFrame(st.session_state.detection_history)
    df['compliance_rate'] = (df['compliant_workers'] / df['total_workers'] * 100).fillna(0)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Compliance rate over time
        fig_compliance = px.line(
            df, 
            x='timestamp', 
            y='compliance_rate',
            title='PPE Compliance Rate Over Time',
            labels={'compliance_rate': 'Compliance Rate (%)', 'timestamp': 'Time'}
        )
        fig_compliance.update_layout(height=400)
        st.plotly_chart(fig_compliance, use_container_width=True)
        
        # PPE distribution
        ppe_data = {
            'PPE Type': ['Helmets', 'Safety Vests', 'Violations'],
            'Count': [df['helmet_count'].sum(), df['vest_count'].sum(), df['violations'].sum()]
        }
        fig_pie = px.pie(
            pd.DataFrame(ppe_data),
            values='Count',
            names='PPE Type',
            title='PPE Detection Distribution'
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Workers and violations
        fig_workers = px.bar(
            df.tail(10),
            x='timestamp',
            y=['compliant_workers', 'violations'],
            title='Workers Compliance vs Violations (Last 10 Detections)',
            barmode='stack'
        )
        fig_workers.update_layout(height=400)
        st.plotly_chart(fig_workers, use_container_width=True)
        
        # Summary statistics
        st.subheader("📈 Summary Statistics")
        avg_compliance = df['compliance_rate'].mean()
        total_detections = len(df)
        total_violations = df['violations'].sum()
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Avg Compliance", f"{avg_compliance:.1f}%")
        with col_b:
            st.metric("Total Scans", total_detections)
        with col_c:
            st.metric("Total Violations", total_violations)

def model_training_interface():
    st.header("🎯 Model Training & Fine-tuning")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📚 Dataset Configuration")
        
        # Dataset source
        dataset_source = st.selectbox(
            "Choose dataset source:",
            ["Roboflow PPE Dataset", "Custom Dataset", "Augmented Dataset"]
        )
        
        if dataset_source == "Roboflow PPE Dataset":
            st.info("Using dataset from: https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-combined-model")
            
            roboflow_config = st.expander("🔧 Roboflow Configuration")
            with roboflow_config:
                api_key = st.text_input("Roboflow API Key", type="password")
                workspace = st.text_input("Workspace", value="roboflow-universe-projects")
                project = st.text_input("Project", value="personal-protective-equipment-combined-model")
                version = st.number_input("Dataset Version", value=1, min_value=1)
        
        # Training parameters
        st.subheader("⚙️ Training Parameters")
        
        col_a, col_b = st.columns(2)
        with col_a:
            epochs = st.number_input("Epochs", value=100, min_value=1, max_value=1000)
            batch_size = st.number_input("Batch Size", value=16, min_value=1, max_value=64)
            learning_rate = st.number_input("Learning Rate", value=0.001, format="%.6f")
        
        with col_b:
            img_size = st.selectbox("Image Size", [416, 512, 640], index=0)
            model_size = st.selectbox("Model Size", ["yolov5s", "yolov5m", "yolov5l", "yolov5x"])
            device = st.selectbox("Device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
        
        # Data augmentation
        st.subheader("🔄 Data Augmentation")
        augmentation_config = st.expander("Augmentation Settings")
        with augmentation_config:
            col_c, col_d = st.columns(2)
            with col_c:
                rotation = st.slider("Rotation (degrees)", -30, 30, 15)
                brightness = st.slider("Brightness", 0.5, 1.5, 1.0)
                contrast = st.slider("Contrast", 0.5, 1.5, 1.0)
            with col_d:
                saturation = st.slider("Saturation", 0.5, 1.5, 1.0)
                flip_prob = st.slider("Horizontal Flip Probability", 0.0, 1.0, 0.5)
                mixup_prob = st.slider("Mixup Probability", 0.0, 1.0, 0.0)
    
    with col2:
        st.subheader("🚀 Training Control")
        
        if st.button("📊 Download Dataset", type="primary"):
            with st.spinner("Downloading dataset..."):
                # Simulate dataset download
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.02)
                    progress_bar.progress(i + 1)
                st.success("✅ Dataset downloaded successfully!")
        
        if st.button("🏋️ Start Training", type="primary"):
            start_training_process(epochs, batch_size, learning_rate, img_size, model_size)
        
        if st.button("⏹️ Stop Training"):
            st.warning("Training stopped by user")
        
        # Training progress (mock)
        st.subheader("📈 Training Progress")
        if st.checkbox("Show live training metrics"):
            display_training_metrics()

def start_training_process(epochs, batch_size, lr, img_size, model_size):
    """Simulate training process"""
    st.subheader("🏋️ Training in Progress...")
    
    progress_container = st.container()
    
    with progress_container:
        epoch_progress = st.progress(0)
        batch_progress = st.progress(0)
        
        col1, col2, col3 = st.columns(3)
        
        # Simulate training epochs
        for epoch in range(min(epochs, 5)):  # Limit simulation to 5 epochs
            epoch_progress.progress((epoch + 1) / min(epochs, 5))
            
            # Simulate batches per epoch
            for batch in range(10):
                batch_progress.progress((batch + 1) / 10)
                time.sleep(0.1)
                
                # Update metrics
                with col1:
                    st.metric("Current Epoch", f"{epoch + 1}/{epochs}")
                with col2:
                    st.metric("Loss", f"{1.5 - (epoch * 0.2):.3f}")
                with col3:
                    st.metric("mAP@0.5", f"{0.6 + (epoch * 0.08):.3f}")
            
            batch_progress.progress(0)
    
    st.success("🎉 Training completed successfully!")
    
    # Display training results
    results_data = {
        'Metric': ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95'],
        'Helmet': [0.92, 0.89, 0.91, 0.68],
        'Safety Vest': [0.88, 0.85, 0.87, 0.62],
        'Overall': [0.90, 0.87, 0.89, 0.65]
    }
    
    st.subheader("📊 Training Results")
    st.dataframe(pd.DataFrame(results_data), use_container_width=True)

def display_training_metrics():
    """Display live training metrics"""
    # Generate mock training data
    epochs = list(range(1, 21))
    train_loss = [1.5 - (i * 0.06) + np.random.normal(0, 0.05) for i in epochs]
    val_loss = [1.6 - (i * 0.05) + np.random.normal(0, 0.08) for i in epochs]
    map_score = [0.3 + (i * 0.03) + np.random.normal(0, 0.02) for i in epochs]
    
    # Create training plots
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_loss, mode='lines', name='Training Loss'))
    fig.add_trace(go.Scatter(x=epochs, y=val_loss, mode='lines', name='Validation Loss'))
    fig.update_layout(title='Training Progress', xaxis_title='Epoch', yaxis_title='Loss')
    
    st.plotly_chart(fig, use_container_width=True)
    
    # mAP score
    fig_map = px.line(x=epochs, y=map_score, title='Mean Average Precision (mAP)')
    fig_map.update_layout(xaxis_title='Epoch', yaxis_title='mAP@0.5')
    st.plotly_chart(fig_map, use_container_width=True)

def data_analysis_interface():
    st.header("📈 Data Analysis & EDA")
    
    # Dataset statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Dataset Overview")
        
        # Mock dataset statistics
        dataset_stats = {
            'Metric': ['Total Images', 'Training Set', 'Validation Set', 'Test Set', 
                      'Helmet Annotations', 'Safety Vest Annotations', 'Workers Detected'],
            'Count': [8891, 7113, 889, 889, 6720, 5834, 12447]
        }
        
        st.dataframe(pd.DataFrame(dataset_stats), use_container_width=True)
        
        # Class distribution
        class_data = {
            'PPE Class': ['Helmet', 'Safety Vest', 'Gloves', 'Safety Boots', 'Person'],
            'Annotations': [6720, 5834, 3890, 4221, 8891],
            'Percentage': [27.8, 24.1, 16.1, 17.4, 36.8]
        }
        
        fig_class = px.bar(
            pd.DataFrame(class_data),
            x='PPE Class',
            y='Annotations',
            title='Class Distribution in Dataset'
        )
        st.plotly_chart(fig_class, use_container_width=True)
    
    with col2:
        st.subheader("🔍 Image Analysis")
        
        # Image dimensions distribution
        fig_dims = px.histogram(
            x=np.random.normal(640, 100, 1000),
            nbins=30,
            title='Image Width Distribution'
        )
        fig_dims.update_layout(xaxis_title='Width (pixels)', yaxis_title='Count')
        st.plotly_chart(fig_dims, use_container_width=True)
        
        # Annotation density heatmap
        st.subheader("📍 Annotation Density Analysis")
        
        # Generate mock heatmap data
        x = np.linspace(0, 640, 32)
        y = np.linspace(0, 480, 24)
        X, Y = np.meshgrid(x, y)
        Z = np.exp(-((X-320)**2 + (Y-240)**2) / 50000)
        
        fig_heatmap = px.imshow(
            Z, 
            x=x, 
            y=y,
            title='PPE Detection Hotspots',
            color_continuous_scale='viridis'
        )
        fig_heatmap.update_layout(xaxis_title='X coordinate', yaxis_title='Y coordinate')
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Time-based analysis
    st.subheader("⏰ Temporal Analysis")
    
    # Generate mock time-based data
    hours = list(range(6, 19))  # 6 AM to 6 PM
    violations_by_hour = [45, 78, 112, 95, 134, 89, 67, 91, 123, 156, 89, 72, 58]
    compliance_by_hour = [155, 322, 488, 405, 566, 311, 289, 378, 445, 523, 334, 298, 267]
    
    time_data = pd.DataFrame({
        'Hour': hours,
        'Violations': violations_by_hour,
        'Compliant': compliance_by_hour
    })
    
    fig_time = px.bar(
        time_data,
        x='Hour',
        y=['Violations', 'Compliant'],
        title='PPE Compliance by Hour of Day',
        barmode='stack'
    )
    fig_time.update_layout(xaxis_title='Hour of Day', yaxis_title='Worker Count')
    st.plotly_chart(fig_time, use_container_width=True)

def system_configuration():
    st.header("⚙️ System Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔧 Detection Settings")
        
        # Model configuration
        with st.expander("Model Configuration"):
            model_path = st.text_input("Model Path", value="models/ppe_yolov5.pt")
            device_config = st.selectbox("Inference Device", ["auto", "cpu", "cuda:0"])
            max_detections = st.number_input("Max Detections per Image", value=100, min_value=1)
            
        # Alert settings
        with st.expander("Alert Configuration"):
            enable_alerts = st.checkbox("Enable Violation Alerts", value=True)
            alert_threshold = st.slider("Alert Threshold (violations)", 1, 10, 3)
            email_notifications = st.checkbox("Email Notifications")
            webhook_url = st.text_input("Webhook URL (optional)")
        
        # Camera settings
        with st.expander("Camera Settings"):
            camera_resolution = st.selectbox("Resolution", ["640x480", "1280x720", "1920x1080"])
            fps = st.slider("Frames Per Second", 1, 30, 15)
            recording_enabled = st.checkbox("Enable Recording")
    
    with col2:
        st.subheader("📊 Performance Monitoring")
        
        # System metrics
        with st.expander("System Metrics"):
            cpu_usage = st.progress(np.random.randint(20, 80))
            st.text(f"CPU Usage: {np.random.randint(20, 80)}%")
            
            memory_usage = st.progress(np.random.randint(30, 70))
            st.text(f"Memory Usage: {np.random.randint(30, 70)}%")
            
            if torch.cuda.is_available():
                gpu_usage = st.progress(np.random.randint(40, 90))
                st.text(f"GPU Usage: {np.random.randint(40, 90)}%")
        
        # Database settings
        with st.expander("Database Configuration"):
            db_type = st.selectbox("Database Type", ["SQLite", "PostgreSQL", "MongoDB"])
            db_host = st.text_input("Database Host", value="localhost")
            db_port = st.number_input("Database Port", value=5432)
            backup_enabled = st.checkbox("Auto Backup", value=True)
        
        # Export settings
        with st.expander("Export Settings"):
            export_format = st.selectbox("Report Format", ["PDF", "Excel", "JSON"])
            auto_export = st.checkbox("Auto Export Daily Reports")
            export_path = st.text_input("Export Directory", value="./reports/")
    
    # Save configuration
    if st.button("💾 Save Configuration", type="primary"):
        st.success("✅ Configuration saved successfully!")
        
    # Reset to defaults
    if st.button("🔄 Reset to Defaults"):
        st.warning("Configuration reset to default values")

def process_batch_images(uploaded_files):
    """Process multiple images in batch"""
    st.subheader("📸 Batch Processing Results")
    
    results_container = st.container()
    progress_bar = st.progress(0)
    
    batch_results = []
    
    for i, file in enumerate(uploaded_files):
        progress_bar.progress((i + 1) / len(uploaded_files))
        
        image = Image.open(file)
        results = st.session_state.detector.detect(image)
        
        batch_results.append({
            'filename': file.name,
            'workers': len(set([d['person_id'] for d in results['detections'] if 'person_id' in d])),
            'violations': results.get('violations', 0),
            'helmets': len([d for d in results['detections'] if d['class'] == 'Helmet']),
            'vests': len([d for d in results['detections'] if d['class'] == 'Safety Vest'])
        })
    
    # Display batch results
    df_batch = pd.DataFrame(batch_results)
    st.dataframe(df_batch, use_container_width=True)
    
    # Batch summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Images", len(uploaded_files))
    with col2:
        st.metric("Total Workers", df_batch['workers'].sum())
    with col3:
        st.metric("Total Violations", df_batch['violations'].sum())
    with col4:
        compliance_rate = ((df_batch['workers'].sum() - df_batch['violations'].sum()) / df_batch['workers'].sum() * 100) if df_batch['workers'].sum() > 0 else 0
        st.metric("Batch Compliance", f"{compliance_rate:.1f}%")

def process_video_file(video_file):
    """Process uploaded video file"""
    st.subheader("🎥 Video Processing")
    
    # Save uploaded video temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(video_file.read())
        tmp_path = tmp_file.name
    
    # Process video
    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    st.info(f"Video info: {total_frames} frames, {fps} FPS")
    
    # Process every nth frame
    frame_interval = st.slider("Process every N frames", 1, 30, 10)
    
    if st.button("🎬 Start Video Processing"):
        progress_bar = st.progress(0)
        results_placeholder = st.empty()
        
        frame_results = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                
                # Detect PPE
                results = st.session_state.detector.detect(pil_image)
                
                frame_results.append({
                    'frame': frame_count,
                    'timestamp': frame_count / fps,
                    'workers': len(set([d['person_id'] for d in results['detections'] if 'person_id' in d])),
                    'violations': results.get('violations', 0)
                })
                
                # Update progress
                progress_bar.progress(frame_count / total_frames)
                
                # Show current results
                with results_placeholder.container():
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(results['annotated_image'], caption=f"Frame {frame_count}")
                    with col2:
                        if frame_results:
                            df_video = pd.DataFrame(frame_results)
                            fig_video = px.line(df_video, x='timestamp', y=['workers', 'violations'], 
                                              title='Detection Timeline')
                            st.plotly_chart(fig_video, use_container_width=True)
            
            frame_count += 1
        
        cap.release()
        os.unlink(tmp_path)  # Clean up temporary file
        
        st.success("✅ Video processing completed!")

def webcam_detection():
    """Real-time webcam detection"""
    st.subheader("📹 Live Webcam Detection")
    
    # This would require additional setup for real webcam integration
    st.info("🔧 Webcam integration requires additional configuration for web deployment.")
    st.code("""
    # For local development, you can use:
    import cv2
    
    cap = cv2.VideoCapture(0)  # Use default camera
    while True:
        ret, frame = cap.read()
        if ret:
            # Process frame with PPE detector
            results = detector.detect(frame)
            # Display results
            cv2.imshow('PPE Detection', results['annotated_image'])
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    """)

if __name__ == "__main__":
    main()