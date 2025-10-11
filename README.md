# SafeBuild PPE Detection System

## Overview

The SafeBuild PPE Detection System is a comprehensive computer vision solution for automated Personal Protective Equipment (PPE) compliance monitoring on construction sites. This system uses YOLOv5 deep learning architecture to detect and monitor safety equipment in real-time, helping ensure worker safety and regulatory compliance.

## Features

### 🔍 Real-time Detection
- **Multi-PPE Detection**: Detects helmets, safety vests, gloves, safety boots, and masks
- **Live Monitoring**: Real-time video stream processing with instant alerts
- **Batch Processing**: Process multiple images or videos simultaneously
- **High Accuracy**: 95%+ detection accuracy with optimized YOLOv5 model

### 📊 Analytics & Reporting
- **Compliance Dashboard**: Visual analytics of safety compliance rates
- **Temporal Analysis**: Track safety patterns by time of day, day of week
- **Violation Tracking**: Detailed logs of safety violations with timestamps
- **Custom Reports**: Generate PDF/Excel reports for management

### 🎯 Smart Monitoring
- **Zone-based Rules**: Different PPE requirements for different work areas
- **Alert System**: Email, SMS, and webhook notifications for violations
- **Performance Metrics**: System performance monitoring and optimization
- **Data Export**: Export detection data in multiple formats

### 🚀 Easy Deployment
- **Web Interface**: User-friendly Streamlit interface
- **API Support**: RESTful API for integration with existing systems
- **Docker Ready**: Containerized deployment for easy scaling
- **Cloud Compatible**: Works with AWS, GCP, Azure platforms

## Dataset

This system uses the PPE detection dataset from Roboflow Universe:
- **Source**: https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-combined-model
- **Classes**: Helmet, Safety Vest, Person, Gloves, Safety Boots, Mask
- **Format**: YOLO v5 annotation format
- **Size**: 8,000+ labeled images with data augmentation

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)
- 8GB+ RAM recommended
- Webcam or IP camera (for live monitoring)

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/safebuild/ppe-detection-system.git
cd ppe-detection-system
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download pre-trained model**
```bash
python download_model.py
```

4. **Run the Streamlit app**
```bash
streamlit run app.py
```

5. **Open your browser** and navigate to `http://localhost:8501`

### Advanced Installation

#### Using Docker
```bash
# Build the Docker image
docker build -t ppe-detection .

# Run the container
docker run -p 8501:8501 -v $(pwd)/data:/app/data ppe-detection
```

#### Using Conda
```bash
# Create conda environment
conda create -n ppe-detection python=3.9
conda activate ppe-detection

# Install PyTorch with CUDA support
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt
```

## Usage

### 1. Web Interface (Streamlit)

Launch the web interface:
```bash
streamlit run app.py
```

**Features:**
- Upload single images or batch process multiple files
- Real-time webcam detection
- Video file processing
- Interactive analytics dashboard
- Model training interface
- System configuration panel

### 2. Command Line Interface

Process a single image:
```bash
python detect.py --source image.jpg --weights models/ppe_yolov5.pt --conf 0.5
```

Process a video:
```bash
python detect.py --source video.mp4 --weights models/ppe_yolov5.pt --save-txt
```

Batch process a directory:
```bash
python detect.py --source images/ --weights models/ppe_yolov5.pt --save-crop
```

### 3. API Usage

Start the API server:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

**API Endpoints:**
- `POST /detect/image` - Detect PPE in uploaded image
- `POST /detect/video` - Process video file
- `GET /health` - Health check
- `GET /metrics` - System metrics

Example API call:
```python
import requests

# Upload image for detection
with open('construction_site.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/detect/image', files=files)
    
results = response.json()
print(f"Detected {len(results['detections'])} objects")
```

### 4. Python Integration

```python
from model import PPEDetector
from PIL import Image

# Initialize detector
detector = PPEDetector(model_path='models/ppe_yolov5.pt')

# Load and process image
image = Image.open('construction_site.jpg')
results = detector.detect(image)

# Print results
print(f"Workers detected: {results['total_workers']}")
print(f"Violations: {results['violations']}")
print(f"Compliance rate: {results['compliance_analysis']['compliance_rate']:.1f}%")
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:
```bash
# Roboflow API
ROBOFLOW_API_KEY=your_roboflow_api_key

# Email notifications
EMAIL_USERNAME=your_email@company.com
EMAIL_PASSWORD=your_app_password

# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=ppe_detection
DB_USER=ppe_user
DB_PASSWORD=secure_password

# Webhook notifications
WEBHOOK_URL=https://your-webhook-endpoint.com

# SMS notifications (Twilio)
TWILIO_SID=your_twilio_sid
TWILIO_TOKEN=your_twilio_token

# API Security
API_KEY=your_secure_api_key
```

### Configuration Files

Main configuration is in `config.py`. Key settings:

```python
# Detection thresholds
DETECTION_CONFIG = {
    "confidence_threshold": 0.5,
    "nms_threshold": 0.4,
    "max_detections": 100
}

# PPE requirements by zone
COMPLIANCE_CONFIG = {
    "required_ppe": ["Helmet", "Safety Vest"],
    "conditional_requirements": {
        "construction_zone": ["Helmet", "Safety Vest", "Safety Boots"],
        "chemical_area": ["Helmet", "Safety Vest", "Gloves", "Mask"]
    }
}
```

## Training Custom Model

### 1. Prepare Dataset

Download dataset from Roboflow:
```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("personal-protective-equipment-combined-model")
dataset = project.version(1).download("yolov5")
```

### 2. Configure Training

Edit training parameters in `config.py`:
```python
TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 16,
    "learning_rate": 0.001,
    "img_size": 640
}
```

### 3. Start Training

Using the web interface:
1. Go to "Model Training" tab
2. Configure dataset and parameters
3. Click "Start Training"

Using command line:
```bash
python train.py --data data/ppe_data.yaml --cfg yolov5s.yaml --weights yolov5s.pt --epochs 100
```

### 4. Evaluate Model

```bash
python val.py --data data/ppe_data.yaml --weights runs/train/exp/weights/best.pt --img 640
```

## Data Analysis & EDA

The system includes comprehensive Exploratory Data Analysis tools:

```python
from data_utils import DataProcessor

# Initialize data processor
processor = DataProcessor('data/ppe_dataset')

# Load and analyze dataset
dataset_info = processor.load_dataset()

# Generate EDA report
eda_report = processor.generate_eda_report()

# Create visualizations
processor.visualize_dataset('dataset_analysis.png')

# Export summary
processor.export_dataset_summary('dataset_summary.json')
```

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Camera Feed   │    │   Image Upload  │    │   Video Files   │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌─────────────▼───────────────┐
                    │     PPE Detector Model      │
                    │      (YOLOv5 + Custom)      │
                    └─────────────┬───────────────┘
                                 │
                    ┌─────────────▼───────────────┐
                    │   Compliance Analyzer       │
                    │   (Rules Engine)            │
                    └─────────────┬───────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
┌─────────▼───────┐    ┌─────────▼───────┐    ┌─────────▼───────┐
│  Alert System   │    │   Dashboard     │    │   Database      │
│  (Email/SMS)    │    │   (Streamlit)   │    │   (SQLite/PG)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Performance Optimization

### GPU Acceleration
```python
# Enable GPU acceleration
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### Model Optimization
```python
# Export to ONNX for faster inference
model.export(format='onnx', dynamic=True, simplify=True)

# Use TensorRT for NVIDIA GPUs (requires TensorRT)
model.export(format='engine', half=True)
```

### Batch Processing
```python
# Process multiple images at once
batch_size = 8
for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    results = model(batch)
```

## Monitoring & Alerts

### Email Alerts
```python
# Configure email settings in config.py
ALERT_CONFIG = {
    "channels": {
        "email": {
            "enabled": True,
            "smtp_server": "smtp.gmail.com",
            "recipients": ["safety@company.com"]
        }
    }
}
```

### Webhook Integration
```python
# Send alerts to external systems
webhook_url = "https://hooks.slack.com/your-webhook"
violation_data = {
    "text": f"PPE Violation: {violation_type} at {location}",
    "timestamp": datetime.now().isoformat()
}
requests.post(webhook_url, json=violation_data)
```

### Database Logging
```python
# All detections are automatically logged
# Query violation history
violations = db.query("SELECT * FROM violations WHERE timestamp > ?", yesterday)
```

## Deployment

### Local Development
```bash
# Run with hot reload
streamlit run app.py --server.runOnSave true
```

### Production Deployment

#### Using Docker Compose
```yaml
version: '3.8'
services:
  ppe-detection:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    environment:
      - PPE_ENV=production
  
  postgres:
    image: postgres:13
    environment:
      POSTGRES_DB: ppe_detection
      POSTGRES_USER: ppe_user
      POSTGRES_PASSWORD: secure_password
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

#### Using Kubernetes
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ppe-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ppe-detection
  template:
    metadata:
      labels:
        app: ppe-detection
    spec:
      containers:
      - name: ppe-detection
        image: ppe-detection:latest
        ports:
        - containerPort: 8501
        env:
        - name: PPE_ENV
          value: "production"
```

### Cloud Deployment

#### AWS
```bash
# Deploy to AWS ECS
aws ecr create-repository --repository-name ppe-detection
docker build -t ppe-detection .
docker tag ppe-detection:latest 123456789.dkr.ecr.region.amazonaws.com/ppe-detection:latest
docker push 123456789.dkr.ecr.region.amazonaws.com/ppe-detection:latest
```

#### Google Cloud
```bash
# Deploy to Google Cloud Run
gcloud builds submit --tag gcr.io/PROJECT-ID/ppe-detection
gcloud run deploy --image gcr.io/PROJECT-ID/ppe-detection --platform managed
```

## API Reference

### Detection Endpoints

#### POST /detect/image
Upload and analyze a single image.

**Request:**
```bash
curl -X POST -F "file=@image.jpg" http://localhost:8000/detect/image
```

**Response:**
```json
{
  "detections": [
    {
      "class": "Helmet",
      "confidence": 0.95,
      "bbox": [100, 50, 200, 150]
    }
  ],
  "compliance_analysis": {
    "total_workers": 3,
    "compliant_workers": 2,
    "violations": 1,
    "compliance_rate": 66.7
  }
}
```

#### POST /detect/batch
Process multiple images at once.

#### GET /health
System health check.

#### GET /metrics
System performance metrics.

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Reduce batch size
   TRAINING_CONFIG["batch_size"] = 8
   
   # Use mixed precision
   MODEL_CONFIG["half_precision"] = True
   ```

2. **Low Detection Accuracy**
   ```python
   # Adjust confidence threshold
   DETECTION_CONFIG["confidence_threshold"] = 0.3
   
   # Retrain with more data
   # Add data augmentation
   ```

3. **Slow Processing**
   ```python
   # Use smaller model
   MODEL_CONFIG["architecture"] = "yolov5s"
   
   # Reduce input size
   MODEL_CONFIG["input_size"] = (416, 416)
   ```

### Debug Mode
```bash
# Enable debug logging
export PPE_ENV=development
streamlit run app.py
```

### Performance Profiling
```python
# Profile memory usage
python -m memory_profiler app.py

# Profile CPU usage
python -m cProfile -o profile.stats app.py
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/

# Run linting
flake8 .
black .
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

- **Documentation**: https://docs.safebuild-ppe.com
- **Issues**: https://github.com/safebuild/ppe-detection/issues
- **Email**: support@safebuild.com
- **Discord**: https://discord.gg/safebuild

## Acknowledgments

- **Roboflow** for providing the PPE dataset
- **Ultralytics** for the YOLOv5 implementation
- **Streamlit** for the web interface framework
- **SafeBuild Constructions** for project sponsorship

## Citation

If you use this system in your research, please cite:

```bibtex
@software{safebuild_ppe_detection,
  title={SafeBuild PPE Detection System},
  author={SafeBuild Constructions},
  year={2025},
  url={https://github.com/safebuild/ppe-detection-system}
}
```

---

**Version**: 1.0.0  
**Last Updated**: January 2025  
**Maintainer**: SafeBuild Development Team