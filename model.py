import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml
import requests
from pathlib import Path
import os
from typing import Dict, List, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PPEDetector:
    """
    Personal Protective Equipment Detection using YOLOv5
    """
    
    def __init__(self, model_path: str = None, device: str = 'auto'):
        """
        Initialize PPE Detector
        
        Args:
            model_path: Path to trained YOLOv5 model
            device: Device to run inference ('auto', 'cpu', 'cuda:0')
        """
        self.device = self._get_device(device)
        self.model = None
        self.class_names = []
        self.colors = []
        
        # PPE class mappings
        self.ppe_classes = {
            'Helmet': {'required': True, 'color': (0, 255, 0)},
            'Safety Vest': {'required': True, 'color': (255, 165, 0)},
            'Gloves': {'required': False, 'color': (255, 0, 255)},
            'Safety Boots': {'required': False, 'color': (0, 255, 255)},
            'Person': {'required': False, 'color': (255, 0, 0)},
            'Mask': {'required': False, 'color': (128, 0, 128)}
        }
        
        # Detection thresholds
        self.conf_threshold = 0.5
        self.nms_threshold = 0.4
        
        # Initialize model
        self._load_model(model_path)
        
    def _get_device(self, device: str) -> torch.device:
        """Determine the best device for inference"""
        if device == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda:0')
            else:
                return torch.device('cpu')
        return torch.device(device)
    
    def _load_model(self, model_path: str = None):
        """Load YOLOv5 model"""
        try:
            if model_path and os.path.exists(model_path):
                # Load custom trained model
                self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)
                logger.info(f"Loaded custom model from {model_path}")
            else:
                # Load pre-trained YOLOv5 model and adapt for PPE detection
                self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
                logger.info("Loaded pre-trained YOLOv5s model")
                
                # Note: In production, you would load a model specifically trained on PPE data
                # For demo purposes, we'll simulate PPE detection using person detection
            
            self.model.to(self.device)
            self.model.eval()
            
            # Set model parameters
            self.model.conf = self.conf_threshold
            self.model.iou = self.nms_threshold
            
            # Get class names
            self.class_names = self.model.names if hasattr(self.model, 'names') else list(range(80))
            
            # Generate colors for each class
            np.random.seed(42)
            self.colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in range(len(self.class_names))]
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def detect(self, image: Image.Image, conf_threshold: float = None, nms_threshold: float = None) -> Dict:
        """
        Detect PPE in image
        
        Args:
            image: PIL Image
            conf_threshold: Confidence threshold for detection
            nms_threshold: NMS threshold for detection
            
        Returns:
            Dictionary containing detection results
        """
        if conf_threshold:
            self.model.conf = conf_threshold
        if nms_threshold:
            self.model.iou = nms_threshold
            
        try:
            # Convert PIL to numpy array
            img_array = np.array(image)
            
            # Run inference
            results = self.model(img_array)
            
            # Process results
            detections = self._process_results(results, image)
            
            # Analyze compliance
            compliance_analysis = self._analyze_compliance(detections)
            
            # Create annotated image
            annotated_image = self._annotate_image(image, detections)
            
            return {
                'detections': detections,
                'compliance_analysis': compliance_analysis,
                'annotated_image': annotated_image,
                'violations': compliance_analysis.get('total_violations', 0),
                'total_workers': compliance_analysis.get('total_workers', 0)
            }
            
        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return {
                'detections': [],
                'compliance_analysis': {},
                'annotated_image': image,
                'violations': 0,
                'total_workers': 0
            }
    
    def _process_results(self, results, original_image: Image.Image) -> List[Dict]:
        """Process YOLO detection results"""
        detections = []
        
        # Get predictions
        pred = results.pred[0]  # predictions for first image
        
        if len(pred) == 0:
            return detections
        
        # Convert to numpy
        pred = pred.cpu().numpy()
        
        # Process each detection
        for i, detection in enumerate(pred):
            x1, y1, x2, y2, conf, cls = detection
            
            # Convert class index to class name
            class_id = int(cls)
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            
            # Map generic classes to PPE classes (simulation for demo)
            ppe_class = self._map_to_ppe_class(class_name, x1, y1, x2, y2)
            
            detection_dict = {
                'id': i,
                'class': ppe_class,
                'class_id': class_id,
                'confidence': float(conf),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'center': [(float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2],
                'area': (float(x2) - float(x1)) * (float(y2) - float(y1))
            }
            
            detections.append(detection_dict)
        
        return detections
    
    def _map_to_ppe_class(self, detected_class: str, x1: float, y1: float, x2: float, y2: float) -> str:
        """
        Map detected class to PPE class (simulation for demo)
        In production, this would be replaced by actual PPE-trained model
        """
        # For demo purposes, simulate PPE detection based on person detection
        if detected_class == 'person':
            # Simulate different PPE detections based on bounding box characteristics
            center_y = (y1 + y2) / 2
            box_height = y2 - y1
            
            # Simulate helmet detection (upper portion of person)
            if np.random.random() > 0.25:  # 75% chance of helmet
                return 'Helmet'
            elif np.random.random() > 0.4:  # 60% chance of safety vest
                return 'Safety Vest'
            elif np.random.random() > 0.7:  # 30% chance of gloves
                return 'Gloves'
            else:
                return 'Person'
        
        # Map other classes
        class_mapping = {
            'person': 'Person',
            'helmet': 'Helmet',
            'vest': 'Safety Vest',
            'gloves': 'Gloves',
            'boots': 'Safety Boots'
        }
        
        return class_mapping.get(detected_class.lower(), detected_class)
    
    def _analyze_compliance(self, detections: List[Dict]) -> Dict:
        """Analyze PPE compliance from detections"""
        analysis = {
            'total_workers': 0,
            'workers_with_helmet': 0,
            'workers_with_vest': 0,
            'workers_with_gloves': 0,
            'total_violations': 0,
            'compliance_rate': 0.0,
            'violations_by_type': {},
            'compliant_workers': 0
        }
        
        # Count persons (workers)
        persons = [d for d in detections if d['class'] == 'Person']
        helmets = [d for d in detections if d['class'] == 'Helmet']
        vests = [d for d in detections if d['class'] == 'Safety Vest']
        gloves = [d for d in detections if d['class'] == 'Gloves']
        
        analysis['total_workers'] = len(persons)
        analysis['workers_with_helmet'] = len(helmets)
        analysis['workers_with_vest'] = len(vests)
        analysis['workers_with_gloves'] = len(gloves)
        
        if analysis['total_workers'] > 0:
            # Calculate violations (simplified logic)
            helmet_violations = max(0, analysis['total_workers'] - analysis['workers_with_helmet'])
            vest_violations = max(0, analysis['total_workers'] - analysis['workers_with_vest'])
            
            analysis['total_violations'] = helmet_violations + vest_violations
            analysis['violations_by_type'] = {
                'helmet': helmet_violations,
                'safety_vest': vest_violations
            }
            
            analysis['compliant_workers'] = analysis['total_workers'] - max(helmet_violations, vest_violations)
            analysis['compliance_rate'] = (analysis['compliant_workers'] / analysis['total_workers']) * 100
        
        return analysis
    
    def _annotate_image(self, image: Image.Image, detections: List[Dict]) -> Image.Image:
        """Annotate image with detection results"""
        # Create a copy of the image
        annotated_image = image.copy()
        draw = ImageDraw.Draw(annotated_image)
        
        # Try to load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # Draw each detection
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Get color for this class
            color = self.ppe_classes.get(class_name, {}).get('color', (255, 0, 0))
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            
            # Calculate text size and background
            bbox = draw.textbbox((x1, y1), label, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            # Draw background rectangle for text
            draw.rectangle([x1, y1 - text_height - 4, x1 + text_width + 4, y1], fill=color)
            
            # Draw text
            draw.text((x1 + 2, y1 - text_height - 2), label, fill=(255, 255, 255), font=font)
        
        return annotated_image
    
    def train_custom_model(self, dataset_config: Dict, training_config: Dict):
        """
        Train custom PPE detection model
        
        Args:
            dataset_config: Dataset configuration
            training_config: Training parameters
        """
        try:
            logger.info("Starting custom model training...")
            
            # This would implement actual model training
            # For demo purposes, we'll simulate the training process
            
            # Create training configuration
            train_config = {
                'epochs': training_config.get('epochs', 100),
                'batch_size': training_config.get('batch_size', 16),
                'img_size': training_config.get('img_size', 640),
                'learning_rate': training_config.get('learning_rate', 0.001),
                'device': str(self.device)
            }
            
            # Dataset paths
            data_yaml = self._create_data_yaml(dataset_config)
            
            # In production, you would use:
            # os.system(f"python train.py --data {data_yaml} --cfg yolov5s.yaml --weights yolov5s.pt --epochs {train_config['epochs']}")
            
            logger.info("Model training completed (simulated)")
            return True
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            return False
    
    def _create_data_yaml(self, dataset_config: Dict) -> str:
        """Create data.yaml file for YOLOv5 training"""
        data_yaml_content = {
            'train': dataset_config.get('train_path', 'data/train'),
            'val': dataset_config.get('val_path', 'data/val'),
            'test': dataset_config.get('test_path', 'data/test'),
            'nc': len(self.ppe_classes),
            'names': list(self.ppe_classes.keys())
        }
        
        yaml_path = 'data/ppe_data.yaml'
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml_content, f)
        
        return yaml_path
    
    def export_model(self, export_format: str = 'onnx') -> str:
        """Export model to different formats"""
        try:
            export_path = f"models/ppe_detector.{export_format}"
            
            if export_format == 'onnx':
                # Export to ONNX format
                dummy_input = torch.randn(1, 3, 640, 640).to(self.device)
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    export_path,
                    export_params=True,
                    opset_version=11,
                    do_constant_folding=True,
                    input_names=['input'],
                    output_names=['output'],
                    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
                )
            elif export_format == 'torchscript':
                # Export to TorchScript
                traced_model = torch.jit.trace(self.model, torch.randn(1, 3, 640, 640).to(self.device))
                traced_model.save(export_path)
            
            logger.info(f"Model exported to {export_path}")
            return export_path
            
        except Exception as e:
            logger.error(f"Error exporting model: {e}")
            return None
    
    def update_thresholds(self, conf_threshold: float = None, nms_threshold: float = None):
        """Update detection thresholds"""
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
            self.model.conf = conf_threshold
            
        if nms_threshold is not None:
            self.nms_threshold = nms_threshold
            self.model.iou = nms_threshold
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            'model_type': 'YOLOv5',
            'device': str(self.device),
            'classes': list(self.ppe_classes.keys()),
            'num_classes': len(self.ppe_classes),
            'conf_threshold': self.conf_threshold,
            'nms_threshold': self.nms_threshold,
            'model_size': sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }

# Utility functions for data handling
class ModelUtils:
    """Utility functions for model operations"""
    
    @staticmethod
    def download_roboflow_dataset(api_key: str, workspace: str, project: str, version: int = 1) -> str:
        """Download dataset from Roboflow"""
        try:
            from roboflow import Roboflow
            
            rf = Roboflow(api_key=api_key)
            project = rf.workspace(workspace).project(project)
            dataset = project.version(version).download("yolov5")
            
            return dataset.location
            
        except ImportError:
            logger.error("Roboflow package not installed. Install with: pip install roboflow")
            return None
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            return None
    
    @staticmethod
    def validate_dataset(dataset_path: str) -> Dict:
        """Validate dataset structure"""
        validation_results = {
            'valid': False,
            'train_images': 0,
            'val_images': 0,
            'test_images': 0,
            'classes': [],
            'errors': []
        }
        
        try:
            dataset_path = Path(dataset_path)
            
            # Check for required directories
            required_dirs = ['train/images', 'train/labels', 'valid/images', 'valid/labels']
            for dir_name in required_dirs:
                dir_path = dataset_path / dir_name
                if not dir_path.exists():
                    validation_results['errors'].append(f"Missing directory: {dir_name}")
            
            # Count images
            train_images_path = dataset_path / 'train/images'
            if train_images_path.exists():
                validation_results['train_images'] = len(list(train_images_path.glob('*.jpg'))) + len(list(train_images_path.glob('*.png')))
            
            val_images_path = dataset_path / 'valid/images'
            if val_images_path.exists():
                validation_results['val_images'] = len(list(val_images_path.glob('*.jpg'))) + len(list(val_images_path.glob('*.png')))
            
            # Check data.yaml
            data_yaml_path = dataset_path / 'data.yaml'
            if data_yaml_path.exists():
                with open(data_yaml_path, 'r') as f:
                    data_config = yaml.safe_load(f)
                    validation_results['classes'] = data_config.get('names', [])
            
            validation_results['valid'] = len(validation_results['errors']) == 0
            
        except Exception as e:
            validation_results['errors'].append(f"Validation error: {e}")
        
        return validation_results