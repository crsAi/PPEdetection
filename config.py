"""
Configuration file for PPE Detection System
Contains all system configurations, model parameters, and settings
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

class Config:
    """Main configuration class for PPE Detection System"""
    
    # Project Information
    PROJECT_NAME = "SafeBuild PPE Detection System"
    VERSION = "1.0.0"
    AUTHOR = "SafeBuild Constructions"
    
    # Paths Configuration
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    LOGS_DIR = BASE_DIR / "logs"
    REPORTS_DIR = BASE_DIR / "reports"
    TEMP_DIR = BASE_DIR / "temp"
    
    # Create directories if they don't exist
    for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR, TEMP_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # Dataset Configuration
    DATASET_CONFIG = {
        "roboflow": {
            "workspace": "roboflow-universe-projects",
            "project": "personal-protective-equipment-combined-model",
            "version": 1,
            "format": "yolov5",
            "api_key": os.getenv("ROBOFLOW_API_KEY", ""),
            "url": "https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-combined-model"
        },
        "local_path": str(DATA_DIR / "ppe_dataset"),
        "download_path": str(DATA_DIR / "downloads"),
        "processed_path": str(DATA_DIR / "processed")
    }
    
    # PPE Classes Configuration
    PPE_CLASSES = {
        0: {"name": "Helmet", "required": True, "color": (0, 255, 0), "priority": "HIGH"},
        1: {"name": "Safety Vest", "required": True, "color": (255, 165, 0), "priority": "HIGH"},
        2: {"name": "Person", "required": False, "color": (255, 0, 0), "priority": "MEDIUM"},
        3: {"name": "Gloves", "required": False, "color": (255, 0, 255), "priority": "LOW"},
        4: {"name": "Safety Boots", "required": False, "color": (0, 255, 255), "priority": "MEDIUM"},
        5: {"name": "Mask", "required": False, "color": (128, 0, 128), "priority": "MEDIUM"}
    }
    
    # Model Configuration
    MODEL_CONFIG = {
        "architecture": "yolov5s",
        "input_size": (640, 640),
        "num_classes": len(PPE_CLASSES),
        "pretrained": True,
        "weights_path": str(MODELS_DIR / "ppe_yolov5.pt"),
        "device": "auto",  # auto, cpu, cuda:0
        "half_precision": False,
        "onnx_export": True
    }
    
    # Training Configuration
    TRAINING_CONFIG = {
        "epochs": 100,
        "batch_size": 16,
        "learning_rate": 0.001,
        "weight_decay": 0.0005,
        "momentum": 0.937,
        "optimizer": "AdamW",  # SGD, Adam, AdamW
        "scheduler": "cosine",  # step, cosine, exponential
        "patience": 20,
        "min_delta": 0.001,
        "save_best_only": True,
        "save_period": 10,
        "warmup_epochs": 3,
        "mixup_alpha": 0.0,
        "cutmix_alpha": 0.0,
        "label_smoothing": 0.0
    }
    
    # Data Augmentation Configuration
    AUGMENTATION_CONFIG = {
        "enabled": True,
        "probability": 0.8,
        "transforms": {
            "rotation": {"limit": 15, "probability": 0.7},
            "brightness": {"limit": 0.2, "probability": 0.7},
            "contrast": {"limit": 0.2, "probability": 0.7},
            "saturation": {"limit": 0.2, "probability": 0.5},
            "hue": {"limit": 10, "probability": 0.5},
            "horizontal_flip": {"probability": 0.5},
            "vertical_flip": {"probability": 0.1},
            "gaussian_noise": {"var_limit": (10, 50), "probability": 0.2},
            "motion_blur": {"blur_limit": 3, "probability": 0.2},
            "gaussian_blur": {"blur_limit": 3, "probability": 0.1},
            "mixup": {"alpha": 0.2, "probability": 0.1},
            "cutout": {"num_holes": 4, "max_h_size": 32, "max_w_size": 32, "probability": 0.2}
        }
    }
    
    # Detection Configuration
    DETECTION_CONFIG = {
        "confidence_threshold": 0.5,
        "nms_threshold": 0.4,
        "max_detections": 100,
        "multi_label": True,
        "agnostic_nms": False,
        "merge_overlapping": True,
        "overlap_threshold": 0.7
    }
    
    # Compliance Rules Configuration
    COMPLIANCE_CONFIG = {
        "required_ppe": ["Helmet", "Safety Vest"],
        "conditional_requirements": {
            "construction_zone": ["Helmet", "Safety Vest", "Safety Boots"],
            "chemical_area": ["Helmet", "Safety Vest", "Gloves", "Mask"],
            "height_work": ["Helmet", "Safety Vest", "Safety Boots"]
        },
        "violation_scoring": {
            "helmet_missing": 10,
            "vest_missing": 8,
            "boots_missing": 5,
            "gloves_missing": 3,
            "mask_missing": 6
        },
        "alert_thresholds": {
            "low": 3,
            "medium": 6,
            "high": 10,
            "critical": 15
        }
    }
    
    # Monitoring Configuration
    MONITORING_CONFIG = {
        "real_time_enabled": True,
        "fps_target": 15,
        "buffer_size": 100,
        "alert_cooldown": 30,  # seconds
        "save_violations": True,
        "save_compliant": False,
        "video_recording": {
            "enabled": False,
            "duration": 300,  # seconds
            "quality": "medium",
            "format": "mp4"
        }
    }
    
    # Alert Configuration
    ALERT_CONFIG = {
        "enabled": True,
        "channels": {
            "email": {
                "enabled": False,
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "username": os.getenv("EMAIL_USERNAME", ""),
                "password": os.getenv("EMAIL_PASSWORD", ""),
                "recipients": ["safety@safebuild.com"]
            },
            "webhook": {
                "enabled": False,
                "url": os.getenv("WEBHOOK_URL", ""),
                "timeout": 10,
                "retry_attempts": 3
            },
            "sms": {
                "enabled": False,
                "service": "twilio",
                "account_sid": os.getenv("TWILIO_SID", ""),
                "auth_token": os.getenv("TWILIO_TOKEN", ""),
                "phone_numbers": ["+1234567890"]
            },
            "database": {
                "enabled": True,
                "log_all_events": True
            }
        },
        "message_templates": {
            "violation": "PPE Violation Detected: {violation_type} at {location} - {timestamp}",
            "compliance": "Full PPE Compliance Restored at {location} - {timestamp}",
            "system_error": "PPE Detection System Error: {error_message} - {timestamp}"
        }
    }
    
    # Database Configuration
    DATABASE_CONFIG = {
        "type": "sqlite",  # sqlite, postgresql, mysql
        "sqlite": {
            "path": str(BASE_DIR / "ppe_detection.db")
        },
        "postgresql": {
            "host": os.getenv("DB_HOST", "localhost"),
            "port": int(os.getenv("DB_PORT", "5432")),
            "database": os.getenv("DB_NAME", "ppe_detection"),
            "username": os.getenv("DB_USER", ""),
            "password": os.getenv("DB_PASSWORD", "")
        },
        "backup": {
            "enabled": True,
            "frequency": "daily",  # hourly, daily, weekly
            "retention_days": 30,
            "compression": True
        }
    }
    
    # Camera Configuration
    CAMERA_CONFIG = {
        "default_source": 0,  # 0 for webcam, URL for IP camera
        "resolution": (1280, 720),
        "fps": 30,
        "exposure": "auto",
        "gain": "auto",
        "focus": "auto",
        "multiple_cameras": {
            "enabled": False,
            "sources": [0, 1, "rtsp://camera1.local", "rtsp://camera2.local"],
            "sync_detection": True
        }
    }
    
    # Performance Configuration
    PERFORMANCE_CONFIG = {
        "max_cpu_usage": 80,  # percentage
        "max_memory_usage": 85,  # percentage
        "gpu_memory_fraction": 0.8,
        "thread_pool_size": 4,
        "batch_processing_size": 8,
        "cache_size": 1000,  # number of processed frames to cache
        "optimization": {
            "tensorrt": False,
            "quantization": False,
            "pruning": False
        }
    }
    
    # Logging Configuration
    LOGGING_CONFIG = {
        "level": "INFO",  # DEBUG, INFO, WARNING, ERROR, CRITICAL
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file_logging": {
            "enabled": True,
            "path": str(LOGS_DIR / "ppe_detection.log"),
            "max_size": "10MB",
            "backup_count": 5,
            "rotation": "size"  # size, time
        },
        "console_logging": {
            "enabled": True,
            "colored": True
        }
    }
    
    # API Configuration
    API_CONFIG = {
        "enabled": False,
        "host": "0.0.0.0",
        "port": 8000,
        "debug": False,
        "cors_enabled": True,
        "rate_limiting": {
            "enabled": True,
            "requests_per_minute": 60
        },
        "authentication": {
            "enabled": False,
            "method": "api_key",  # api_key, jwt, oauth
            "api_keys": [os.getenv("API_KEY", "")]
        }
    }
    
    # Streamlit Configuration
    STREAMLIT_CONFIG = {
        "page_title": "SafeBuild PPE Detection System",
        "page_icon": "🚧",
        "layout": "wide",
        "sidebar_state": "expanded",
        "theme": {
            "primary_color": "#2E86AB",
            "background_color": "#FFFFFF",
            "secondary_background_color": "#F0F2F6",
            "text_color": "#262730"
        },
        "upload_limits": {
            "max_file_size": "100MB",
            "allowed_extensions": [".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov"]
        }
    }
    
    # Validation Configuration
    VALIDATION_CONFIG = {
        "metrics": ["precision", "recall", "f1_score", "map", "map50", "map75"],
        "validation_frequency": 10,  # epochs
        "test_time_augmentation": False,
        "confidence_threshold_sweep": {
            "enabled": True,
            "start": 0.1,
            "end": 0.9,
            "step": 0.1
        },
        "nms_threshold_sweep": {
            "enabled": True,
            "start": 0.1,
            "end": 0.9,
            "step": 0.1
        }
    }
    
    # Export Configuration
    EXPORT_CONFIG = {
        "formats": ["onnx", "torchscript", "tensorrt"],
        "optimization": {
            "dynamic_axes": True,
            "opset_version": 11,
            "simplify": True
        },
        "quantization": {
            "enabled": False,
            "precision": "int8"  # int8, fp16
        }
    }

class DevelopmentConfig(Config):
    """Development environment configuration"""
    DETECTION_CONFIG = Config.DETECTION_CONFIG.copy()
    DETECTION_CONFIG["confidence_threshold"] = 0.3  # Lower threshold for development
    
    LOGGING_CONFIG = Config.LOGGING_CONFIG.copy()
    LOGGING_CONFIG["level"] = "DEBUG"
    
    API_CONFIG = Config.API_CONFIG.copy()
    API_CONFIG["debug"] = True

class ProductionConfig(Config):
    """Production environment configuration"""
    DETECTION_CONFIG = Config.DETECTION_CONFIG.copy()
    DETECTION_CONFIG["confidence_threshold"] = 0.6  # Higher threshold for production
    
    PERFORMANCE_CONFIG = Config.PERFORMANCE_CONFIG.copy()
    PERFORMANCE_CONFIG["optimization"]["tensorrt"] = True
    PERFORMANCE_CONFIG["optimization"]["quantization"] = True
    
    ALERT_CONFIG = Config.ALERT_CONFIG.copy()
    ALERT_CONFIG["channels"]["email"]["enabled"] = True
    ALERT_CONFIG["channels"]["webhook"]["enabled"] = True

class TestingConfig(Config):
    """Testing environment configuration"""
    DATABASE_CONFIG = Config.DATABASE_CONFIG.copy()
    DATABASE_CONFIG["sqlite"]["path"] = str(Config.BASE_DIR / "test_ppe_detection.db")
    
    TRAINING_CONFIG = Config.TRAINING_CONFIG.copy()
    TRAINING_CONFIG["epochs"] = 5  # Shorter training for tests
    
    DATASET_CONFIG = Config.DATASET_CONFIG.copy()
    DATASET_CONFIG["local_path"] = str(Config.DATA_DIR / "test_dataset")

# Environment-based configuration selection
def get_config():
    """Get configuration based on environment variable"""
    env = os.getenv("PPE_ENV", "development").lower()
    
    if env == "production":
        return ProductionConfig()
    elif env == "testing":
        return TestingConfig()
    else:
        return DevelopmentConfig()

# Configuration validation
def validate_config(config):
    """Validate configuration settings"""
    errors = []
    
    # Check required directories
    required_dirs = [config.DATA_DIR, config.MODELS_DIR, config.LOGS_DIR]
    for directory in required_dirs:
        if not directory.exists():
            errors.append(f"Required directory does not exist: {directory}")
    
    # Check model configuration
    if not (0 < config.DETECTION_CONFIG["confidence_threshold"] <= 1):
        errors.append("Confidence threshold must be between 0 and 1")
    
    if not (0 < config.DETECTION_CONFIG["nms_threshold"] <= 1):
        errors.append("NMS threshold must be between 0 and 1")
    
    # Check training configuration
    if config.TRAINING_CONFIG["batch_size"] <= 0:
        errors.append("Batch size must be positive")
    
    if config.TRAINING_CONFIG["learning_rate"] <= 0:
        errors.append("Learning rate must be positive")
    
    # Check performance limits
    if not (0 < config.PERFORMANCE_CONFIG["max_cpu_usage"] <= 100):
        errors.append("Max CPU usage must be between 0 and 100")
    
    if not (0 < config.PERFORMANCE_CONFIG["max_memory_usage"] <= 100):
        errors.append("Max memory usage must be between 0 and 100")
    
    return errors

# Utility functions
def save_config_to_file(config, filepath: str):
    """Save configuration to YAML file"""
    import yaml
    
    config_dict = {}
    for attr in dir(config):
        if not attr.startswith('_') and attr.isupper():
            config_dict[attr] = getattr(config, attr)
    
    with open(filepath, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)

def load_config_from_file(filepath: str):
    """Load configuration from YAML file"""
    import yaml
    
    with open(filepath, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Create a dynamic config class
    class CustomConfig(Config):
        pass
    
    for key, value in config_dict.items():
        setattr(CustomConfig, key, value)
    
    return CustomConfig()

def print_config_summary(config):
    """Print a summary of the current configuration"""
    print(f"PPE Detection System Configuration Summary")
    print(f"========================================")
    print(f"Project: {config.PROJECT_NAME} v{config.VERSION}")
    print(f"Environment: {os.getenv('PPE_ENV', 'development')}")
    print(f"Model Architecture: {config.MODEL_CONFIG['architecture']}")
    print(f"Input Size: {config.MODEL_CONFIG['input_size']}")
    print(f"Number of Classes: {config.MODEL_CONFIG['num_classes']}")
    print(f"Confidence Threshold: {config.DETECTION_CONFIG['confidence_threshold']}")
    print(f"NMS Threshold: {config.DETECTION_CONFIG['nms_threshold']}")
    print(f"Data Directory: {config.DATA_DIR}")
    print(f"Models Directory: {config.MODELS_DIR}")
    print(f"Logging Level: {config.LOGGING_CONFIG['level']}")
    print(f"========================================")

# Initialize configuration
current_config = get_config()

# Validate configuration on import
validation_errors = validate_config(current_config)
if validation_errors:
    print("Configuration validation errors:")
    for error in validation_errors:
        print(f"  - {error}")
    print("Please fix these errors before running the system.")