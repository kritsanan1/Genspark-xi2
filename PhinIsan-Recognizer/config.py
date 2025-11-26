"""
Configuration file for PhinIsan-Recognizer
Thai Traditional Isan Phin Music Pattern Recognition

This file contains all configuration parameters for the system.
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# ============================================
# PROJECT CONFIGURATION
# ============================================

PROJECT_NAME = "PhinIsan-Recognizer"
PROJECT_VERSION = "1.0.0"
PROJECT_DESCRIPTION = "Thai Traditional Isan Phin Music Pattern Recognition AI"

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
AUDIO_SAMPLES_DIR = os.path.join(BASE_DIR, "audio_samples")

# ============================================
# AUDIO CONFIGURATION
# ============================================

@dataclass
class AudioConfig:
    """Audio processing configuration"""
    # Basic audio parameters
    sample_rate: int = 16000
    duration: float = 3.0  # seconds
    n_channels: int = 1  # mono
    
    # Spectrogram parameters
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 1024
    fmin: float = 20.0
    fmax: float = 8000.0
    
    # Target shape for model input
    target_shape: Tuple[int, int, int] = (128, 94, 1)
    
    # Data augmentation parameters
    pitch_shift_range: Tuple[float, float] = (-2.0, 2.0)
    time_stretch_range: Tuple[float, float] = (0.8, 1.2)
    noise_factor: float = 0.1
    background_noise_ratio: float = 0.3

# ============================================
# MODEL CONFIGURATION
# ============================================

@dataclass
class ModelConfig:
    """Base model configuration"""
    # Model architecture
    input_shape: Tuple[int, int, int] = (128, 94, 1)
    num_classes: int = 8
    dropout_rate: float = 0.3
    use_batch_norm: bool = True
    activation: str = 'relu'
    
    # Training parameters
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    patience: int = 15
    
    # Transfer learning
    use_transfer_learning: bool = True
    transfer_model: str = 'VGG16'  # VGG16, VGG19, MobileNetV2
    freeze_base: bool = True
    unfreeze_at: int = 50

@dataclass
class CNN2DConfig(ModelConfig):
    """CNN 2D specific configuration"""
    # CNN specific parameters
    cnn_filters: List[int] = None
    cnn_kernel_sizes: List[Tuple[int, int]] = None
    cnn_pool_sizes: List[Tuple[int, int]] = None
    
    def __post_init__(self):
        if self.cnn_filters is None:
            self.cnn_filters = [32, 64, 128, 256]
        if self.cnn_kernel_sizes is None:
            self.cnn_kernel_sizes = [(3, 3)] * 4
        if self.cnn_pool_sizes is None:
            self.cnn_pool_sizes = [(2, 2)] * 4

@dataclass
class CNNLSTMConfig(ModelConfig):
    """CNN-LSTM specific configuration"""
    # LSTM parameters
    lstm_units: List[int] = None
    lstm_dropout: float = 0.3
    lstm_recurrent_dropout: float = 0.2
    use_bidirectional: bool = True
    return_sequences: bool = True
    
    # Attention parameters
    use_attention: bool = True
    attention_heads: int = 4
    attention_dim: int = 64
    
    # Dense layers
    dense_units: List[int] = None
    
    def __post_init__(self):
        if self.lstm_units is None:
            self.lstm_units = [128, 64]
        if self.dense_units is None:
            self.dense_units = [256, 128]

# ============================================
# DATASET CONFIGURATION
# ============================================

@dataclass
class DatasetConfig:
    """Dataset configuration"""
    # Phin patterns (Thai names)
    phin_patterns: Dict[str, str] = None
    youtube_channels: List[str] = None
    library_of_congress_urls: List[str] = None
    
    # Dataset split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # Download parameters
    max_videos_per_channel: int = 10
    use_synthetic_data: bool = True
    num_synthetic_samples: int = 50
    
    def __post_init__(self):
        if self.phin_patterns is None:
            self.phin_patterns = {
                'lay_teoy_khong': 'ลายเต้ยโขง',
                'lay_baisee_sukwan': 'ลายบายศรีสู่ขวัญ',
                'lay_yawsing': 'ลายย่าวซิ่ง',
                'lay_samarn': 'ลายสามัญ',
                'lay_serng': 'ลายเซิ้ง',
                'lay_torng': 'ลายตอง',
                'lay_laos': 'ลายลาว',
                'lay_songchan': 'ลายสองจังหวะ'
            }
        
        if self.youtube_channels is None:
            self.youtube_channels = [
                'https://www.youtube.com/@PhinIsanChannel',
                'https://www.youtube.com/@IsanMusicOfficial',
                'https://www.youtube.com/@KruPetchPhin',
                'https://www.youtube.com/@MolamIsan',
                'https://www.youtube.com/@TraditionalMusicTH'
            ]
        
        if self.library_of_congress_urls is None:
            self.library_of_congress_urls = [
                'https://www.loc.gov/collections/thai-and-lao-recording/',
                'https://www.loc.gov/item/afc2004000.afc2004003.1250/',
                'https://www.loc.gov/item/afc2004000.afc2004003.1251/'
            ]

# ============================================
# TRAINING CONFIGURATION
# ============================================

@dataclass
class TrainingConfig:
    """Training configuration"""
    # Model paths
    cnn_model_path: str = os.path.join(MODELS_DIR, "cnn", "phin_cnn2d_model.h5")
    cnn_lstm_model_path: str = os.path.join(MODELS_DIR, "cnn_lstm", "phin_cnn_lstm_model.h5")
    
    # Checkpoint paths
    cnn_checkpoint_path: str = os.path.join(MODELS_DIR, "cnn", "checkpoint", "cnn2d_best.h5")
    cnn_lstm_checkpoint_path: str = os.path.join(MODELS_DIR, "cnn_lstm", "checkpoint", "cnn_lstm_best.h5")
    
    # Log directories
    cnn_log_dir: str = os.path.join(LOGS_DIR, "cnn")
    cnn_lstm_log_dir: str = os.path.join(LOGS_DIR, "cnn_lstm")
    
    # Export paths
    export_dir: str = EXPORTS_DIR
    
    # Training parameters
    random_seed: int = 42
    validation_split: float = 0.2
    test_split: float = 0.1
    
    # Early stopping
    early_stopping_patience: int = 15
    early_stopping_monitor: str = 'val_accuracy'
    early_stopping_mode: str = 'max'
    
    # Learning rate scheduling
    reduce_lr_patience: int = 7
    reduce_lr_factor: float = 0.5
    reduce_lr_min_lr: float = 1e-7

# ============================================
# WEB APPLICATION CONFIGURATION
# ============================================

@dataclass
class WebAppConfig:
    """Web application configuration"""
    # Gradio settings
    gradio_server_name: str = "0.0.0.0"
    gradio_server_port: int = 7860
    gradio_share: bool = False
    gradio_debug: bool = False
    
    # Interface settings
    interface_title: str = "PhinIsan-Recognizer: Thai Traditional Phin Pattern Recognition"
    interface_description: str = "Upload phin audio files to classify traditional Isan music patterns"
    
    # Supported audio formats
    supported_formats: List[str] = None
    max_file_size_mb: int = 10
    
    # Language settings
    default_language: str = 'th'  # 'th' or 'en'
    
    def __post_init__(self):
        if self.supported_formats is None:
            self.supported_formats = ['wav', 'mp3', 'm4a', 'flac', 'ogg']

# ============================================
# EVALUATION CONFIGURATION
# ============================================

@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    # Output directory
    output_dir: str = os.path.join(BASE_DIR, "evaluation_results")
    
    # Metrics to calculate
    calculate_top_k_accuracy: bool = True
    k_values: List[int] = None
    
    # Visualization
    plot_confusion_matrix: bool = True
    plot_classification_report: bool = True
    plot_error_analysis: bool = True
    
    # Error analysis
    save_error_examples: bool = True
    max_error_examples: int = 5
    
    def __post_init__(self):
        if self.k_values is None:
            self.k_values = [3, 5]

# ============================================
# DEFAULT CONFIGURATION INSTANCES
# ============================================

# Create default configuration instances
default_audio_config = AudioConfig()
default_model_config = ModelConfig()
default_cnn2d_config = CNN2DConfig()
default_cnn_lstm_config = CNNLSTMConfig()
default_dataset_config = DatasetConfig()
default_training_config = TrainingConfig()
default_webapp_config = WebAppConfig()
default_evaluation_config = EvaluationConfig()

# ============================================
# CONFIGURATION VALIDATION
# ============================================

def validate_configurations():
    """Validate all configurations"""
    try:
        # Check audio configuration
        assert default_audio_config.sample_rate > 0
        assert default_audio_config.duration > 0
        assert default_audio_config.n_mels > 0
        
        # Check model configuration
        assert default_model_config.num_classes > 0
        assert 0 < default_model_config.learning_rate < 1
        assert 0 < default_model_config.dropout_rate < 1
        
        # Check dataset configuration
        assert sum([default_dataset_config.train_ratio, 
                   default_dataset_config.val_ratio, 
                   default_dataset_config.test_ratio]) == 1.0
        
        logger.info("✅ All configurations validated successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Configuration validation failed: {e}")
        return False

# ============================================
# LOGGER CONFIGURATION
# ============================================

import logging

def setup_logging(log_level: str = 'INFO', log_file: str = None):
    """Setup logging configuration"""
    try:
        # Create logs directory if it doesn't exist
        os.makedirs(LOGS_DIR, exist_ok=True)
        
        # Configure logging
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        if log_file:
            log_file_path = os.path.join(LOGS_DIR, log_file)
            logging.basicConfig(
                level=getattr(logging, log_level.upper()),
                format=log_format,
                handlers=[
                    logging.FileHandler(log_file_path),
                    logging.StreamHandler()
                ]
            )
        else:
            logging.basicConfig(
                level=getattr(logging, log_level.upper()),
                format=log_format
            )
        
        logger = logging.getLogger(__name__)
        logger.info("Logging setup completed")
        
    except Exception as e:
        print(f"Error setting up logging: {e}")
        raise

# ============================================
# MAIN CONFIGURATION MODULE
# ============================================

if __name__ == "__main__":
    # Validate configurations
    validate_configurations()
    
    # Setup logging
    setup_logging()
    
    logger = logging.getLogger(__name__)
    logger.info("Configuration module loaded successfully")
    logger.info(f"Project: {PROJECT_NAME} v{PROJECT_VERSION}")
    logger.info(f"Base directory: {BASE_DIR}")
    
    # Print configuration summary
    print("\n" + "="*60)
    print("CONFIGURATION SUMMARY")
    print("="*60)
    print(f"Audio Config: sample_rate={default_audio_config.sample_rate}, n_mels={default_audio_config.n_mels}")
    print(f"Model Config: num_classes={default_model_config.num_classes}, learning_rate={default_model_config.learning_rate}")
    print(f"Dataset Config: {len(default_dataset_config.phin_patterns)} phin patterns")
    print(f"Training Config: epochs={default_training_config.epochs}, batch_size={default_training_config.batch_size}")
    print("="*60)