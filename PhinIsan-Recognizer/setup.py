#!/usr/bin/env python3
"""
Setup script for PhinIsan-Recognizer
Automated installation and configuration

Usage:
    python setup.py --install-deps --download-data --train-models
"""

import os
import sys
import subprocess
import argparse
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_command(command: list, description: str = ""):
    """Run shell command with error handling"""
    try:
        logger.info(f"Running: {' '.join(command)}")
        if description:
            logger.info(f"Description: {description}")
        
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        logger.info(f"Command completed successfully")
        return result
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {e}")
        logger.error(f"Error output: {e.stderr}")
        raise

def install_dependencies():
    """Install Python dependencies"""
    try:
        logger.info("Installing Python dependencies...")
        
        # Upgrade pip
        run_command([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                   "Upgrading pip")
        
        # Install requirements
        if Path("requirements.txt").exists():
            run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                       "Installing requirements")
        else:
            logger.warning("requirements.txt not found, installing minimal dependencies")
            minimal_deps = [
                "tensorflow>=2.16.0", "numpy>=1.24.0", "scikit-learn>=1.3.0",
                "librosa>=0.10.0", "soundfile>=0.12.0", "gradio>=4.0.0",
                "matplotlib>=3.7.0", "seaborn>=0.12.0", "requests>=2.31.0"
            ]
            for dep in minimal_deps:
                run_command([sys.executable, "-m", "pip", "install", dep])
        
        logger.info("Dependencies installed successfully")
        
    except Exception as e:
        logger.error(f"Error installing dependencies: {e}")
        raise

def check_system_requirements():
    """Check system requirements"""
    try:
        logger.info("Checking system requirements...")
        
        # Check Python version
        if sys.version_info < (3, 8):
            raise RuntimeError("Python 3.8+ required")
        
        logger.info(f"Python version: {sys.version}")
        
        # Check for ffmpeg
        try:
            run_command(["ffmpeg", "-version"], "Checking ffmpeg")
            logger.info("ffmpeg is available")
        except:
            logger.warning("ffmpeg not found. Some audio processing features may not work.")
        
        # Check for yt-dlp
        try:
            run_command(["yt-dlp", "--version"], "Checking yt-dlp")
            logger.info("yt-dlp is available")
        except:
            logger.warning("yt-dlp not found. YouTube downloading will not work.")
        
        logger.info("System requirements check completed")
        
    except Exception as e:
        logger.error(f"Error checking requirements: {e}")
        raise

def setup_directories():
    """Create necessary directories"""
    try:
        logger.info("Setting up directories...")
        
        directories = [
            "dataset", "models", "logs", "exports", "audio_samples",
            "dataset/raw", "dataset/processed", "dataset/train", 
            "dataset/val", "dataset/test",
            "models/cnn", "models/cnn_lstm",
            "audio_samples/correct_predictions", "audio_samples/incorrect_predictions"
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {directory}")
        
        logger.info("Directories setup completed")
        
    except Exception as e:
        logger.error(f"Error setting up directories: {e}")
        raise

def download_sample_data():
    """Download sample data for testing"""
    try:
        logger.info("Downloading sample data...")
        
        if Path("01_download_dataset.py").exists():
            run_command([sys.executable, "01_download_dataset.py", "--max-videos", "5"], 
                       "Downloading sample data")
        else:
            logger.warning("01_download_dataset.py not found, skipping data download")
        
        logger.info("Sample data download completed")
        
    except Exception as e:
        logger.error(f"Error downloading sample data: {e}")
        logger.warning("Continuing without sample data...")

def create_sample_models():
    """Create sample models for testing"""
    try:
        logger.info("Creating sample models...")
        
        # Create dummy model files for testing
        dummy_models = [
            "models/cnn/phin_cnn2d_model.h5",
            "models/cnn_lstm/phin_cnn_lstm_model.h5"
        ]
        
        for model_path in dummy_models:
            model_file = Path(model_path)
            if not model_file.exists():
                model_file.parent.mkdir(parents=True, exist_ok=True)
                # Create a small dummy file
                model_file.write_text("# Dummy model file for testing\n")
                logger.info(f"Created dummy model: {model_path}")
        
        logger.info("Sample models created")
        
    except Exception as e:
        logger.error(f"Error creating sample models: {e}")
        raise

def verify_installation():
    """Verify installation by importing key modules"""
    try:
        logger.info("Verifying installation...")
        
        # Test imports
        test_imports = [
            ("tensorflow", "TensorFlow"),
            ("numpy", "NumPy"),
            ("librosa", "Librosa"),
            ("gradio", "Gradio")
        ]
        
        for module, name in test_imports:
            try:
                __import__(module)
                logger.info(f"✓ {name} imported successfully")
            except ImportError as e:
                logger.warning(f"✗ {name} import failed: {e}")
        
        logger.info("Installation verification completed")
        
    except Exception as e:
        logger.error(f"Error verifying installation: {e}")
        raise

def main():
    """Main setup function"""
    parser = argparse.ArgumentParser(description='Setup PhinIsan-Recognizer')
    parser.add_argument('--install-deps', action='store_true',
                       help='Install Python dependencies')
    parser.add_argument('--check-requirements', action='store_true',
                       help='Check system requirements')
    parser.add_argument('--setup-dirs', action='store_true',
                       help='Setup directories')
    parser.add_argument('--download-data', action='store_true',
                       help='Download sample data')
    parser.add_argument('--create-models', action='store_true',
                       help='Create sample models')
    parser.add_argument('--verify', action='store_true',
                       help='Verify installation')
    parser.add_argument('--all', action='store_true',
                       help='Run all setup steps')
    
    args = parser.parse_args()
    
    try:
        if args.all or args.check_requirements:
            check_system_requirements()
        
        if args.all or args.setup_dirs:
            setup_directories()
        
        if args.all or args.install_deps:
            install_dependencies()
        
        if args.all or args.download_data:
            download_sample_data()
        
        if args.all or args.create_models:
            create_sample_models()
        
        if args.all or args.verify:
            verify_installation()
        
        logger.info("✅ Setup completed successfully!")
        logger.info("\nNext steps:")
        logger.info("1. Download dataset: python 01_download_dataset.py")
        logger.info("2. Train CNN model: python 02_train_cnn.py")
        logger.info("3. Train CNN-LSTM model: python 03_train_cnn_lstm.py")
        logger.info("4. Evaluate models: python 04_evaluate.py")
        logger.info("5. Run web app: python app.py")
        
    except Exception as e:
        logger.error(f"❌ Setup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()