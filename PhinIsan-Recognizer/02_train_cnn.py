#!/usr/bin/env python3
"""
Training script for CNN 2D model
PhinIsan-Recognizer CNN training with TensorBoard and callbacks

Usage:
    python 02_train_cnn.py --model-type cnn2d --epochs 100 --batch-size 32
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append('src')

from audio_processing import AudioDataset, AudioConfig
from cnn2d_model import PhinCNN2D, CNN2DConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/train_cnn.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_random_seeds(seed: int = 42):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def plot_training_history(history: dict, save_path: str):
    """Plot training history"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history['loss'], label='Training Loss')
        axes[0, 1].plot(history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-k accuracy
        if 'top_k_categorical_accuracy' in history:
            axes[1, 0].plot(history['top_k_categorical_accuracy'], label='Training Top-k Acc')
            axes[1, 0].plot(history['val_top_k_categorical_accuracy'], label='Val Top-k Acc')
            axes[1, 0].set_title('Top-k Categorical Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-k Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        else:
            axes[1, 0].text(0.5, 0.5, 'Top-k accuracy not available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
        
        # Learning rate (if available)
        if 'lr' in history:
            axes[1, 1].plot(history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning rate not available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training history plot saved to {save_path}")
        
    except Exception as e:
        logger.error(f"Error plotting training history: {e}")

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: list, save_path: str):
    """Plot confusion matrix"""
    try:
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                     xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confusion matrix saved to {save_path}")
        
    except Exception as e:
        logger.error(f"Error plotting confusion matrix: {e}")

def save_training_config(config: CNN2DConfig, save_path: str):
    """Save training configuration"""
    try:
        config_dict = {
            'input_shape': config.input_shape,
            'num_classes': config.num_classes,
            'dropout_rate': config.dropout_rate,
            'use_batch_norm': config.use_batch_norm,
            'activation': config.activation,
            'learning_rate': config.learning_rate,
            'batch_size': config.batch_size,
            'epochs': config.epochs,
            'patience': config.patience,
            'use_transfer_learning': config.use_transfer_learning,
            'transfer_model': config.transfer_model,
            'freeze_base': config.freeze_base,
            'unfreeze_at': config.unfreeze_at
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"Training configuration saved to {save_path}")
        
    except Exception as e:
        logger.error(f"Error saving training config: {e}")

def train_cnn_model(data_dir: str, model_config: CNN2DConfig = None,
                  use_augmentation: bool = True, save_results: bool = True):
    """Train CNN model"""
    try:
        logger.info("Starting CNN model training")
        
        # Set random seeds
        set_random_seeds()
        
        # Configuration
        if model_config is None:
            model_config = CNN2DConfig()
        
        # Load dataset
        logger.info("Loading dataset...")
        audio_config = AudioConfig()
        dataset = AudioDataset(data_dir, audio_config)
        
        # Load training and validation data
        X_train, y_train = dataset.load_dataset('train', augment=use_augmentation)
        X_val, y_val = dataset.load_dataset('val', augment=False)
        
        logger.info(f"Training data: X_train.shape={X_train.shape}, y_train.shape={y_train.shape}")
        logger.info(f"Validation data: X_val.shape={X_val.shape}, y_val.shape={y_val.shape}")
        
        # Get class names
        class_names = dataset.get_pattern_names('train')
        logger.info(f"Classes: {class_names}")
        
        # Update model config
        model_config.num_classes = len(class_names)
        
        # Build model
        logger.info("Building model...")
        model = PhinCNN2D(model_config)
        model.build_model()
        
        # Print model summary
        logger.info("Model architecture:")
        logger.info(model.get_model_summary())
        
        # Train model
        logger.info("Training model...")
        history = model.train(X_train, y_train, X_val, y_val)
        
        # Save model
        if save_results:
            model.save_model()
            
            # Save training config
            config_path = os.path.join(os.path.dirname(model_config.model_path), 'training_config.json')
            save_training_config(model_config, config_path)
            
            # Plot training history
            history_path = os.path.join(os.path.dirname(model_config.model_path), 'training_history.png')
            plot_training_history(history, history_path)
            
            # Evaluate on validation set
            logger.info("Evaluating on validation set...")
            y_pred = model.predict_class(X_val)
            
            # Classification report
            report = classification_report(y_val, y_pred, target_names=class_names)
            logger.info("Validation Classification Report:")
            logger.info(report)
            
            # Save classification report
            report_path = os.path.join(os.path.dirname(model_config.model_path), 'classification_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report)
            
            # Confusion matrix
            cm_path = os.path.join(os.path.dirname(model_config.model_path), 'confusion_matrix.png')
            plot_confusion_matrix(y_val, y_pred, class_names, cm_path)
            
            logger.info("Training completed successfully!")
            
            return {
                'model': model,
                'history': history,
                'class_names': class_names,
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val,
                'y_val': y_val
            }
        
    except Exception as e:
        logger.error(f"Error training CNN model: {e}")
        raise

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train CNN 2D model for PhinIsan-Recognizer')
    parser.add_argument('--data-dir', type=str, default='dataset',
                       help='Dataset directory')
    parser.add_argument('--model-type', type=str, default='cnn2d',
                       choices=['cnn2d', 'transfer'],
                       help='Model type')
    parser.add_argument('--transfer-model', type=str, default='VGG16',
                       choices=['VGG16', 'VGG19', 'MobileNetV2'],
                       help='Transfer learning model')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--use-augmentation', action='store_true', default=True,
                       help='Use data augmentation')
    parser.add_argument('--use-transfer-learning', action='store_true', default=True,
                       help='Use transfer learning')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    set_random_seeds(args.seed)
    
    # Create model config
    config = CNN2DConfig()
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.dropout_rate = args.dropout
    config.use_transfer_learning = args.use_transfer_learning
    config.transfer_model = args.transfer_model
    
    # Train model
    try:
        results = train_cnn_model(
            data_dir=args.data_dir,
            model_config=config,
            use_augmentation=args.use_augmentation
        )
        
        logger.info("CNN training script completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()