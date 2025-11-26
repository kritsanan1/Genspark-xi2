#!/usr/bin/env python3
"""
Training script for CNN-LSTM model
PhinIsan-Recognizer CNN-LSTM training with TensorBoard and callbacks

Usage:
    python 03_train_cnn_lstm.py --lstm-units 128 64 --attention --bidirectional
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
from cnn_lstm_model import PhinCNNLSTM, CNNLSTMConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/train_cnn_lstm.log'),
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

def save_training_config(config: CNNLSTMConfig, save_path: str):
    """Save training configuration"""
    try:
        config_dict = {
            'input_shape': config.input_shape,
            'sequence_length': config.sequence_length,
            'feature_dim': config.feature_dim,
            'cnn_filters': config.cnn_filters,
            'cnn_kernel_sizes': config.cnn_kernel_sizes,
            'cnn_pool_sizes': config.cnn_pool_sizes,
            'cnn_dropout': config.cnn_dropout,
            'lstm_units': config.lstm_units,
            'lstm_dropout': config.lstm_dropout,
            'lstm_recurrent_dropout': config.lstm_recurrent_dropout,
            'use_bidirectional': config.use_bidirectional,
            'use_attention': config.use_attention,
            'attention_heads': config.attention_heads,
            'attention_dim': config.attention_dim,
            'num_classes': config.num_classes,
            'dense_units': config.dense_units,
            'dropout_rate': config.dropout_rate,
            'learning_rate': config.learning_rate,
            'batch_size': config.batch_size,
            'epochs': config.epochs,
            'patience': config.patience
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"Training configuration saved to {save_path}")
        
    except Exception as e:
        logger.error(f"Error saving training config: {e}")

def train_cnn_lstm_model(data_dir: str, model_config: CNNLSTMConfig = None,
                        use_augmentation: bool = True, save_results: bool = True):
    """Train CNN-LSTM model"""
    try:
        logger.info("Starting CNN-LSTM model training")
        
        # Set random seeds
        set_random_seeds()
        
        # Configuration
        if model_config is None:
            model_config = CNNLSTMConfig()
        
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
        model = PhinCNNLSTM(model_config)
        model.build_model()
        model.compile_model()
        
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
        logger.error(f"Error training CNN-LSTM model: {e}")
        raise

def compare_models(cnn_results: dict, cnn_lstm_results: dict, save_path: str):
    """Compare CNN and CNN-LSTM models"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training accuracy comparison
        axes[0, 0].plot(cnn_results['history']['accuracy'], label='CNN Training')
        axes[0, 0].plot(cnn_results['history']['val_accuracy'], label='CNN Validation')
        axes[0, 0].plot(cnn_lstm_results['history']['accuracy'], label='CNN-LSTM Training')
        axes[0, 0].plot(cnn_lstm_results['history']['val_accuracy'], label='CNN-LSTM Validation')
        axes[0, 0].set_title('Training Accuracy Comparison')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Training loss comparison
        axes[0, 1].plot(cnn_results['history']['loss'], label='CNN Training')
        axes[0, 1].plot(cnn_results['history']['val_loss'], label='CNN Validation')
        axes[0, 1].plot(cnn_lstm_results['history']['loss'], label='CNN-LSTM Training')
        axes[0, 1].plot(cnn_lstm_results['history']['val_loss'], label='CNN-LSTM Validation')
        axes[0, 1].set_title('Training Loss Comparison')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Model parameters comparison
        model_info = [
            ('CNN Model', 'CNN-LSTM Model'),
            ('', ''),
            ('Architecture:', ''),
            ('- CNN layers', '- CNN + LSTM layers'),
            ('- Max pooling', '- Bidirectional LSTM'),
            ('- Dense layers', '- Attention mechanism'),
            ('', ''),
            ('Parameters:', ''),
            ('- Input shape: (128, 94, 1)', '- Input shape: (128, 94, 1)'),
            ('- CNN filters: [32, 64, 128, 256]', '- CNN filters: same'),
            ('- Dense units: [512, 256]', '- LSTM units: [128, 64]'),
            ('', ''),
            ('Training:', ''),
            ('- Learning rate: 0.001', '- Learning rate: 0.001'),
            ('- Batch size: 32', '- Batch size: 32'),
            ('- Epochs: 100', '- Epochs: 100')
        ]
        
        axes[1, 0].axis('off')
        table_data = [[row[0], row[1]] for row in model_info]
        table = axes[1, 0].table(cellText=table_data, cellLoc='left', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        axes[1, 0].set_title('Model Architecture Comparison')
        
        # Performance metrics comparison
        # This would require actual evaluation metrics
        axes[1, 1].text(0.5, 0.5, 'Performance comparison\navailable after evaluation',
                       ha='center', va='center', transform=axes[1, 1].transAxes,
                       fontsize=12, style='italic')
        axes[1, 1].set_title('Performance Metrics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Model comparison plot saved to {save_path}")
        
    except Exception as e:
        logger.error(f"Error comparing models: {e}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train CNN-LSTM model for PhinIsan-Recognizer')
    parser.add_argument('--data-dir', type=str, default='dataset',
                       help='Dataset directory')
    parser.add_argument('--lstm-units', type=int, nargs='+', default=[128, 64],
                       help='LSTM units (list)')
    parser.add_argument('--attention', action='store_true', default=True,
                       help='Use attention mechanism')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                       help='Use bidirectional LSTM')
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
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    set_random_seeds(args.seed)
    
    # Create model config
    config = CNNLSTMConfig()
    config.lstm_units = args.lstm_units
    config.use_attention = args.attention
    config.use_bidirectional = args.bidirectional
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.dropout_rate = args.dropout
    
    # Train model
    try:
        results = train_cnn_lstm_model(
            data_dir=args.data_dir,
            model_config=config,
            use_augmentation=args.use_augmentation
        )
        
        logger.info("CNN-LSTM training script completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()