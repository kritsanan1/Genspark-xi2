#!/usr/bin/env python3
"""
Evaluation script for PhinIsan-Recognizer
Comprehensive evaluation with confusion matrix, classification report, and error analysis

Features:
- Model evaluation on test set
- Confusion matrix and classification report
- Error analysis with audio examples
- Model comparison
- Performance metrics visualization
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_recall_fscore_support)
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

# Add src to path
sys.path.append('src')

from audio_processing import AudioDataset, AudioConfig, AudioPreprocessor
from cnn2d_model import PhinCNN2D
from cnn_lstm_model import PhinCNNLSTM

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/evaluation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluator for PhinIsan-Recognizer"""
    
    def __init__(self, output_dir: str = "evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "confusion_matrices").mkdir(exist_ok=True)
        (self.output_dir / "classification_reports").mkdir(exist_ok=True)
        (self.output_dir / "error_analysis").mkdir(exist_ok=True)
        (self.output_dir / "performance_plots").mkdir(exist_ok=True)
        (self.output_dir / "audio_examples").mkdir(exist_ok=True)
        
        self.results = {}
    
    def load_model(self, model_path: str, model_type: str = 'cnn2d'):
        """Load a trained model"""
        try:
            if model_type.lower() == 'cnn2d':
                from cnn2d_model import PhinCNN2D
                model = PhinCNN2D()
                model.load_model(model_path)
            elif model_type.lower() == 'cnn_lstm':
                from cnn_lstm_model import PhinCNNLSTM
                model = PhinCNNLSTM()
                model.load_model(model_path)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            logger.info(f"Loaded {model_type} model from {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model {model_path}: {e}")
            raise
    
    def evaluate_model(self, model, X_test: np.ndarray, y_test: np.ndarray,
                      class_names: List[str], model_name: str = "model") -> Dict:
        """Evaluate a single model"""
        try:
            logger.info(f"Evaluating {model_name} on test set...")
            
            # Make predictions
            y_pred = model.predict_class(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_test, y_pred, average='weighted'
            )
            
            # Per-class metrics
            class_precision, class_recall, class_f1, class_support = \
                precision_recall_fscore_support(y_test, y_pred, average=None)
            
            # Classification report
            class_report = classification_report(
                y_test, y_pred, target_names=class_names, output_dict=True
            )
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Top-k accuracy
            top_k_acc = self._calculate_top_k_accuracy(y_test, y_pred_proba, k=3)
            
            results = {
                'model_name': model_name,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'top_k_accuracy': top_k_acc,
                'classification_report': class_report,
                'confusion_matrix': cm,
                'y_true': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'class_names': class_names,
                'per_class_metrics': {
                    'precision': class_precision,
                    'recall': class_recall,
                    'f1_score': class_f1,
                    'support': class_support
                }
            }
            
            logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, Top-3 Acc: {top_k_acc:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            raise
    
    def _calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred_proba: np.ndarray, k: int = 3) -> float:
        """Calculate top-k accuracy"""
        try:
            # Get top-k predictions
            top_k_pred = np.argsort(y_pred_proba, axis=1)[:, -k:]
            
            # Check if true label is in top-k
            correct = 0
            for i, true_label in enumerate(y_true):
                if true_label in top_k_pred[i]:
                    correct += 1
            
            return correct / len(y_true)
            
        except Exception as e:
            logger.error(f"Error calculating top-k accuracy: {e}")
            return 0.0
    
    def plot_confusion_matrix(self, results: Dict, save_path: str = None):
        """Plot confusion matrix"""
        try:
            cm = results['confusion_matrix']
            class_names = results['class_names']
            model_name = results['model_name']
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names)
            plt.title(f'Confusion Matrix - {model_name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Confusion matrix saved to {save_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error plotting confusion matrix: {e}")
    
    def plot_classification_report(self, results: Dict, save_path: str = None):
        """Plot classification report as heatmap"""
        try:
            class_report = results['classification_report']
            class_names = results['class_names'] + ['accuracy', 'macro avg', 'weighted avg']
            
            # Extract metrics for each class
            metrics = ['precision', 'recall', 'f1-score']
            data = []
            
            for class_name in class_names[:-3]:  # Exclude summary rows
                if class_name in class_report:
                    row = []
                    for metric in metrics:
                        row.append(class_report[class_name][metric])
                    data.append(row)
            
            # Create DataFrame
            df = pd.DataFrame(data, index=class_names[:-3], columns=metrics)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(df, annot=True, fmt='.3f', cmap='YlOrRd', 
                       cbar_kws={'label': 'Score'})
            plt.title(f'Classification Report - {results["model_name"]}')
            plt.xlabel('Metrics')
            plt.ylabel('Classes')
            plt.xticks(rotation=0)
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Classification report saved to {save_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error plotting classification report: {e}")
    
    def analyze_errors(self, results: Dict, X_test: np.ndarray,
                      audio_preprocessor: AudioPreprocessor, save_dir: str):
        """Analyze prediction errors and save examples"""
        try:
            y_true = results['y_true']
            y_pred = results['y_pred']
            class_names = results['class_names']
            
            # Find misclassified samples
            misclassified_indices = np.where(y_true != y_pred)[0]
            
            logger.info(f"Found {len(misclassified_indices)} misclassified samples out of {len(y_true)}")
            
            # Analyze by class
            error_analysis = {}
            
            for class_idx, class_name in enumerate(class_names):
                # Find samples of this class that were misclassified
                class_indices = np.where(y_true == class_idx)[0]
                misclassified_in_class = [idx for idx in misclassified_indices if y_true[idx] == class_idx]
                
                if misclassified_in_class:
                    # Get predictions for misclassified samples
                    misclassified_predictions = [class_names[y_pred[idx]] for idx in misclassified_in_class]
                    prediction_counts = pd.Series(misclassified_predictions).value_counts()
                    
                    error_analysis[class_name] = {
                        'total_samples': len(class_indices),
                        'misclassified': len(misclassified_in_class),
                        'error_rate': len(misclassified_in_class) / len(class_indices) if class_indices else 0,
                        'most_common_mispredictions': prediction_counts.head(3).to_dict()
                    }
                    
                    # Save some error examples
                    self._save_error_examples(
                        misclassified_in_class[:5], X_test, y_true, y_pred,
                        class_names, save_dir, class_name
                    )
            
            # Save error analysis
            error_file = Path(save_dir) / "error_analysis.json"
            with open(error_file, 'w', encoding='utf-8') as f:
                json.dump(error_analysis, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Error analysis saved to {error_file}")
            
            return error_analysis
            
        except Exception as e:
            logger.error(f"Error analyzing errors: {e}")
            return {}
    
    def _save_error_examples(self, indices: List[int], X_test: np.ndarray,
                             y_true: np.ndarray, y_pred: np.ndarray,
                             class_names: List[str], save_dir: str, true_class: str):
        """Save examples of misclassified samples"""
        try:
            class_save_dir = Path(save_dir) / "error_examples" / true_class
            class_save_dir.mkdir(parents=True, exist_ok=True)
            
            for i, idx in enumerate(indices):
                true_label = class_names[y_true[idx]]
                pred_label = class_names[y_pred[idx]]
                confidence = np.max(y_pred[idx]) if hasattr(y_pred[idx], '__iter__') else 1.0
                
                # Get the mel-spectrogram
                mel_spec = X_test[idx]
                if len(mel_spec.shape) == 3 and mel_spec.shape[-1] == 1:
                    mel_spec = mel_spec.squeeze(-1)
                
                # Save mel-spectrogram plot
                plt.figure(figsize=(10, 6))
                plt.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
                plt.colorbar(label='Magnitude')
                plt.title(f'True: {true_label} | Pred: {pred_label} | Confidence: {confidence:.3f}')
                plt.xlabel('Time')
                plt.ylabel('Frequency Bin')
                
                save_path = class_save_dir / f"error_{i}_{true_label}_as_{pred_label}.png"
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                logger.info(f"Saved error example: {save_path}")
                
        except Exception as e:
            logger.error(f"Error saving error examples: {e}")
    
    def plot_performance_comparison(self, results_list: List[Dict], save_path: str):
        """Plot performance comparison between models"""
        try:
            model_names = [results['model_name'] for results in results_list]
            accuracies = [results['accuracy'] for results in results_list]
            f1_scores = [results['f1_score'] for results in results_list]
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Accuracy comparison
            axes[0].bar(model_names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[0].set_title('Model Accuracy Comparison')
            axes[0].set_ylabel('Accuracy')
            axes[0].set_ylim(0, 1)
            for i, acc in enumerate(accuracies):
                axes[0].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
            
            # F1-score comparison
            axes[1].bar(model_names, f1_scores, color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[1].set_title('Model F1-Score Comparison')
            axes[1].set_ylabel('F1-Score')
            axes[1].set_ylim(0, 1)
            for i, f1 in enumerate(f1_scores):
                axes[1].text(i, f1 + 0.01, f'{f1:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Performance comparison saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error plotting performance comparison: {e}")
    
    def save_evaluation_report(self, results_list: List[Dict]):
        """Save comprehensive evaluation report"""
        try:
            report_file = self.output_dir / "evaluation_report.txt"
            
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("PHINISAN-RECOGNIZER EVALUATION REPORT\n")
                f.write("=" * 80 + "\n\n")
                
                for results in results_list:
                    model_name = results['model_name']
                    f.write(f"Model: {model_name}\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Overall Accuracy: {results['accuracy']:.4f}\n")
                    f.write(f"Precision: {results['precision']:.4f}\n")
                    f.write(f"Recall: {results['recall']:.4f}\n")
                    f.write(f"F1-Score: {results['f1_score']:.4f}\n")
                    f.write(f"Top-3 Accuracy: {results.get('top_k_accuracy', 0):.4f}\n\n")
                    
                    # Per-class metrics
                    f.write("Per-Class Metrics:\n")
                    per_class = results['per_class_metrics']
                    for i, class_name in enumerate(results['class_names']):
                        f.write(f"  {class_name}:\n")
                        f.write(f"    Precision: {per_class['precision'][i]:.4f}\n")
                        f.write(f"    Recall: {per_class['recall'][i]:.4f}\n")
                        f.write(f"    F1-Score: {per_class['f1_score'][i]:.4f}\n")
                        f.write(f"    Support: {per_class['support'][i]}\n")
                    f.write("\n")
                
                # Summary
                f.write("SUMMARY\n")
                f.write("=" * 40 + "\n")
                best_model = max(results_list, key=lambda x: x['accuracy'])
                f.write(f"Best Model: {best_model['model_name']} (Accuracy: {best_model['accuracy']:.4f})\n")
                
                # Class-wise performance
                f.write("\nClass-wise Performance Analysis:\n")
                for class_name in results_list[0]['class_names']:
                    f.write(f"\n{class_name}:\n")
                    for results in results_list:
                        class_idx = results['class_names'].index(class_name)
                        precision = results['per_class_metrics']['precision'][class_idx]
                        f.write(f"  {results['model_name']}: Precision={precision:.4f}\n")
            
            logger.info(f"Evaluation report saved to {report_file}")
            
        except Exception as e:
            logger.error(f"Error saving evaluation report: {e}")
    
    def run_evaluation(self, model_configs: List[Dict], data_dir: str,
                      output_dir: str = None) -> List[Dict]:
        """Run complete evaluation pipeline"""
        try:
            if output_dir:
                self.output_dir = Path(output_dir)
                self.output_dir.mkdir(parents=True, exist_ok=True)
            
            # Load dataset
            logger.info("Loading test dataset...")
            audio_config = AudioConfig()
            dataset = AudioDataset(data_dir, audio_config)
            
            X_test, y_test = dataset.load_dataset('test', augment=False)
            class_names = dataset.get_pattern_names('test')
            
            logger.info(f"Test data: X_test.shape={X_test.shape}, y_test.shape={y_test.shape}")
            logger.info(f"Classes: {class_names}")
            
            # Create audio preprocessor for error analysis
            audio_preprocessor = AudioPreprocessor(audio_config)
            
            results_list = []
            
            # Evaluate each model
            for model_config in model_configs:
                model_path = model_config['path']
                model_type = model_config['type']
                model_name = model_config['name']
                
                logger.info(f"Evaluating {model_name}...")
                
                # Load model
                model = self.load_model(model_path, model_type)
                
                # Evaluate
                results = self.evaluate_model(model, X_test, y_test, class_names, model_name)
                results_list.append(results)
                
                # Save confusion matrix
                cm_path = self.output_dir / "confusion_matrices" / f"cm_{model_name}.png"
                self.plot_confusion_matrix(results, str(cm_path))
                
                # Save classification report
                cr_path = self.output_dir / "classification_reports" / f"cr_{model_name}.png"
                self.plot_classification_report(results, str(cr_path))
                
                # Error analysis
                error_dir = self.output_dir / "error_analysis" / model_name
                error_analysis = self.analyze_errors(results, X_test, audio_preprocessor, str(error_dir))
                
                logger.info(f"Completed evaluation for {model_name}")
            
            # Performance comparison
            if len(results_list) > 1:
                comparison_path = self.output_dir / "performance_comparison.png"
                self.plot_performance_comparison(results_list, str(comparison_path))
            
            # Save comprehensive report
            self.save_evaluation_report(results_list)
            
            logger.info("Evaluation completed successfully!")
            
            return results_list
            
        except Exception as e:
            logger.error(f"Error running evaluation: {e}")
            raise

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Evaluate PhinIsan-Recognizer models')
    parser.add_argument('--data-dir', type=str, default='dataset',
                       help='Dataset directory')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--cnn-model', type=str, default='models/cnn/phin_cnn2d_model.h5',
                       help='Path to CNN model')
    parser.add_argument('--cnn-lstm-model', type=str, default='models/cnn_lstm/phin_cnn_lstm_model.h5',
                       help='Path to CNN-LSTM model')
    parser.add_argument('--compare', action='store_true', default=True,
                       help='Compare multiple models')
    
    args = parser.parse_args()
    
    # Model configurations
    model_configs = [
        {
            'name': 'CNN_2D',
            'path': args.cnn_model,
            'type': 'cnn2d'
        }
    ]
    
    if args.compare and args.cnn_lstm_model:
        model_configs.append({
            'name': 'CNN_LSTM',
            'path': args.cnn_lstm_model,
            'type': 'cnn_lstm'
        })
    
    # Create evaluator and run evaluation
    try:
        evaluator = ModelEvaluator(args.output_dir)
        results = evaluator.run_evaluation(model_configs, args.data_dir)
        
        # Print summary
        print("\n" + "="*60)
        print("EVALUATION RESULTS SUMMARY")
        print("="*60)
        
        for result in results:
            print(f"\n{result['model_name']}:")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"  Precision: {result['precision']:.4f}")
            print(f"  Recall: {result['recall']:.4f}")
            print(f"  F1-Score: {result['f1_score']:.4f}")
            print(f"  Top-3 Accuracy: {result.get('top_k_accuracy', 0):.4f}")            print(f"  Precision: {result['precision']:.4f}")
            print(f"  Recall: {result['recall']:.4f}")
            print(f"  F1-Score: {result['f1_score']:.4f}")
            print(f"  Top-3 Accuracy: {result.get('top_k_accuracy', 0):.4f}")
        
        logger.info("Evaluation script completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()