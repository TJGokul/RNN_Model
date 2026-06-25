"""
Evaluation script for crop insurance claim prediction model.
Generates metrics, confusion matrix, and classification report.
"""

import logging
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve  # Added for threshold analysis
)

import tensorflow as tf
from tensorflow import keras

# Import configuration
from config import (
    MODEL_PATH, X_TEST_PATH, Y_TEST_PATH,
    CONFUSION_MATRIX_PATH, CLASSIFICATION_REPORT_PATH,
    RANDOM_SEED
)

# Set random seeds
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Handle model evaluation and metrics generation."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.model = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.y_pred_proba = None
        self.metrics: Dict[str, float] = {}
        self.best_threshold = 0.5  # Default threshold
    
    def load_model_and_data(self) -> Tuple[keras.Model, np.ndarray, np.ndarray]:
        """Load trained model and test data."""
        try:
            logger.info(f"Loading model from {MODEL_PATH}")
            model = keras.models.load_model(MODEL_PATH)
            
            logger.info("Loading test data...")
            X_test = np.load(X_TEST_PATH)
            y_test = np.load(Y_TEST_PATH)
            
            logger.info(f"Test data shape: {X_test.shape}")
            logger.info(f"Test labels shape: {y_test.shape}")
            
            return model, X_test, y_test
            
        except FileNotFoundError as e:
            logger.error(f"Model or data not found. Run train.py first. Error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading model or data: {e}")
            raise
    
    def find_optimal_threshold(self) -> float:
        """
        Find the optimal threshold using Youden's J statistic.
        """
        logger.info("Finding optimal threshold...")
        
        # Get false positive rate, true positive rate, and thresholds
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)
        
        # Calculate Youden's J statistic
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        logger.info(f"Optimal threshold: {optimal_threshold:.4f}")
        logger.info(f"Best J score: {j_scores[optimal_idx]:.4f}")
        
        self.best_threshold = optimal_threshold
        return optimal_threshold
    
    def make_predictions(self, threshold: float = None):
        """
        Make predictions on test data with adjustable threshold.
        
        Args:
            threshold: Classification threshold (default: 0.5)
        """
        if threshold is None:
            threshold = self.best_threshold
        
        logger.info(f"Making predictions with threshold: {threshold:.4f}")
        
        # Get probabilities
        self.y_pred_proba = self.model.predict(self.X_test)
        
        # Convert to binary predictions using custom threshold
        self.y_pred = (self.y_pred_proba > threshold).astype(int).flatten()
        
        logger.info(f"Predictions shape: {self.y_pred.shape}")
        logger.info(f"Prediction distribution: {np.bincount(self.y_pred)}")
    
    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate all evaluation metrics."""
        logger.info("Calculating metrics...")
        
        self.metrics = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision': precision_score(self.y_test, self.y_pred, zero_division=0),
            'recall': recall_score(self.y_test, self.y_pred, zero_division=0),
            'f1_score': f1_score(self.y_test, self.y_pred, zero_division=0),
            'roc_auc': roc_auc_score(self.y_test, self.y_pred_proba)
        }
        
        logger.info("Metrics calculated successfully:")
        for metric_name, value in self.metrics.items():
            logger.info(f"{metric_name}: {value:.4f}")
        
        return self.metrics
    
    def generate_classification_report(self):
        """Generate and save classification report."""
        logger.info("Generating classification report...")
        
        report = classification_report(
            self.y_test,
            self.y_pred,
            target_names=['No Claim (0)', 'Claim (1)'],
            digits=4,
            zero_division=0
        )
        
        # Add metrics to report
        report_text = "=== Classification Report ===\n\n"
        report_text += report
        report_text += "\n\n=== Additional Metrics ===\n"
        for metric_name, value in self.metrics.items():
            report_text += f"{metric_name}: {value:.4f}\n"
        report_text += f"\n=== Optimal Threshold ===\n"
        report_text += f"Threshold used: {self.best_threshold:.4f}\n"
        
        # Save report
        with open(CLASSIFICATION_REPORT_PATH, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Classification report saved to {CLASSIFICATION_REPORT_PATH}")
        print("\n" + report_text)
    
    def plot_confusion_matrix(self):
        """Generate and save confusion matrix plot."""
        logger.info("Generating confusion matrix...")
        
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['No Claim (0)', 'Claim (1)'],
            yticklabels=['No Claim (0)', 'Claim (1)'],
            ax=ax
        )
        
        ax.set_title(f'Confusion Matrix (Threshold: {self.best_threshold:.3f})', fontsize=16)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")
        
        plt.show()
    
    def compare_thresholds(self):
        """
        Compare model performance across different thresholds.
        """
        logger.info("Comparing different thresholds...")
        
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        results = []
        
        for thresh in thresholds:
            y_pred_temp = (self.y_pred_proba > thresh).astype(int).flatten()
            
            # Calculate metrics
            acc = accuracy_score(self.y_test, y_pred_temp)
            prec = precision_score(self.y_test, y_pred_temp, zero_division=0)
            rec = recall_score(self.y_test, y_pred_temp, zero_division=0)
            f1 = f1_score(self.y_test, y_pred_temp, zero_division=0)
            
            results.append({
                'threshold': thresh,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1
            })
        
        # Print comparison table
        print("\n" + "="*80)
        print("THRESHOLD COMPARISON")
        print("="*80)
        print(f"{'Threshold':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-"*80)
        for r in results:
            print(f"{r['threshold']:<10.1f} {r['accuracy']:<10.4f} {r['precision']:<10.4f} {r['recall']:<10.4f} {r['f1']:<10.4f}")
        print("="*80)
        
        return results
    
        def print_summary(self):
         """Print evaluation summary in structured table format."""
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        
        # Create metrics table
        print("\n┌─────────────┬──────────┬────────────┐")
        print("│    Metric   │  Value   │   Status   │")
        print("├─────────────┼──────────┼────────────┤")
        
        for name, value in self.metrics.items():
            if value >= 0.8:
                status = "✅ GOOD"
            elif value >= 0.6:
                status = "⚠️ MEDIUM"
            else:
                status = "❌ LOW"
            print(f"│ {name:11} │ {value:8.4f} │ {status:10} │")
        
        print("└─────────────┴──────────┴────────────┘")
        
        # Additional info
        print(f"\n📊 Test Set Size: {len(self.X_test)}")
        print(f"🎯 Optimal Threshold: {self.best_threshold:.4f}")
        
        # Confusion matrix summary
        cm = confusion_matrix(self.y_test, self.y_pred)
        print(f"\n📋 Confusion Matrix:")
        print(f"   True Negatives:  {cm[0,0]:4d}  |  False Positives: {cm[0,1]:4d}")
        print(f"   False Negatives: {cm[1,0]:4d}  |  True Positives:  {cm[1,1]:4d}")
        
        print("\n" + "="*60)
    
        def run_pipeline(self):
            """Execute the complete evaluation pipeline."""
        try:
            # Load model and data
            self.model, self.X_test, self.y_test = self.load_model_and_data()
            
            # Get predictions
            self.y_pred_proba = self.model.predict(self.X_test)
            
            # Find optimal threshold
            self.find_optimal_threshold()
            
            # Compare different thresholds
            self.compare_thresholds()
            
            # Make predictions with optimal threshold
            self.make_predictions(threshold=self.best_threshold)
            
            # Calculate metrics
            self.calculate_metrics()
            
            # Generate visualizations and reports
            self.generate_classification_report()
            self.plot_confusion_matrix()
            
            # Print summary (using the updated method)
            self.print_summary()
            
            logger.info("Evaluation pipeline completed successfully!")
            
            return {
                'metrics': self.metrics,
                'y_pred': self.y_pred,
                'y_pred_proba': self.y_pred_proba,
                'best_threshold': self.best_threshold
            }
            
        except Exception as e:
            logger.error(f"Evaluation pipeline failed: {e}")
            raise

def main():
    """Main function to run evaluation."""
    evaluator = ModelEvaluator()
    evaluator.run_pipeline()


if __name__ == "__main__":
    main()