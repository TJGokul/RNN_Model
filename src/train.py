"""
Training script for RNN model on crop insurance claim prediction.
FIXED VERSION: Properly handles NaN values and class imbalance.
"""

import logging
import pickle
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight
from sklearn.impute import SimpleImputer

# Import configuration
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    X_TRAIN_PATH, X_VAL_PATH, X_TEST_PATH,
    Y_TRAIN_PATH, Y_VAL_PATH, Y_TEST_PATH,
    MODEL_PATH, HISTORY_PATH, REPORTS_DIR,
    LOSS_CURVE_PATH, ACCURACY_CURVE_PATH,
    RNN_UNITS_1, RNN_UNITS_2, DENSE_UNITS,
    DROPOUT_RATE, LEARNING_RATE, BATCH_SIZE,
    EPOCHS, PATIENCE, RANDOM_SEED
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


# Add this new class BEFORE the RNNModelTrainer class
# (Add this after the imports and before class RNNModelTrainer)

class StructuredProgressCallback(callbacks.Callback):
    """Custom callback for structured epoch output with table format."""
    
    def __init__(self, total_epochs):
        super().__init__()
        self.total_epochs = total_epochs
        self.best_val_auc = 0
        self.best_epoch = 0
        self.start_time = None
        self.epoch_start = None
        self.logs = []
        
    def on_train_begin(self, logs=None):
        self.start_time = datetime.now()
        print("\n" + "="*80)
        print("🚀 STARTING RNN MODEL TRAINING")
        print("="*80)
        print(f"📋 Total Epochs: {self.total_epochs}")
        print(f"📋 Batch Size: {BATCH_SIZE}")
        print(f"📋 Learning Rate: {LEARNING_RATE}")
        print(f"📋 Training Samples: {len(self.model._train_data)}")
        print(f"📋 Validation Samples: {len(self.model._validation_data)}")
        print("="*80 + "\n")
        
        # Print table header
        print("┌──────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬────────────┐")
        print("│ Epoch│    Loss  │    Acc   │   Prec   │   Rec    │   AUC    │  ValLoss │  ValAcc  │  ValPrec │  ValRec  │  ValAUC  │    Time    │")
        print("├──────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼────────────┤")
    
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = datetime.now()
    
    def on_epoch_end(self, epoch, logs=None):
        # Calculate epoch time
        epoch_time = (datetime.now() - self.epoch_start).total_seconds()
        
        # Format metrics with proper alignment
        loss = logs.get('loss', 0)
        acc = logs.get('accuracy', 0)
        prec = logs.get('precision', 0)
        rec = logs.get('recall', 0)
        auc = logs.get('auc', 0)
        val_loss = logs.get('val_loss', 0)
        val_acc = logs.get('val_accuracy', 0)
        val_prec = logs.get('val_precision', 0)
        val_rec = logs.get('val_recall', 0)
        val_auc = logs.get('val_auc', 0)
        
        # Check for improvement
        improvement = "⭐" if val_auc > self.best_val_auc else " "
        if val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
            self.best_epoch = epoch + 1
        
        # Print table row
        print(f"│ {epoch+1:4d}  "
              f"│ {loss:8.4f} "
              f"│ {acc:8.4f} "
              f"│ {prec:8.4f} "
              f"│ {rec:8.4f} "
              f"│ {auc:8.4f} "
              f"│ {val_loss:8.4f} "
              f"│ {val_acc:8.4f} "
              f"│ {val_prec:8.4f} "
              f"│ {val_rec:8.4f} "
              f"│ {val_auc:8.4f} "
              f"│ {epoch_time:6.1f}s  {improvement}")
        
        # Show save message
        if improvement == "⭐":
            print(f"   ✅ val_auc improved to {val_auc:.5f} (Epoch {epoch+1}) - Model Saved")
        
        # Store logs for saving
        self.logs.append({
            'epoch': epoch + 1,
            'loss': loss, 'accuracy': acc, 'precision': prec, 'recall': rec, 'auc': auc,
            'val_loss': val_loss, 'val_accuracy': val_acc, 
            'val_precision': val_prec, 'val_recall': val_rec, 'val_auc': val_auc,
            'time': epoch_time
        })
    
    def on_train_end(self, logs=None):
        total_time = (datetime.now() - self.start_time).total_seconds()
        
        # Print table footer
        print("└──────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴────────────┘")
        
        print("\n" + "="*80)
        print("✅ TRAINING COMPLETE")
        print("="*80)
        print(f"🏆 Best Validation AUC: {self.best_val_auc:.4f} (Epoch {self.best_epoch})")
        print(f"⏱️  Total Training Time: {total_time/60:.2f} minutes")
        print("="*80 + "\n")
        
        # Save training log
        try:
            import pandas as pd
            df = pd.DataFrame(self.logs)
            df.to_csv(TRAINING_LOG_PATH, index=False)
            print(f"📄 Training log saved to: {TRAINING_LOG_PATH}")
        except:
            pass

class RNNModelTrainer:
    """Handle RNN model building, training, and saving."""
    
    def __init__(self):
        """Initialize trainer with model parameters."""
        self.model = None
        self.history = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.input_shape = None
        self.class_weights = None
        self.class_counts = None
        self.imputer = None
    
    def load_and_clean_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                            np.ndarray, np.ndarray, np.ndarray]:
        """
        Load processed data and clean NaN values.
        """
        try:
            logger.info("Loading processed data...")
            
            X_train = np.load(X_TRAIN_PATH)
            X_val = np.load(X_VAL_PATH)
            X_test = np.load(X_TEST_PATH)
            y_train = np.load(Y_TRAIN_PATH)
            y_val = np.load(Y_VAL_PATH)
            y_test = np.load(Y_TEST_PATH)
            
            # Check for NaN values in training data
            if np.isnan(X_train).any():
                logger.warning("NaN values found in training data. Imputing with mean...")
                
                # Reshape for imputation (flatten sequences)
                n_samples, seq_len, n_features = X_train.shape
                X_train_flat = X_train.reshape(n_samples, -1)
                X_val_flat = X_val.reshape(X_val.shape[0], -1)
                X_test_flat = X_test.reshape(X_test.shape[0], -1)
                
                # Impute NaN values
                self.imputer = SimpleImputer(strategy='mean')
                X_train_flat = self.imputer.fit_transform(X_train_flat)
                X_val_flat = self.imputer.transform(X_val_flat)
                X_test_flat = self.imputer.transform(X_test_flat)
                
                # Reshape back to 3D
                X_train = X_train_flat.reshape(n_samples, seq_len, n_features)
                X_val = X_val_flat.reshape(X_val.shape[0], seq_len, n_features)
                X_test = X_test_flat.reshape(X_test.shape[0], seq_len, n_features)
                
                logger.info("NaN values imputed successfully")
            
            logger.info(f"X_train shape: {X_train.shape}")
            logger.info(f"X_val shape: {X_val.shape}")
            logger.info(f"X_test shape: {X_test.shape}")
            
            # Log class distribution
            self.class_counts = {
                'train': np.bincount(y_train.astype(int)),
                'val': np.bincount(y_val.astype(int)),
                'test': np.bincount(y_test.astype(int))
            }
            logger.info(f"Train class distribution: {self.class_counts['train']}")
            logger.info(f"Val class distribution: {self.class_counts['val']}")
            logger.info(f"Test class distribution: {self.class_counts['test']}")
            
            self.X_train = X_train
            self.X_val = X_val
            self.X_test = X_test
            self.y_train = y_train
            self.y_val = y_val
            self.y_test = y_test
            
            return X_train, X_val, X_test, y_train, y_val, y_test
            
        except FileNotFoundError as e:
            logger.error(f"Processed data not found. Run preprocess.py first. Error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def compute_class_weights(self, y_train: np.ndarray) -> Dict[int, float]:
        """
        Compute class weights for imbalanced dataset.
        """
        logger.info("Computing class weights...")
        
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y_train
        )
        
        self.class_weights = dict(zip(classes, weights))
        logger.info(f"Class weights: {self.class_weights}")
        
        return self.class_weights
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Build improved RNN architecture with LSTM for better performance.
        """
        logger.info("Building LSTM RNN model...")
        
        model = models.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # First LSTM layer
            layers.LSTM(
                64,
                return_sequences=True,
                activation='tanh',
                kernel_regularizer=keras.regularizers.l2(0.001)
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Second LSTM layer
            layers.LSTM(
                32,
                activation='tanh',
                kernel_regularizer=keras.regularizers.l2(0.001)
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Dense layers
            layers.Dense(16, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile with lower learning rate for stability
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        model.summary()
        logger.info("Model built successfully")
        return model
    
        def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> keras.callbacks.History:
            """
            Train the RNN model with proper callbacks and structured output.
            """
        logger.info("Starting model training...")
        
        # Callbacks
        callbacks_list = [
            # Save best model based on AUC
            callbacks.ModelCheckpoint(
                filepath=MODEL_PATH,
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=0  # Disable verbose, our callback handles it
            ),
            
            # Early stopping with patience
            callbacks.EarlyStopping(
                monitor='val_auc',
                mode='max',
                patience=PATIENCE,
                restore_best_weights=True,
                verbose=0  # Disable verbose
            ),
            
            # Reduce learning rate on plateau
            callbacks.ReduceLROnPlateau(
                monitor='val_auc',
                mode='max',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=0  # Disable verbose
            ),
            
            # Custom structured progress callback
            StructuredProgressCallback(total_epochs=EPOCHS)
        ]
        
        # Train model with verbose=0 (our callback handles display)
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=self.class_weights,
            callbacks=callbacks_list,
            verbose=0  # Disable default output
        )
        
        logger.info("Model training completed!")
        
        # Save training history
        with open(HISTORY_PATH, 'wb') as f:
            pickle.dump(history.history, f)
        logger.info(f"Training history saved to {HISTORY_PATH}")
        
        return history
    
    def plot_training_history(self, history: keras.callbacks.History):
        """
        Plot and save training curves.
        """
        logger.info("Generating training curves...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Loss curves
        axes[0, 0].plot(history.history['loss'], label='Train Loss')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy curves
        axes[0, 1].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC curves
        if 'auc' in history.history:
            axes[1, 0].plot(history.history['auc'], label='Train AUC')
            axes[1, 0].plot(history.history['val_auc'], label='Validation AUC')
            axes[1, 0].set_title('Model AUC')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Precision-Recall curves
        if 'precision' in history.history:
            axes[1, 1].plot(history.history['precision'], label='Train Precision')
            axes[1, 1].plot(history.history['recall'], label='Train Recall')
            axes[1, 1].plot(history.history['val_precision'], label='Val Precision')
            axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
            axes[1, 1].set_title('Precision and Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save plots
        plt.savefig(LOSS_CURVE_PATH)
        plt.savefig(ACCURACY_CURVE_PATH)
        logger.info(f"Training curves saved to {REPORTS_DIR}")
        
        plt.show()
    
    def evaluate_model(self):
        """
        Evaluate the trained model on test set.
        """
        logger.info("Evaluating RNN model on test set...")
        
        # Load the best model
        best_model = keras.models.load_model(MODEL_PATH)
        
        # Evaluate
        test_loss, test_acc, test_prec, test_rec, test_auc = best_model.evaluate(
            self.X_test, self.y_test, verbose=0
        )
        
        # Also get predictions for confusion matrix
        y_pred_proba = best_model.predict(self.X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
        from sklearn.metrics import confusion_matrix, classification_report
        
        # Generate classification report
        print("\n" + "="*50)
        print("RNN CLASSIFICATION REPORT")
        print("="*50)
        print(classification_report(
            self.y_test,
            y_pred,
            target_names=['No Claim (0)', 'Claim (1)'],
            digits=4
        ))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        logger.info("="*50)
        logger.info("RNN TEST RESULTS:")
        logger.info(f"Test Accuracy:  {test_acc:.4f}")
        logger.info(f"Test Precision: {test_prec:.4f}")
        logger.info(f"Test Recall:    {test_rec:.4f}")
        logger.info(f"Test AUC:       {test_auc:.4f}")
        logger.info("="*50)
        
        # Compare with Random Forest
        self.compare_with_random_forest()
        
        return {
            'accuracy': test_acc,
            'precision': test_prec,
            'recall': test_rec,
            'auc': test_auc,
            'loss': test_loss
        }
    
    def compare_with_random_forest(self):
        """
        Compare RNN performance with Random Forest.
        """
        # Try to load Random Forest results
        try:
            rf_path = Path(MODEL_PATH.parent) / "random_forest_model.pkl"
            if rf_path.exists():
                import pickle
                with open(rf_path, 'rb') as f:
                    rf_model = pickle.load(f)
                
                # Get RF predictions
                X_test_flat = self.X_test.reshape(self.X_test.shape[0], -1)
                rf_pred = rf_model.predict(X_test_flat)
                rf_proba = rf_model.predict_proba(X_test_flat)[:, 1]
                
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                
                rf_metrics = {
                    'accuracy': accuracy_score(self.y_test, rf_pred),
                    'precision': precision_score(self.y_test, rf_pred, zero_division=0),
                    'recall': recall_score(self.y_test, rf_pred, zero_division=0),
                    'f1': f1_score(self.y_test, rf_pred, zero_division=0),
                    'auc': roc_auc_score(self.y_test, rf_proba)
                }
                
                print("\n" + "="*60)
                print("MODEL COMPARISON: RNN vs Random Forest")
                print("="*60)
                print(f"{'Metric':<15} {'RNN (This)':<15} {'Random Forest':<15}")
                print("-"*60)
                
                # Get RNN metrics
                rnn_metrics = {
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0,
                    'auc': 0.0
                }
                
                # Load best model and evaluate
                best_model = keras.models.load_model(MODEL_PATH)
                test_loss, test_acc, test_prec, test_rec, test_auc = best_model.evaluate(
                    self.X_test, self.y_test, verbose=0
                )
                
                rnn_metrics['accuracy'] = test_acc
                rnn_metrics['precision'] = test_prec
                rnn_metrics['recall'] = test_rec
                rnn_metrics['auc'] = test_auc
                rnn_metrics['f1'] = 2 * (test_prec * test_rec) / (test_prec + test_rec + 1e-10)
                
                for metric in rnn_metrics.keys():
                    print(f"{metric:<15} {rnn_metrics[metric]:<15.4f} {rf_metrics[metric]:<15.4f}")
                
                print("="*60)
                
        except Exception as e:
            logger.warning(f"Could not compare with Random Forest: {e}")
    
    def run_pipeline(self):
        """Execute the complete training pipeline."""
        try:
            # Load and clean data
            self.load_and_clean_data()
            
            # Compute class weights
            self.compute_class_weights(self.y_train)
            
            # Set input shape
            self.input_shape = (self.X_train.shape[1], self.X_train.shape[2])
            logger.info(f"Input shape: {self.input_shape}")
            
            # Build model
            self.model = self.build_model(self.input_shape)
            
            # Train model
            self.history = self.train_model(
                self.X_train, self.y_train,
                self.X_val, self.y_val
            )
            
            # Plot training history
            self.plot_training_history(self.history)
            
            # Evaluate on test set
            test_results = self.evaluate_model()
            
            logger.info("Training pipeline completed successfully!")
            
            return {
                'model': self.model,
                'history': self.history,
                'test_results': test_results,
                'X_test': self.X_test,
                'y_test': self.y_test
            }
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            raise


def main():
    """Main function to run training."""
    trainer = RNNModelTrainer()
    trainer.run_pipeline()


if __name__ == "__main__":
    main()