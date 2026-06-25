"""
Configuration file for Crop Insurance Claim Prediction project.
Contains all paths, model parameters, and constants.
"""

import os
from pathlib import Path
from typing import List

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATASET_PATH = PROJECT_ROOT / "dataset" / "crop_insurance_sequential_dataset.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DATA_DIR = PROJECT_ROOT / "processed_data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ensure directories exist
for dir_path in [ARTIFACTS_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Artifact files
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
ENCODERS_PATH = ARTIFACTS_DIR / "encoders.pkl"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.pkl"

# Processed data files
X_TRAIN_PATH = PROCESSED_DATA_DIR / "X_train.npy"
X_VAL_PATH = PROCESSED_DATA_DIR / "X_val.npy"
X_TEST_PATH = PROCESSED_DATA_DIR / "X_test.npy"
Y_TRAIN_PATH = PROCESSED_DATA_DIR / "y_train.npy"
Y_VAL_PATH = PROCESSED_DATA_DIR / "y_val.npy"
Y_TEST_PATH = PROCESSED_DATA_DIR / "y_test.npy"

# Model files
MODEL_PATH = MODELS_DIR / "best_rnn_model.keras"
HISTORY_PATH = MODELS_DIR / "training_history.pkl"

# Report files
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
LOSS_CURVE_PATH = REPORTS_DIR / "loss_curve.png"
ACCURACY_CURVE_PATH = REPORTS_DIR / "accuracy_curve.png"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"

# Model hyperparameters
SEQUENCE_LENGTH = 30
RNN_UNITS_1 = 64
RNN_UNITS_2 = 32
DENSE_UNITS = 16
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 5

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Columns to exclude from model inputs
EXCLUDED_COLUMNS: List[str] = [
    "Farmer_ID",
    "Date",
    "Claim_Amount",
    "Claim_Status",
    "Target_Label"
]

# Categorical columns
CATEGORICAL_COLUMNS: List[str] = [
    "State",
    "District",
    "Crop_Type"
]

# Numerical columns (all other columns except excluded and categorical)
def get_numerical_columns(df_columns: List[str]) -> List[str]:
    """Get numerical columns dynamically from dataframe columns."""
    categorical_set = set(CATEGORICAL_COLUMNS)
    excluded_set = set(EXCLUDED_COLUMNS)
    
    numerical_cols = []
    for col in df_columns:
        if col not in categorical_set and col not in excluded_set:
            numerical_cols.append(col)
    
    return numerical_cols

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================
# DISPLAY AND OUTPUT FORMATTING OPTIONS
# ============================================

# Training display options
SHOW_EPOCH_TABLE = True          # Show structured epoch table
SHOW_PROGRESS_BAR = True          # Show progress bar per epoch
SAVE_TRAINING_LOG = True          # Save training log to CSV
TRAINING_LOG_PATH = REPORTS_DIR / "training_log.csv"

# Evaluation display options
SHOW_METRICS_TABLE = True         # Show metrics in table format
SHOW_CLASSIFICATION_REPORT = True # Show classification report
SHOW_CONFUSION_MATRIX = True      # Show confusion matrix

# Color coding for metrics
COLOR_GOOD = "\033[92m"    # Green
COLOR_WARNING = "\033[93m" # Yellow
COLOR_BAD = "\033[91m"     # Red
COLOR_RESET = "\033[0m"    # Reset

# Reinforcement learning decision agent config
RL_POLICY_PATH = ARTIFACTS_DIR / "rl_policy.pkl"
RL_NUM_BINS = 20
RL_MAX_RECURSIVE_CHECKS = 3
RL_PENALTY_FACTOR = 0.5
RL_EXPLORATION_RATE = 0.05