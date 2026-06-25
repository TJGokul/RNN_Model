"""
Preprocessing script for Crop Insurance Claim Prediction.
COMPLETELY FIXED: Properly handles NaN values, saves scaler, and saves data.
"""

import logging
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Any
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Import configuration
import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.config import (
    DATASET_PATH, ARTIFACTS_DIR, PROCESSED_DATA_DIR,
    X_TRAIN_PATH, X_VAL_PATH, X_TEST_PATH,
    Y_TRAIN_PATH, Y_VAL_PATH, Y_TEST_PATH,
    SCALER_PATH, ENCODERS_PATH, FEATURE_COLUMNS_PATH,
    EXCLUDED_COLUMNS, CATEGORICAL_COLUMNS,
    SEQUENCE_LENGTH, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    RANDOM_SEED
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handle all preprocessing steps for the crop insurance dataset."""
    
    def __init__(self, random_seed: int = RANDOM_SEED):
        """Initialize preprocessor with random seed for reproducibility."""
        self.random_seed = random_seed
        self.scaler = MinMaxScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_columns: List[str] = []
        self.numerical_columns: List[str] = []
        self.X_train: np.ndarray = None
        self.X_val: np.ndarray = None
        self.X_test: np.ndarray = None
        self.y_train: np.ndarray = None
        self.y_val: np.ndarray = None
        self.y_test: np.ndarray = None
    
    def load_data(self) -> pd.DataFrame:
        """Load dataset from CSV file."""
        try:
            logger.info(f"Loading dataset from {DATASET_PATH}")
            df = pd.read_csv(DATASET_PATH)
            logger.info(f"Dataset loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the dataframe."""
        logger.info("Starting dataframe preprocessing...")
        
        # Convert Date column
        if 'Date' in df.columns:
            try:
                df['Date'] = pd.to_datetime(df['Date'])
                logger.info("Date column converted to datetime")
            except Exception as e:
                logger.warning(f"Error converting Date column: {e}")
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found:\n{missing_values[missing_values > 0]}")
            for col in df.columns:
                if df[col].dtype in ['float64', 'int64']:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                else:
                    mode_val = df[col].mode()[0]
                    df[col] = df[col].fillna(mode_val)
            logger.info("✅ Missing values filled")
        
        # Verify no NaN values remain
        if df.isnull().values.any():
            logger.error("❌ NaN values still present after filling!")
            raise ValueError("Data still contains NaN values")
        else:
            logger.info("✅ No NaN values remain in data")
        
        # Sort by Farmer_ID and Date
        if 'Farmer_ID' in df.columns and 'Date' in df.columns:
            df = df.sort_values(['Farmer_ID', 'Date']).reset_index(drop=True)
            logger.info("Data sorted by Farmer_ID and Date")
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical columns using LabelEncoder."""
        logger.info("Encoding categorical columns...")
        
        df_encoded = df.copy()
        
        for col in CATEGORICAL_COLUMNS:
            if col in df_encoded.columns:
                encoder = LabelEncoder()
                df_encoded[col] = encoder.fit_transform(df_encoded[col].astype(str))
                self.encoders[col] = encoder
                logger.info(f"  Encoded column: {col} -> {len(encoder.classes_)} unique values")
        
        # Save encoders
        with open(ENCODERS_PATH, 'wb') as f:
            pickle.dump(self.encoders, f)
        logger.info(f"✅ Encoders saved to {ENCODERS_PATH}")
        
        return df_encoded
    
    def get_numerical_columns(self, df: pd.DataFrame) -> List[str]:
        """Get numerical columns dynamically from dataframe columns."""
        all_columns = df.columns.tolist()
        categorical_set = set(CATEGORICAL_COLUMNS)
        excluded_set = set(EXCLUDED_COLUMNS)
        
        self.numerical_columns = [
            col for col in all_columns 
            if col not in categorical_set and col not in excluded_set
        ]
        
        logger.info(f"Numerical columns: {self.numerical_columns}")
        return self.numerical_columns
    
    def normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize numerical features using MinMaxScaler.
        FIXED: Uses tolerance for floating-point precision.
        """
        logger.info("Normalizing numerical features...")
        
        # Get numerical columns
        self.get_numerical_columns(df)
        
        df_normalized = df.copy()
        
        # Extract numerical data
        numerical_data = df[self.numerical_columns].copy()
        
        # Check for NaN in numerical data
        if numerical_data.isnull().values.any():
            logger.warning("  NaN found in numerical data! Filling with column means...")
            for col in self.numerical_columns:
                numerical_data[col] = numerical_data[col].fillna(numerical_data[col].mean())
        
        # Fit scaler and transform
        scaled_data = self.scaler.fit_transform(numerical_data)
        df_normalized[self.numerical_columns] = scaled_data
        
        # SAVE SCALER - MUST HAPPEN AFTER FIT
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(self.scaler, f)
        logger.info(f"✅ Scaler saved to {SCALER_PATH}")
        
        # VERIFY scaling worked (with tolerance for floating-point errors)
        logger.info("✅ Verifying scaling...")
        scaled_min = df_normalized[self.numerical_columns].min().min()
        scaled_max = df_normalized[self.numerical_columns].max().max()
        logger.info(f"   Scaled range: [{scaled_min:.15f}, {scaled_max:.15f}]")
        
        # Allow small floating-point tolerance (1e-9)
        if scaled_min < -1e-6 or scaled_max > 1 + 1e-6:
            logger.error(f"❌ SCALING ERROR: Values outside [0,1] range!")
            logger.error(f"   Min: {scaled_min}, Max: {scaled_max}")
            raise ValueError("Scaling produced values outside [0,1] range")
        else:
            logger.info("   ✅ Scaling successful! Values in [0,1] range")
        
        return df_normalized
    
    def create_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Create 30-day sequences for each farmer."""
        logger.info("Creating 30-day sequences...")
        
        # Get feature columns
        feature_cols = [
            col for col in df.columns 
            if col not in EXCLUDED_COLUMNS
        ]
        self.feature_columns = feature_cols
        logger.info(f"Feature columns: {len(feature_cols)} features")
        
        # Save feature columns
        with open(FEATURE_COLUMNS_PATH, 'wb') as f:
            pickle.dump(self.feature_columns, f)
        logger.info(f"✅ Feature columns saved to {FEATURE_COLUMNS_PATH}")
        
        # Group by Farmer_ID
        X_sequences = []
        y_targets = []
        
        for farmer_id in df['Farmer_ID'].unique():
            farmer_data = df[df['Farmer_ID'] == farmer_id]
            
            if len(farmer_data) != SEQUENCE_LENGTH:
                logger.warning(
                    f"Farmer {farmer_id} has {len(farmer_data)} records, "
                    f"expected {SEQUENCE_LENGTH}. Skipping..."
                )
                continue
            
            features = farmer_data[feature_cols].values
            target = farmer_data['Target_Label'].values[-1]
            
            X_sequences.append(features)
            y_targets.append(target)
        
        X = np.array(X_sequences, dtype=np.float32)
        y = np.array(y_targets, dtype=np.float32)
        
        # VERIFY no NaN in sequences
        if np.isnan(X).any():
            logger.error("❌ NaN values found in sequences!")
            raise ValueError("Sequences contain NaN values")
        
        logger.info(f"✅ Created {len(X)} sequences with shape {X.shape}")
        logger.info(f"   Target distribution: {np.bincount(y.astype(int))}")
        logger.info(f"   X min/max: [{X.min():.6f}, {X.max():.6f}]")
        
        return X, y
    
    def split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        """Split data into train, validation, and test sets."""
        logger.info("Splitting data into train/val/test sets...")
        
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=TEST_RATIO,
            stratify=y,
            random_state=self.random_seed
        )
        
        val_ratio_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_ratio_adjusted,
            stratify=y_train_val,
            random_state=self.random_seed
        )
        
        # Verify no NaN in splits
        for name, data in [('Train', X_train), ('Val', X_val), ('Test', X_test)]:
            if np.isnan(data).any():
                logger.error(f"❌ NaN values found in {name} data!")
                raise ValueError(f"{name} data contains NaN values")
        
        logger.info(f"✅ Train set: {len(X_train)} samples")
        logger.info(f"✅ Validation set: {len(X_val)} samples")
        logger.info(f"✅ Test set: {len(X_test)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self):
        """Save processed data to .npy files."""
        logger.info("Saving processed data...")
        
        # Verify no NaN before saving
        for name, data in [
            ('X_train', self.X_train), ('X_val', self.X_val), ('X_test', self.X_test),
            ('y_train', self.y_train), ('y_val', self.y_val), ('y_test', self.y_test)
        ]:
            if np.isnan(data).any():
                logger.error(f"❌ NaN values found in {name} before saving!")
                raise ValueError(f"{name} contains NaN values")
        
        np.save(X_TRAIN_PATH, self.X_train)
        np.save(X_VAL_PATH, self.X_val)
        np.save(X_TEST_PATH, self.X_test)
        np.save(Y_TRAIN_PATH, self.y_train)
        np.save(Y_VAL_PATH, self.y_val)
        np.save(Y_TEST_PATH, self.y_test)
        
        logger.info(f"✅ Data saved to {PROCESSED_DATA_DIR}")
    
    def run_pipeline(self):
        """Execute the complete preprocessing pipeline."""
        try:
            logger.info("\n" + "="*60)
            logger.info("STARTING PREPROCESSING PIPELINE")
            logger.info("="*60 + "\n")
            
            # Load data
            df = self.load_data()
            
            # Preprocess dataframe
            df = self.preprocess_dataframe(df)
            
            # Encode categorical
            df = self.encode_categorical(df)
            
            # Normalize features (SAVES SCALER)
            df = self.normalize_features(df)
            
            # Create sequences
            X, y = self.create_sequences(df)
            
            # Split data
            self.X_train, self.X_val, self.X_test, \
                self.y_train, self.y_val, self.y_test = self.split_data(X, y)
            
            # Save processed data
            self.save_processed_data()
            
            logger.info("\n" + "="*60)
            logger.info("✅ PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("="*60)
            logger.info(f"\n📁 Artifacts saved:")
            logger.info(f"  - Scaler: {SCALER_PATH}")
            logger.info(f"  - Encoders: {ENCODERS_PATH}")
            logger.info(f"  - Features: {FEATURE_COLUMNS_PATH}")
            logger.info(f"\n📁 Processed data saved:")
            logger.info(f"  - X_train: {X_TRAIN_PATH}")
            logger.info(f"  - X_val: {X_VAL_PATH}")
            logger.info(f"  - X_test: {X_TEST_PATH}")
            logger.info("="*60)
            
            return {
                'X_train': self.X_train,
                'X_val': self.X_val,
                'X_test': self.X_test,
                'y_train': self.y_train,
                'y_val': self.y_val,
                'y_test': self.y_test
            }
            
        except Exception as e:
            logger.error(f"❌ Preprocessing pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main function to run preprocessing."""
    preprocessor = DataPreprocessor()
    preprocessor.run_pipeline()


if __name__ == "__main__":
    main()