"""
Step 1: Save Model Artifacts
Saves trained model, scaler, encoders, and feature columns for deployment.
"""

import os
import pickle
import joblib
import tensorflow as tf
from pathlib import Path
import numpy as np
import pandas as pd
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURE_COLUMNS_PATH,
    ARTIFACTS_DIR, X_TRAIN_PATH, X_VAL_PATH, X_TEST_PATH,
    Y_TRAIN_PATH, Y_VAL_PATH, Y_TEST_PATH
)


class ModelArtifactSaver:
    """Save all trained model artifacts for deployment."""
    
    def __init__(self):
        """Initialize the artifact saver."""
        self.model = None
        self.scaler = None
        self.encoders = None
        self.feature_columns = None
        self.artifacts_dir = ARTIFACTS_DIR
        
    def load_trained_model(self):
        """
        Load the trained RNN model from training.
        Since we trained with ModelCheckpoint, the best model is already saved.
        """
        print("📂 Loading trained model...")
        
        try:
            # Load the best model saved during training
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print(f"✅ Model loaded from: {MODEL_PATH}")
            print(f"   Model type: {type(self.model)}")
            print(f"   Model summary:")
            self.model.summary()
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("   Make sure you've trained the model first (run train.py)")
            raise
    
    def load_scaler(self):
        """
        Load the scaler used during preprocessing.
        The scaler was saved during preprocessing.
        """
        print("\n📂 Loading scaler...")
        
        try:
            with open(SCALER_PATH, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✅ Scaler loaded from: {SCALER_PATH}")
            print(f"   Features expected: {self.scaler.n_features_in_}")
            
        except Exception as e:
            print(f"❌ Error loading scaler: {e}")
            print("   Make sure you've run preprocess.py first")
            raise
    
    def load_encoders(self):
        """
        Load the label encoders used for categorical features.
        The encoders were saved during preprocessing.
        """
        print("\n📂 Loading encoders...")
        
        try:
            with open(ENCODERS_PATH, 'rb') as f:
                self.encoders = pickle.load(f)
            print(f"✅ Encoders loaded from: {ENCODERS_PATH}")
            print(f"   Encoded columns: {list(self.encoders.keys())}")
            
            # Show encoder details
            for col, encoder in self.encoders.items():
                print(f"   - {col}: {len(encoder.classes_)} unique classes")
                
        except Exception as e:
            print(f"❌ Error loading encoders: {e}")
            print("   Make sure you've run preprocess.py first")
            raise
    
    def load_feature_columns(self):
        """
        Load the feature columns list used during training.
        """
        print("\n📂 Loading feature columns...")
        
        try:
            with open(FEATURE_COLUMNS_PATH, 'rb') as f:
                self.feature_columns = pickle.load(f)
            print(f"✅ Feature columns loaded from: {FEATURE_COLUMNS_PATH}")
            print(f"   Total features: {len(self.feature_columns)}")
            print(f"   Features: {self.feature_columns}")
            
        except Exception as e:
            print(f"❌ Error loading feature columns: {e}")
            print("   Make sure you've run preprocess.py first")
            raise
    
    def verify_artifacts(self):
        """
        Verify all artifacts are properly loaded and compatible.
        """
        print("\n🔍 Verifying artifacts...")
        
        checks = []
        
        # Check model
        if self.model:
            checks.append("✅ Model loaded successfully")
        else:
            checks.append("❌ Model not loaded")
            
        # Check scaler
        if self.scaler:
            checks.append("✅ Scaler loaded successfully")
        else:
            checks.append("❌ Scaler not loaded")
            
        # Check encoders
        if self.encoders:
            checks.append("✅ Encoders loaded successfully")
        else:
            checks.append("❌ Encoders not loaded")
            
        # Check feature columns
        if self.feature_columns:
            checks.append("✅ Feature columns loaded successfully")
        else:
            checks.append("❌ Feature columns not loaded")
            
        # Print verification results
        for check in checks:
            print(f"   {check}")
    
    def save_artifacts(self):
        """
        Save all artifacts to the artifacts directory.
        Since they're already saved, this just verifies they exist.
        """
        print("\n💾 Verifying artifact files...")
        
        # Check if artifacts directory exists
        if not self.artifacts_dir.exists():
            print(f"   Creating artifacts directory: {self.artifacts_dir}")
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify each artifact file exists
        artifact_files = {
            'Model': MODEL_PATH,
            'Scaler': SCALER_PATH,
            'Encoders': ENCODERS_PATH,
            'Feature Columns': FEATURE_COLUMNS_PATH
        }
        
        all_exist = True
        for name, path in artifact_files.items():
            if path.exists():
                size = path.stat().st_size / 1024  # Size in KB
                print(f"   ✅ {name}: {path.name} ({size:.1f} KB)")
            else:
                print(f"   ❌ {name}: {path.name} NOT FOUND!")
                all_exist = False
        
        if all_exist:
            print("\n✅ All artifact files are present and ready for deployment!")
        else:
            print("\n⚠️ Some artifact files are missing. Please run preprocess.py and train.py first.")
            print("   Required files:")
            for name, path in artifact_files.items():
                print(f"   - {path}")
    
    def create_artifact_summary(self):
        """
        Create a summary of all artifacts for documentation.
        """
        summary = {
            'model_file': str(MODEL_PATH),
            'model_type': 'LSTM RNN',
            'scaler_file': str(SCALER_PATH),
            'scaler_features': self.scaler.n_features_in_ if self.scaler else None,
            'encoders_file': str(ENCODERS_PATH),
            'encoded_columns': list(self.encoders.keys()) if self.encoders else None,
            'feature_columns_file': str(FEATURE_COLUMNS_PATH),
            'total_features': len(self.feature_columns) if self.feature_columns else None,
            'feature_columns': self.feature_columns if self.feature_columns else None
        }
        
        # Save summary
        summary_path = self.artifacts_dir / 'artifact_summary.json'
        import json
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📄 Artifact summary saved to: {summary_path}")
        return summary
    
    def run_pipeline(self):
        """
        Execute the complete artifact saving pipeline.
        """
        print("\n" + "="*60)
        print("STEP 1: SAVING MODEL ARTIFACTS")
        print("="*60 + "\n")
        
        # Load all artifacts
        self.load_trained_model()
        self.load_scaler()
        self.load_encoders()
        self.load_feature_columns()
        
        # Verify everything is loaded
        self.verify_artifacts()
        
        # Save and verify files
        self.save_artifacts()
        
        # Create summary
        summary = self.create_artifact_summary()
        
        print("\n" + "="*60)
        print("✅ ARTIFACTS SAVING COMPLETE!")
        print("="*60)
        print("\nAll artifacts are ready for deployment:")
        print(f"   📁 Model: {MODEL_PATH}")
        print(f"   📁 Scaler: {SCALER_PATH}")
        print(f"   📁 Encoders: {ENCODERS_PATH}")
        print(f"   📁 Features: {FEATURE_COLUMNS_PATH}")
        print("\nYou can now proceed to Step 2: Create Prediction Module")
        print("="*60)
        
        return summary


def main():
    """Main function to run the artifact saver."""
    saver = ModelArtifactSaver()
    saver.run_pipeline()


if __name__ == "__main__":
    main()