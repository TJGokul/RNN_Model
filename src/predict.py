"""
Step 2: Prediction Module
Loads saved model and artifacts to make predictions on new farmer data.
FIXED: Properly handles all features including Insurance_Coverage.
"""

import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import (
    MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURE_COLUMNS_PATH,
    SEQUENCE_LENGTH, CATEGORICAL_COLUMNS, EXCLUDED_COLUMNS
)
from src.rl_agent import RLDecisionAgent


class CropInsurancePredictor:
    """
    RNN-based predictor for crop insurance claims.
    Loads trained model and artifacts to make predictions.
    """
    
    def __init__(self):
        """Initialize the predictor with all required artifacts."""
        self.model = None
        self.scaler = None
        self.encoders = None
        self.feature_columns = None
        self.numerical_features = None
        self.categorical_features = ['State', 'District', 'Crop_Type']
        self.is_loaded = False
        
    def load_artifacts(self) -> None:
        """Load all saved artifacts."""
        print("\n" + "="*60)
        print("LOADING PREDICTION ARTIFACTS")
        print("="*60)
        
        try:
            # Load model
            print(f"\n📂 Loading model from: {MODEL_PATH}")
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print(f"✅ Model loaded successfully")
            print(f"   Input shape: {self.model.input_shape}")
            print(f"   Output shape: {self.model.output_shape}")
            
            # Load scaler
            print(f"\n📂 Loading scaler from: {SCALER_PATH}")
            with open(SCALER_PATH, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✅ Scaler loaded successfully")
            print(f"   Features expected: {self.scaler.n_features_in_}")
            
            # Load encoders
            print(f"\n📂 Loading encoders from: {ENCODERS_PATH}")
            with open(ENCODERS_PATH, 'rb') as f:
                self.encoders = pickle.load(f)
            print(f"✅ Encoders loaded successfully")
            print(f"   Encoded columns: {list(self.encoders.keys())}")
            
            # Load feature columns
            print(f"\n📂 Loading feature columns from: {FEATURE_COLUMNS_PATH}")
            with open(FEATURE_COLUMNS_PATH, 'rb') as f:
                self.feature_columns = pickle.load(f)
            print(f"✅ Feature columns loaded successfully")
            print(f"   Total features: {len(self.feature_columns)}")
            
            # Identify numerical features
            self.numerical_features = [
                col for col in self.feature_columns 
                if col not in self.categorical_features
            ]
            
            print(f"\n📊 Feature breakdown:")
            print(f"   Categorical features ({len(self.categorical_features)}): {self.categorical_features}")
            print(f"   Numerical features ({len(self.numerical_features)}): {self.numerical_features}")
            
            self.is_loaded = True
            
            print("\n" + "="*60)
            print("✅ ALL ARTIFACTS LOADED SUCCESSFULLY!")
            print("="*60)
            
        except Exception as e:
            print(f"\n❌ Error loading artifacts: {e}")
            raise
    
    def preprocess_data(self, farmer_data: pd.DataFrame) -> np.ndarray:
        """Preprocess farmer data for prediction."""
        print("\n" + "="*60)
        print("PREPROCESSING DATA")
        print("="*60)
        
        # Validate data has 30 days
        if len(farmer_data) != SEQUENCE_LENGTH:
            raise ValueError(
                f"Expected {SEQUENCE_LENGTH} days of data, got {len(farmer_data)}"
            )
        print(f"✅ Validated: {len(farmer_data)} days of data")
        
        # Sort by date if available
        if 'Date' in farmer_data.columns:
            farmer_data = farmer_data.sort_values('Date').reset_index(drop=True)
            print(f"   Sorted by date: {farmer_data['Date'].iloc[0]} to {farmer_data['Date'].iloc[-1]}")
        
        # Create a copy
        processed_data = farmer_data.copy()
        
        # STEP 1: Encode categorical features
        print("\n📝 Encoding categorical features...")
        for col in self.categorical_features:
            if col in processed_data.columns:
                encoder = self.encoders.get(col)
                if encoder:
                    processed_data[col] = processed_data[col].astype(str)
                    for idx, val in enumerate(processed_data[col]):
                        if val not in encoder.classes_:
                            print(f"   ⚠️ Unseen label '{val}' in {col}, using '{encoder.classes_[0]}'")
                            processed_data.loc[idx, col] = encoder.classes_[0]
                    processed_data[col] = encoder.transform(processed_data[col])
                    print(f"   ✅ Encoded {col}: values {processed_data[col].unique()}")
            else:
                raise ValueError(f"Missing required column: {col}")
        
        # STEP 2: Extract numerical features
        print("\n📊 Extracting numerical features...")
        numerical_data = processed_data[self.numerical_features].copy()
        numerical_data = numerical_data.astype(np.float32)
        print(f"   Shape: {numerical_data.shape}")
        
        # STEP 3: Handle Insurance_Coverage - FIXED
        print("\n📈 Preparing data for scaling...")
        
        # Check for any columns with constant values that might cause issues
        for col in numerical_data.columns:
            unique_vals = numerical_data[col].nunique()
            if unique_vals == 1:
                print(f"   ℹ️ Column '{col}' is constant ({numerical_data[col].iloc[0]})")
        
        # STEP 4: Scale numerical features
        print("\n📈 Scaling numerical features...")
        try:
            # Convert to numpy array for scaling
            scaled_numerical = self.scaler.transform(numerical_data.values)
            print(f"   ✅ Scaled shape: {scaled_numerical.shape}")
            print(f"   Scaled range: [{scaled_numerical.min():.6f}, {scaled_numerical.max():.6f}]")
            
            if scaled_numerical.min() < -0.1 or scaled_numerical.max() > 1.1:
                print(f"   ⚠️ WARNING: Scaled values outside [0,1] range!")
                print(f"   This indicates the input data may have values outside the training range.")
                print(f"   The model may still work, but predictions might be less reliable.")
                
        except Exception as e:
            print(f"❌ Scaling failed: {e}")
            raise
        
        # STEP 5: Combine features
        print("\n🔗 Combining features...")
        encoded_categorical = processed_data[self.categorical_features].values
        combined_features = np.hstack([encoded_categorical, scaled_numerical])
        print(f"   Combined shape: {combined_features.shape}")
        print(f"   Expected features: {len(self.feature_columns)}")
        
        if combined_features.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Feature mismatch: got {combined_features.shape[1]}, "
                f"expected {len(self.feature_columns)}"
            )
        
        # STEP 6: Reshape for RNN
        sequence = combined_features.reshape(1, SEQUENCE_LENGTH, -1)
        print(f"\n✅ Final sequence shape: {sequence.shape}")
        print("="*60)
        
        return sequence

    def predict(self, farmer_data: Union[pd.DataFrame, Dict, str], threshold: float = 0.5) -> Dict[str, Any]:
        """Make prediction for a single farmer."""
        if not self.is_loaded:
            self.load_artifacts()
        
        try:
            # Convert input to DataFrame if needed
            if isinstance(farmer_data, dict):
                if 'farmer_data' in farmer_data:
                    farmer_data = farmer_data['farmer_data']
                if isinstance(farmer_data, list):
                    farmer_data = pd.DataFrame(farmer_data)
                elif isinstance(farmer_data, dict):
                    farmer_data = pd.DataFrame([farmer_data])
                    
            elif isinstance(farmer_data, str):
                farmer_data = pd.read_csv(farmer_data)
                
            elif not isinstance(farmer_data, pd.DataFrame):
                raise ValueError(f"Unsupported data type: {type(farmer_data)}")
            
            # Preprocess
            sequence = self.preprocess_data(farmer_data)
            
            # Make prediction
            print("\n🤖 Making prediction...")
            probability = float(self.model.predict(sequence, verbose=0)[0][0])
            prediction = 1 if probability >= threshold else 0
            
            result = {
                'prediction': prediction,
                'prediction_label': 'Claim' if prediction == 1 else 'No Claim',
                'probability': probability,
                'confidence': float(probability if prediction == 1 else 1 - probability),
                'threshold_used': threshold,
                'timestamp': datetime.now().isoformat()
            }

            if self.rl_agent is not None:
                rl_decision = self.rl_agent.decide(probability)
                result.update({
                    'rl_action': rl_decision['action'],
                    'rl_action_label': rl_decision['action_label'],
                    'rl_recursive_checks': rl_decision['recursive_checks'],
                    'rl_penalty': rl_decision['penalty'],
                    'rl_state_index': rl_decision['state_index'],
                    'final_prediction': rl_decision['action'],
                    'final_prediction_label': rl_decision['action_label'],
                })
            else:
                result.update({
                    'rl_action': prediction,
                    'rl_action_label': result['prediction_label'],
                    'rl_recursive_checks': 0,
                    'rl_penalty': 0.0,
                    'rl_state_index': self.rl_agent.state_index(probability) if self.rl_agent else None,
                    'final_prediction': prediction,
                    'final_prediction_label': result['prediction_label'],
                })
            
            # Structured prediction output
            print("\n" + "="*60)
            print("🎯 PREDICTION RESULT")
            print("="*60)
            print(f"│ {'Prediction':<15} │ {result['prediction_label']:>30} │")
            print(f"│ {'Probability':<15} │ {result['probability']:>30.4f} ({result['probability']*100:>6.2f}%) │")
            print(f"│ {'Confidence':<15} │ {result['confidence']:>30.4f} ({result['confidence']*100:>6.2f}%) │")
            print(f"│ {'Threshold':<15} │ {result['threshold_used']:>30.4f} │")
            if self.rl_agent is not None:
                print(f"│ {'RL Decision':<15} │ {result['final_prediction_label']:>30} │")
                print(f"│ {'Recursive Checks':<15} │ {result['rl_recursive_checks']:>30} │")
                print(f"│ {'Recursive Penalty':<15} │ {result['rl_penalty']:>30.4f} │")
            print("="*60)
            
            return result
            
        except Exception as e:
            print(f"\n❌ Prediction failed: {e}")
            import traceback
            traceback.print_exc()
            raise
                if 'farmer_data' in farmer_data:
                    farmer_data = farmer_data['farmer_data']
                if isinstance(farmer_data, list):
                    farmer_data = pd.DataFrame(farmer_data)
                elif isinstance(farmer_data, dict):
                    farmer_data = pd.DataFrame([farmer_data])
                    
            elif isinstance(farmer_data, str):
                farmer_data = pd.read_csv(farmer_data)
                
            elif not isinstance(farmer_data, pd.DataFrame):
                raise ValueError(f"Unsupported data type: {type(farmer_data)}")
            
            # Preprocess
            sequence = self.preprocess_data(farmer_data)
            
            # Make prediction
            print("\n🤖 Making prediction...")
            probability = float(self.model.predict(sequence, verbose=0)[0][0])
            prediction = 1 if probability >= threshold else 0
            
            result = {
                'prediction': prediction,
                'prediction_label': 'Claim' if prediction == 1 else 'No Claim',
                'probability': probability,
                'confidence': float(probability if prediction == 1 else 1 - probability),
                'threshold_used': threshold,
                'timestamp': datetime.now().isoformat()
            }
            
            # Structured prediction output
            print("\n" + "="*60)
            print("🎯 PREDICTION RESULT")
            print("="*60)
            print(f"│ {'Prediction':<15} │ {result['prediction_label']:>30} │")
            print(f"│ {'Probability':<15} │ {result['probability']:>30.4f} ({result['probability']*100:>6.2f}%) │")
            print(f"│ {'Confidence':<15} │ {result['confidence']:>30.4f} ({result['confidence']*100:>6.2f}%) │")
            print(f"│ {'Threshold':<15} │ {result['threshold_used']:>30.4f} │")
            print("="*60)
            
            return result
            
        except Exception as e:
            print(f"\n❌ Prediction failed: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main function to test the predictor."""
    predictor = CropInsurancePredictor()
    
    print("\n" + "="*60)
    print("TESTING PREDICTOR WITH SAMPLE DATA")
    print("="*60)
    
    # Load the trained model and artifacts
    predictor.load_artifacts()
    
    # Test with different scenarios using the same predictor
    print("\n📋 TEST 1: Random Weather (Original Sample)")
    print("-"*40)
    
    # Create sample data with proper values
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=30, freq='D')
    
    sample_data = {
        'Farmer_ID': ['F001'] * 30,
        'Date': dates,
        'State': ['California'] * 30,
        'District': ['District_A'] * 30,
        'Crop_Type': ['Wheat'] * 30,
        'Land_Area_Hectare': np.random.uniform(2, 10, 30),
        'Soil_Moisture': np.random.uniform(20, 60, 30),
        'Rainfall_mm': np.random.uniform(0, 50, 30),
        'Temperature_C': np.random.uniform(15, 35, 30),
        'Humidity': np.random.uniform(30, 80, 30),
        'NDVI_Index': np.random.uniform(0.2, 0.8, 30),
        'Previous_Yield': np.random.uniform(1, 5, 30),
        'Pest_Attack_Score': np.random.uniform(0, 10, 30),
        'Water_Stress_Index': np.random.uniform(0, 100, 30),
        'Insurance_Coverage': 85.4,  # Same as training
        'Historical_Claim_Count': np.random.randint(0, 3, 30),
        'Claim_Amount': 0,
        'Claim_Status': 0,
        'Risk_Score': np.random.uniform(0, 100, 30),
        'Expected_Yield': np.random.uniform(2, 6, 30),
        'Target_Label': 0,
    }
    
    df = pd.DataFrame(sample_data)
    df['Soil_Moisture'] = df['Soil_Moisture'] - np.linspace(0, 5, 30)
    df['Soil_Moisture'] = np.clip(df['Soil_Moisture'], 10, 60)
    
    result1 = predictor.predict(df)
    print(f"   Result: {result1['prediction_label']} ({result1['probability']:.4f})")

if __name__ == "__main__":
    main()