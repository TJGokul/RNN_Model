"""
Check the scaler to see what's wrong.
"""

import pickle
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.config import SCALER_PATH, X_TRAIN_PATH

print("="*60)
print("CHECKING SCALER")
print("="*60)

# Load scaler
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

print(f"\n📊 Scaler info:")
print(f"   Type: {type(scaler)}")
print(f"   Features expected: {scaler.n_features_in_}")
print(f"   Feature names: {scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else 'None'}")

# Load training data to check
X_train = np.load(X_TRAIN_PATH)
print(f"\n📊 Training data:")
print(f"   Shape: {X_train.shape}")
print(f"   Min: {X_train.min():.6f}")
print(f"   Max: {X_train.max():.6f}")

# Check if training data is already scaled
if X_train.min() >= 0 and X_train.max() <= 1:
    print(f"   ✅ Training data is already scaled (in [0,1] range)")
else:
    print(f"   ⚠️ Training data is NOT scaled! Min={X_train.min():.6f}, Max={X_train.max():.6f}")
    print(f"   This means the scaler was saved before fitting or the data wasn't scaled properly")

print("\n" + "="*60)