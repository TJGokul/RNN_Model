"""
Check what features the model expects.
"""

import pickle
import json
from pathlib import Path
from config import FEATURE_COLUMNS_PATH, SCALER_PATH

print("="*50)
print("CHECKING MODEL FEATURES")
print("="*50)

# 1. Check feature columns
print("\n1. Feature columns from training:")
with open(FEATURE_COLUMNS_PATH, 'rb') as f:
    feature_columns = pickle.load(f)

print(f"   Number of features: {len(feature_columns)}")
print(f"   Features: {feature_columns}")

# 2. Check scaler
print("\n2. Scaler information:")
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

print(f"   Features expected: {scaler.n_features_in_}")
print(f"   Feature names (if available): {scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else 'Not available'}")

# 3. Check if there's a mismatch
print("\n3. Checking for mismatches:")
if len(feature_columns) != scaler.n_features_in_:
    print(f"   ⚠️ MISMATCH: feature_columns has {len(feature_columns)} but scaler expects {scaler.n_features_in_}")
else:
    print(f"   ✅ Match: Both have {len(feature_columns)} features")

# 4. Create sample JSON structure
print("\n4. Sample JSON structure (copy this to Postman):")
sample_json = {
    "farmer_data": [
        {col: "value" for col in feature_columns}
    ]
}
print(json.dumps(sample_json, indent=2))

print("\n" + "="*50)