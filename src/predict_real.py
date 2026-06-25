"""
Predict using real data from the dataset.
This shows the true performance of your model.
"""

import pandas as pd
import numpy as np
from predict import CropInsurancePredictor
from config import DATASET_PATH, SEQUENCE_LENGTH

def main():
    print("\n" + "="*60)
    print("TESTING WITH REAL DATA FROM DATASET")
    print("="*60)
    
    # Load predictor
    predictor = CropInsurancePredictor()
    predictor.load_artifacts()
    
    # Load real dataset
    df = pd.read_csv(DATASET_PATH)
    print(f"\n📊 Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Find farmers
    farmers = df['Farmer_ID'].unique()
    print(f"   Total farmers: {len(farmers)}")
    
    # Find farmers with claims
    farmers_with_claims = df[df['Target_Label'] == 1]['Farmer_ID'].unique()
    farmers_without_claims = df[df['Target_Label'] == 0]['Farmer_ID'].unique()
    
    print(f"   Farmers with claims: {len(farmers_with_claims)}")
    print(f"   Farmers without claims: {len(farmers_without_claims)}")
    
    results = []
    
    # Test farmers with claims
    print("\n" + "="*60)
    print("TESTING FARMERS WITH CLAIMS")
    print("="*60)
    
    for farmer_id in farmers_with_claims[:3]:  # Test first 3
        farmer_data = df[df['Farmer_ID'] == farmer_id]
        
        if len(farmer_data) == SEQUENCE_LENGTH:
            print(f"\n📋 Farmer: {farmer_id} (Has Claim)")
            print("-"*40)
            result = predictor.predict(farmer_data)
            results.append({
                'farmer_id': farmer_id,
                'actual': 'Claim',
                'predicted': result['prediction_label'],
                'probability': result['probability']
            })
    
    # Test farmers without claims
    print("\n" + "="*60)
    print("TESTING FARMERS WITHOUT CLAIMS")
    print("="*60)
    
    for farmer_id in farmers_without_claims[:3]:  # Test first 3
        farmer_data = df[df['Farmer_ID'] == farmer_id]
        
        if len(farmer_data) == SEQUENCE_LENGTH:
            print(f"\n📋 Farmer: {farmer_id} (No Claim)")
            print("-"*40)
            result = predictor.predict(farmer_data)
            results.append({
                'farmer_id': farmer_id,
                'actual': 'No Claim',
                'predicted': result['prediction_label'],
                'probability': result['probability']
            })
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    correct = sum(1 for r in results if r['actual'] == r['predicted'])
    total = len(results)
    
    print(f"\n📊 Results Summary:")
    print(f"   Total tested: {total}")
    print(f"   Correct: {correct}")
    print(f"   Accuracy: {correct/total*100:.1f}%")
    print("\n📋 Detailed Results:")
    print("-"*50)
    for r in results:
        status = "✅" if r['actual'] == r['predicted'] else "❌"
        print(f"{status} Farmer {r['farmer_id']}: Actual={r['actual']}, Predicted={r['predicted']} ({r['probability']:.4f})")
    print("="*60)

if __name__ == "__main__":
    main()