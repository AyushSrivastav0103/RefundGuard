import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    
    # Features
    # 1. Tamper Score (0.0 to 1.0): Higher is more suspicious
    tamper_score = np.random.beta(2, 5, n_samples)
    
    # 2. User Return Rate (0.0 to 1.0): Historic return rate
    user_return_rate = np.random.beta(1, 10, n_samples)
    
    # 3. Damage Confidence (0.0 to 1.0): Confidence that damage is present
    damage_confidence = np.random.beta(2, 2, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'tamper_score': tamper_score,
        'user_return_rate': user_return_rate,
        'damage_confidence': damage_confidence
    })
    
    # Generate Target (Fraud: 0 or 1)
    # Logic: High tamper or high return rate increases fraud probability
    
    prob_fraud = (
        0.6 * tamper_score +
        0.5 * user_return_rate +
        0.3 * (1 - damage_confidence) # If damage is NOT confident, but they claim refund, maybe suspicious
    )
    
    # Add some noise
    prob_fraud += np.random.normal(0, 0.1, n_samples)
    
    # Sigmoid to 0-1
    prob_fraud = 1 / (1 + np.exp(-5 * (prob_fraud - 0.5)))
    
    df['is_fraud'] = (prob_fraud > 0.5).astype(int)
    
    return df

def train_model():
    print("Generating synthetic data...")
    df = generate_synthetic_data(2000)
    
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X, y)
    
    # Evaluate
    accuracy = model.score(X, y)
    print(f"Model Accuracy: {accuracy:.4f}")
    
    # Save
    model_path = "models/risk_model.pkl"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model()
