import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_model(csv_path='Data/features_3_sec.csv', model_dir='models'):
    print("Loading dataset...")
    data = pd.read_csv(csv_path)
    
    # Drop unnecessary columns
    data = data.drop(columns=['filename', 'length'])
    
    # Encode labels
    print("Encoding labels...")
    label_encoder = LabelEncoder()
    data['label'] = label_encoder.fit_transform(data['label'])
    
    # Split features and target
    X = data.drop(columns=['label'])
    y = data['label']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train model
    print("Training RandomForest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    # Save model and preprocessors
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    print("Saving model and preprocessors...")
    joblib.dump(model, os.path.join(model_dir, 'genre_model.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(label_encoder, os.path.join(model_dir, 'label_encoder.pkl'))
    
    return accuracy

if __name__ == "__main__":
    train_model()
