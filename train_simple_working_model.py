# train_simple_working_model.py
"""
Train a SIMPLE but WORKING model
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import os

print("=" * 60)
print("🧬 Training SIMPLE WORKING Model")
print("=" * 60)

# Load data
df = pd.read_csv('data/clinvar_merged_with_labels.csv', low_memory=False)

# Extract features (simplified - only use numeric columns)
feature_cols = ['AF_ESP', 'AF_EXAC', 'AF_TGP', 'BLOSUM62', 'CADD_PHRED', 'LoFtool', 'DISTANCE']
X_list = []
y_list = []

for idx, row in df.iterrows():
    try:
        # Get clinical significance
        clinical = str(row.get('ClinicalSignificance', ''))

        # Only use clear labels
        if 'Pathogenic' in clinical and 'Benign' not in clinical:
            label = 1
        elif 'Benign' in clinical and 'Pathogenic' not in clinical:
            label = 0
        else:
            continue

        # Extract features
        features = []
        for col in feature_cols:
            val = row.get(col, 0)
            if pd.isna(val):
                val = 0
            try:
                features.append(float(val))
            except:
                features.append(0)

        X_list.append(features)
        y_list.append(label)

    except:
        continue

X = np.array(X_list)
y = np.array(y_list)

print(f"✅ Loaded {len(X)} samples")
print(f"   Pathogenic: {sum(y)}")
print(f"   Benign: {len(y) - sum(y)}")

# Balance the data
n_pathogenic = sum(y)
n_benign = len(y) - n_pathogenic
n_samples = min(n_pathogenic, n_benign)

X_patho = X[y == 1][:n_samples]
X_benign = X[y == 0][:n_samples]
X_balanced = np.vstack([X_patho, X_benign])
y_balanced = np.hstack([np.ones(n_samples), np.zeros(n_samples)])

print(f"✅ Balanced: {len(X_balanced)} samples")

# Split
X_train, X_val, y_train, y_val = train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)


# Build a SIMPLE model (not complex BiLSTM)
def build_simple_model(input_dim):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation='relu')(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, output)


model = build_simple_model(len(feature_cols))
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Train
print("\n🚀 Training simple model...")
model.fit(X_train_scaled, y_train, validation_data=(X_val_scaled, y_val), epochs=50, batch_size=32, verbose=1)

# Evaluate
y_pred = (model.predict(X_val_scaled, verbose=0) > 0.5).astype(int)
accuracy = accuracy_score(y_val, y_pred)
print(f"\n✅ Validation Accuracy: {accuracy:.4f}")

# Save
os.makedirs('models', exist_ok=True)
model.save('models/simple_working_model.h5')
joblib.dump(scaler, 'models/simple_scaler.pkl')
joblib.dump(feature_cols, 'models/simple_features.pkl')

print("\n✅ Simple working model saved!")
print("   Run: python app_simple.py to test")