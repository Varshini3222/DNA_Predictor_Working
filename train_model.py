"""
Train Hybrid BiLSTM + 1D CNN Model on Large Dataset
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import os

print("="*60)
print("🧬 Training Hybrid BiLSTM + 1D CNN Model")
print("="*60)

# ============================================================
# 1. LOAD DATASET
# ============================================================
print("\n📂 Loading dataset...")

# Load your large dataset (65k rows)
df = pd.read_csv('data/clinvar_merged_with_labels.csv')

print(f"✅ Loaded {len(df)} rows")
print(f"   Columns: {len(df.columns)}")

# ============================================================
# 2. HELPER FUNCTIONS FOR ENCODING
# ============================================================

def encode_sift(sift_val):
    """Encode SIFT scores: tolerated=0, deleterious=1, deleterious_low=0.5"""
    if pd.isna(sift_val):
        return 0
    sift_str = str(sift_val).lower()
    if 'deleterious_low_confidence' in sift_str:
        return 0.5
    elif 'deleterious' in sift_str:
        return 1
    return 0

def encode_polyphen(pp_val):
    """Encode PolyPhen: benign=0, possibly=1, probably=2"""
    if pd.isna(pp_val):
        return 0
    pp_str = str(pp_val).lower()
    if 'probably_damaging' in pp_str:
        return 2
    elif 'possibly_damaging' in pp_str:
        return 1
    return 0

def encode_consequence(cons):
    """Encode consequence types"""
    cons_map = {
        'missense_variant': 1,
        'synonymous_variant': 2,
        'frameshift_variant': 3,
        'stop_gained': 4,
        'splice_region_variant': 5,
        'intron_variant': 6,
        '5_prime_UTR_variant': 7,
        '3_prime_UTR_variant': 8
    }
    return cons_map.get(str(cons), 1)

def encode_impact(impact):
    """Encode impact levels"""
    impact_map = {'HIGH': 3, 'MODERATE': 2, 'LOW': 1, 'MODIFIER': 0}
    return impact_map.get(str(impact), 2)

# ============================================================
# 3. EXTRACT 21 FEATURES
# ============================================================

def extract_21_features(row):
    """Extract exactly 21 features from dataset row"""
    features = np.zeros(21)
    
    # Population frequencies (0, 2, 4)
    features[0] = float(row.get('AF_ESP', 0.0001)) if pd.notna(row.get('AF_ESP')) else 0.0001
    features[2] = float(row.get('AF_EXAC', 0.0001)) if pd.notna(row.get('AF_EXAC')) else 0.0001
    features[4] = float(row.get('AF_TGP', 0.0001)) if pd.notna(row.get('AF_TGP')) else 0.0001
    
    # Log-transformed (1, 3, 5)
    features[1] = np.log10(max(features[0], 1e-6)) + 5 if features[0] > 0 else 0
    features[3] = np.log10(max(features[2], 1e-6)) + 5 if features[2] > 0 else 0
    features[5] = np.log10(max(features[4], 1e-6)) + 5 if features[4] > 0 else 0
    
    # Pathogenicity scores (6, 7)
    features[6] = encode_sift(row.get('SIFT', 0))
    features[7] = encode_polyphen(row.get('PolyPhen', 0))
    
    # Conservation (8, 9)
    features[8] = float(row.get('BLOSUM62', -3)) if pd.notna(row.get('BLOSUM62')) else -3
    cadd = row.get('CADD_PHRED', row.get('CADD_norm', 20))
    features[9] = float(cadd) if pd.notna(cadd) else 20
    
    # Functional impact (10, 11)
    features[10] = float(row.get('LoFtool', 0.1)) if pd.notna(row.get('LoFtool')) else 0.1
    features[11] = float(row.get('MOTIF_SCORE_CHANGE', row.get('MOTIF_score', 0.8))) if pd.notna(row.get('MOTIF_SCORE_CHANGE', row.get('MOTIF_score', 0.8))) else 0.8
    
    # Annotations (12, 13, 14)
    features[12] = encode_consequence(row.get('Consequence', 'missense_variant'))
    features[13] = encode_impact(row.get('IMPACT', 'MODERATE'))
    
    # Gene encoding
    symbol = str(row.get('SYMBOL', 'Unknown'))
    features[14] = abs(hash(symbol)) % 100 + 1
    
    # Position info (15, 16, 17, 18)
    features[15] = float(row.get('DISTANCE', 150)) if pd.notna(row.get('DISTANCE')) else 150
    strand = row.get('STRAND', 1)
    features[16] = 1 if strand == 1 else 0
    features[17] = float(row.get('cDNA_position', 1000)) if pd.notna(row.get('cDNA_position')) else 1000
    features[18] = float(row.get('CDS_position', 1000)) if pd.notna(row.get('CDS_position')) else 1000
    
    # Duplicates (19, 20)
    features[19] = features[6]
    features[20] = features[7]
    
    return features

# Extract features and labels
print("\n📊 Extracting features...")
X = []
y = []

for idx, row in df.iterrows():
    try:
        features = extract_21_features(row)
        clinical = str(row.get('ClinicalSignificance', ''))
        
        if 'Pathogenic' in clinical:
            X.append(features)
            y.append(1)
        elif 'Benign' in clinical:
            X.append(features)
            y.append(0)
    except:
        continue

X = np.array(X)
y = np.array(y)

print(f"✅ Extracted {len(X)} valid samples")
print(f"   Pathogenic: {sum(y)}")
print(f"   Benign: {len(y) - sum(y)}")

# ============================================================
# 4. TRAIN/VALIDATION SPLIT
# ============================================================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Train: {len(X_train)}, Validation: {len(X_val)}")

# ============================================================
# 5. SCALE FEATURES
# ============================================================
print("\n📈 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

os.makedirs('models', exist_ok=True)
joblib.dump(scaler, 'models/scaler.pkl')

# Reshape for CNN
X_train_reshaped = X_train_scaled.reshape(-1, 21, 1)
X_val_reshaped = X_val_scaled.reshape(-1, 21, 1)

# ============================================================
# 6. BUILD MODEL
# ============================================================
print("\n🏗️ Building Hybrid BiLSTM + 1D CNN Model...")

def build_model():
    inputs = layers.Input(shape=(21, 1))
    
    # CNN Branch
    cnn = layers.Conv1D(64, 3, padding='same', activation='relu')(inputs)
    cnn = layers.BatchNormalization()(cnn)
    cnn = layers.MaxPooling1D(2)(cnn)
    cnn = layers.Conv1D(128, 3, padding='same', activation='relu')(cnn)
    cnn = layers.BatchNormalization()(cnn)
    cnn = layers.GlobalAveragePooling1D()(cnn)
    cnn = layers.Dropout(0.3)(cnn)
    
    # LSTM Branch
    lstm = layers.Conv1D(64, 3, padding='same', activation='relu')(inputs)
    lstm = layers.BatchNormalization()(lstm)
    lstm = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(lstm)
    lstm = layers.BatchNormalization()(lstm)
    lstm = layers.Dropout(0.3)(lstm)
    
    # Merge
    concat = layers.Concatenate()([cnn, lstm])
    
    # Dense Layers
    dense = layers.Dense(128, activation='relu')(concat)
    dense = layers.BatchNormalization()(dense)
    dense = layers.Dropout(0.3)(dense)
    dense = layers.Dense(64, activation='relu')(dense)
    dense = layers.BatchNormalization()(dense)
    dense = layers.Dropout(0.2)(dense)
    
    output = layers.Dense(1, activation='sigmoid')(dense)
    
    return Model(inputs, output)

model = build_model()
model.summary()

# ============================================================
# 7. COMPILE & TRAIN
# ============================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

callbacks = [
    callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8),
    callbacks.ModelCheckpoint('models/best_model.h5', monitor='val_accuracy', save_best_only=True)
]

print("\n🚀 Training...")
history = model.fit(
    X_train_reshaped, y_train,
    validation_data=(X_val_reshaped, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# 8. EVALUATE
# ============================================================
y_pred = (model.predict(X_val_reshaped, verbose=0) > 0.5).astype(int)
y_proba = model.predict(X_val_reshaped, verbose=0)

accuracy = accuracy_score(y_val, y_pred)
auc = roc_auc_score(y_val, y_proba)

print(f"\n📊 Validation Results:")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   AUC-ROC: {auc:.4f}")

# ============================================================
# 9. SAVE MODEL
# ============================================================
model.save('models/pathogenicity_model.h5')
print("\n✅ Model saved to models/pathogenicity_model.h5")

# Save feature names
feature_names = [
    'AF_ESP', 'log10_AF_ESP', 'AF_EXAC', 'log10_AF_EXAC',
    'AF_TGP', 'log10_AF_TGP', 'SIFT_enc', 'PolyPhen_enc',
    'BLOSUM62', 'CADD_norm', 'LoFtool', 'MOTIF_score',
    'Consequence_enc', 'IMPACT_enc', 'SYMBOL_enc',
    'DISTANCE', 'STRAND_enc', 'cDNA_pos', 'CDS_pos',
    'SIFT_enc_2', 'PolyPhen_enc_2'
]

os.makedirs('data', exist_ok=True)
with open('data/feature_names.txt', 'w') as f:
    for name in feature_names:
        f.write(f"{name}\n")

print("✅ Feature names saved")
print("\n🎉 Training Complete!")