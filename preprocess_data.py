"""
Extract only the 21 features needed for the model from the large dataset
"""
import pandas as pd
import numpy as np
import os

print("="*60)
print("📊 Preprocessing Large Dataset - Extracting 21 Features")
print("="*60)

# Load your large dataset
input_file = 'data/raw/clinvar_merged_with_labels.csv'  # Your 65k row file
output_file = 'data/training_data_21features.csv'

print(f"\n📂 Loading data from: {input_file}")

# Read only the columns we need (saves memory)
required_columns = [
    'AF_ESP', 'AF_EXAC', 'AF_TGP', 'SIFT_enc', 'PolyPhen_enc',
    'BLOSUM62', 'CADD_norm', 'LoFtool', 'MOTIF_score', 'Consequence_enc',
    'IMPACT_enc', 'SYMBOL_enc', 'DISTANCE', 'STRAND_enc', 'cDNA_pos',
    'CDS_pos', 'CLASS'
]

try:
    # Try to read with only required columns
    df = pd.read_csv(input_file, usecols=required_columns, low_memory=False)
    print(f"✅ Loaded {len(df)} rows with {len(df.columns)} columns")
except:
    # Fallback: read all then filter
    df = pd.read_csv(input_file, low_memory=False)
    df = df[required_columns]
    print(f"✅ Loaded {len(df)} rows, filtered to {len(df.columns)} columns")

# Handle missing values
print("\n🔧 Handling missing values...")
for col in df.columns:
    if col != 'CLASS':
        # Fill numeric missing values with median or 0
        if df[col].dtype in ['float64', 'int64']:
            df[col] = df[col].fillna(df[col].median() if df[col].notna().sum() > 0 else 0)
        else:
            df[col] = df[col].fillna(0)
    else:
        # Fill missing CLASS with 'Uncertain'
        df[col] = df[col].fillna('Uncertain')

# Create log-transformed features
print("\n📈 Creating log-transformed features...")
df['log10_AF_ESP'] = np.log10(df['AF_ESP'].clip(lower=1e-6)) + 5
df['log10_AF_EXAC'] = np.log10(df['AF_EXAC'].clip(lower=1e-6)) + 5
df['log10_AF_TGP'] = np.log10(df['AF_TGP'].clip(lower=1e-6)) + 5

# Create duplicate features for model architecture
df['SIFT_enc_2'] = df['SIFT_enc']
df['PolyPhen_enc_2'] = df['PolyPhen_enc']

# Reorder columns to match model expectation
final_columns = [
    'AF_ESP', 'log10_AF_ESP', 'AF_EXAC', 'log10_AF_EXAC',
    'AF_TGP', 'log10_AF_TGP', 'SIFT_enc', 'PolyPhen_enc',
    'BLOSUM62', 'CADD_norm', 'LoFtool', 'MOTIF_score',
    'Consequence_enc', 'IMPACT_enc', 'SYMBOL_enc', 'DISTANCE',
    'STRAND_enc', 'cDNA_pos', 'CDS_pos', 'SIFT_enc_2', 'PolyPhen_enc_2', 'CLASS'
]

df = df[final_columns]

# Remove rows with NaN in CLASS
df = df.dropna(subset=['CLASS'])
df = df[df['CLASS'].isin(['Pathogenic', 'Benign'])]

print(f"\n✅ Final dataset: {len(df)} rows, {len(df.columns)-1} features + CLASS")

# Save to new file
os.makedirs('data', exist_ok=True)
df.to_csv(output_file, index=False)
print(f"\n💾 Saved to: {output_file}")

# Show class distribution
print(f"\n📊 Class Distribution:")
print(f"   Pathogenic: {(df['CLASS'] == 'Pathogenic').sum()}")
print(f"   Benign: {(df['CLASS'] == 'Benign').sum()}")

print("\n" + "="*60)
print("✅ Preprocessing Complete!")
print("="*60)