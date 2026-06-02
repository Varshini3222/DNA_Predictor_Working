"""
DNA Pathogenicity Predictor - Production Web Application
Hybrid BiLSTM + 1D CNN Model with SHAP Explanations
"""
import os
import io
import base64
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_file, session
from werkzeug.utils import secure_filename
from flask_cors import CORS
import tempfile
import logging
from datetime import datetime
import uuid
import traceback

# Try to import SHAP (optional - will work without it)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️ SHAP not installed. Run: pip install shap")

# Configure logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'dna-predictor-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['ALLOWED_EXTENSIONS'] = {'csv'}
app.config['SESSION_PERMANENT'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = 3600

CORS(app)

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('uploads', exist_ok=True)
os.makedirs('static', exist_ok=True)

# Global storage for results (as fallback)
results_storage = {}

# ============================================================
# LOAD MODEL AND RESOURCES
# ============================================================
print("\n" + "="*60)
print("🧬 Loading Model and Resources...")
print("="*60)

model = None
scaler = None
feature_names = []
shap_explainer = None

try:
    model = tf.keras.models.load_model('models/best_model.h5')
    print("✅ Model loaded")

    scaler = joblib.load('models/scaler.pkl')
    print("✅ Scaler loaded")

    with open('data/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    print(f"✅ Loaded {len(feature_names)} features")

    # Initialize SHAP explainer
    if SHAP_AVAILABLE and model is not None and scaler is not None:
        print("\n📊 Initializing SHAP explainer...")
        try:
            # Create background data for SHAP
            np.random.seed(42)
            background_data = np.random.randn(50, 21)
            background_scaled = scaler.transform(background_data)
            background_reshaped = background_scaled.reshape(-1, 21, 1)

            # Use GradientExplainer for deep learning models
            shap_explainer = shap.GradientExplainer(model, background_reshaped)
            print("✅ SHAP explainer initialized")
        except Exception as e:
            print(f"⚠️ SHAP initialization failed: {e}")
            print("   Continuing without SHAP explanations")

except Exception as e:
    print(f"❌ Error: {e}")
    print("   Run 'python train_model_balanced.py' first!")

print("="*60)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def parse_csv(filepath):
    """Parse CSV file and extract variants"""
    df = pd.read_csv(filepath)

    required = ['CHROM', 'POS', 'REF', 'ALT']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    variants = []
    for idx, row in df.iterrows():
        variant_data = {
            'chrom': str(row['CHROM']),
            'pos': int(row['POS']),
            'ref': str(row['REF']),
            'alt': str(row['ALT']),
            'id': f"{row['CHROM']}:{row['POS']}{row['REF']}>{row['ALT']}",
            'data': row.to_dict(),
            'gene': row.get('SYMBOL', row.get('SYMBOL_enc', 'Unknown'))
        }
        variants.append(variant_data)

    return variants, df

def extract_21_features(data):
    """Extract 21 features from variant data"""
    features = np.zeros(21)

    def get_val(key, default=0.0):
        val = data.get(key, default)
        if pd.isna(val):
            return default
        try:
            return float(val)
        except:
            return default

    # Population frequencies
    features[0] = get_val('AF_ESP', 0.0001)
    features[2] = get_val('AF_EXAC', 0.0001)
    features[4] = get_val('AF_TGP', 0.0001)

    # Log-transformed
    features[1] = np.log10(max(features[0], 1e-6)) + 5 if features[0] > 0 else 0
    features[3] = np.log10(max(features[2], 1e-6)) + 5 if features[2] > 0 else 0
    features[5] = np.log10(max(features[4], 1e-6)) + 5 if features[4] > 0 else 0

    # Pathogenicity scores
    features[6] = get_val('SIFT_enc', 0)
    features[7] = get_val('PolyPhen_enc', 0)
    features[8] = get_val('BLOSUM62', -3)
    features[9] = get_val('CADD_norm', 20)
    features[10] = get_val('LoFtool', 0.1)
    features[11] = get_val('MOTIF_score', 0.8)

    # Annotations
    features[12] = get_val('Consequence_enc', 1)
    features[13] = get_val('IMPACT_enc', 3)
    features[14] = get_val('SYMBOL_enc', 1)
    features[15] = get_val('DISTANCE', 150)
    features[16] = get_val('STRAND_enc', 1)
    features[17] = get_val('cDNA_pos', 1000)
    features[18] = get_val('CDS_pos', 1000)

    # Duplicates
    features[19] = features[6]
    features[20] = features[7]

    return features

def get_shap_explanation(features, classification=None):
    """Get SHAP explanation for a single variant"""
    if shap_explainer is None or scaler is None:
        return None

    try:
        # Scale and reshape
        features_scaled = scaler.transform([features])
        features_reshaped = features_scaled.reshape(1, 21, 1)

        # Calculate SHAP values
        shap_values = shap_explainer.shap_values(features_reshaped)

        # Handle different return formats
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values_flat = shap_values.flatten()
        shap_abs = np.abs(shap_values_flat)

        # Get top 6 features by absolute contribution
        top_indices = np.argsort(shap_abs)[-6:][::-1]

        # Feature names for display
        display_names = [
            'AF_ESP', 'log10_AF_ESP', 'AF_EXAC', 'log10_AF_EXAC',
            'AF_TGP', 'log10_AF_TGP', 'SIFT', 'PolyPhen',
            'BLOSUM62', 'CADD', 'LoFtool', 'MOTIF',
            'Consequence', 'IMPACT', 'Gene', 'DISTANCE',
            'STRAND', 'cDNA_pos', 'CDS_pos', 'SIFT_2', 'PolyPhen_2'
        ]

        # Build explanation
        features_list = []
        for i in top_indices:
            contribution = float(shap_values_flat[i])
            features_list.append({
                'name': display_names[i] if i < len(display_names) else feature_names[i] if i < len(feature_names) else f'Feature_{i}',
                'value': float(features[i]),
                'contribution': contribution,
                'abs_contribution': float(shap_abs[i])
            })

        # Determine direction based on actual classification
        if classification == "Pathogenic":
            direction = "Pathogenic"
            direction_explanation = "These features support the Pathogenic classification."
        elif classification == "Benign":
            direction = "Benign"
            direction_explanation = "Despite some features suggesting pathogenicity, the overall prediction is Benign."
        else:
            total_contribution = sum(f['contribution'] for f in features_list)
            direction = "Pathogenic" if total_contribution > 0 else "Benign"
            direction_explanation = f"These features collectively push the prediction toward {direction}."

        summary = f"Top contributing features: {', '.join([f['name'] for f in features_list[:3]])}. " \
                  f"{direction_explanation}"

        return {
            'features': features_list,
            'summary': summary,
            'type': 'shap'
        }

    except Exception as e:
        logger.error(f"SHAP explanation failed: {e}")
        return None

def predict_batch(variants, show_progress=False):
    """Predict with adaptive thresholds"""
    if model is None or scaler is None:
        return [], "Model not loaded"

    results = []
    probabilities = []

    # First pass: get all probabilities
    for idx, variant in enumerate(variants):
        features = extract_21_features(variant['data'])
        X_scaled = scaler.transform([features])
        X_reshaped = X_scaled.reshape(1, -1, 1)
        prob = model.predict(X_reshaped, verbose=0)[0][0]
        probabilities.append(prob)

        results.append({
            'id': variant['id'],
            'chrom': variant['chrom'],
            'pos': variant['pos'],
            'ref': variant['ref'],
            'alt': variant['alt'],
            'probability': float(prob),
            'gene': variant.get('gene', 'Unknown'),
            'index': idx,
            'features': features.tolist()
        })

        if show_progress and (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{len(variants)}")

    # Calculate dynamic thresholds based on data distribution
    probs_array = np.array(probabilities)
    mean_prob = np.mean(probs_array)
    std_prob = np.std(probs_array)

    # Use mean +/- 0.3*std as thresholds
    PATHOGENIC_THRESHOLD = mean_prob + (0.3 * std_prob)
    BENIGN_THRESHOLD = mean_prob - (0.3 * std_prob)

    print(f"Dynamic thresholds - Pathogenic: >{PATHOGENIC_THRESHOLD:.3f}, Benign: <{BENIGN_THRESHOLD:.3f}")

    # Second pass: classify with dynamic thresholds
    for result in results:
        prob = result['probability']

        if prob >= PATHOGENIC_THRESHOLD:
            result['classification'] = "Pathogenic"
            result['confidence'] = prob
        elif prob <= BENIGN_THRESHOLD:
            result['classification'] = "Benign"
            result['confidence'] = 1 - prob
        else:
            result['classification'] = "Uncertain (VUS)"
            result['confidence'] = max(prob, 1 - prob)

    # Sort by confidence
    results.sort(key=lambda x: x['confidence'], reverse=True)

    return results, None

def generate_plot(results):
    """Generate summary plot"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    classes = {'Pathogenic': 0, 'Benign': 0, 'Uncertain (VUS)': 0}
    for r in results:
        classes[r['classification']] += 1

    colors = ['#ff6b6b', '#51cf66', '#ffd43b']
    axes[0].pie(classes.values(), labels=classes.keys(), autopct='%1.1f%%', colors=colors, explode=(0.05, 0, 0))
    axes[0].set_title('Prediction Distribution', fontsize=14, fontweight='bold')

    pathogenic_conf = [r['confidence'] for r in results if r['classification'] == 'Pathogenic']
    benign_conf = [r['confidence'] for r in results if r['classification'] == 'Benign']

    if pathogenic_conf:
        axes[1].hist(pathogenic_conf, bins=20, alpha=0.7, color='#ff6b6b', label='Pathogenic')
    if benign_conf:
        axes[1].hist(benign_conf, bins=20, alpha=0.7, color='#51cf66', label='Benign')

    axes[1].set_xlabel('Confidence Score')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Confidence Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    img_bytes = io.BytesIO()
    plt.savefig(img_bytes, format='png', dpi=150, bbox_inches='tight')
    img_bytes.seek(0)
    plt.close()

    return base64.b64encode(img_bytes.getvalue()).decode()

def cache_results(session_id, response_data):
    """Cache results to disk"""
    cache_file = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_cache.json")
    cache_data = {
        'timestamp': datetime.now().isoformat(),
        'filename': response_data.get('filename', 'unknown'),
        'results': response_data.get('results', [])
    }
    with open(cache_file, 'w') as f:
        json.dump(cache_data, f)
    logger.info(f"Results cached for session {session_id}")

def get_cached_results(session_id):
    """Get cached results"""
    cache_file = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_cache.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                return json.load(f)
        except:
            return None
    return None

# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Please upload CSV file'}), 400

    session_id = str(uuid.uuid4())
    filename = secure_filename(f"{session_id}_{file.filename}")
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    session['uploaded_file'] = filepath
    session['session_id'] = session_id
    session['original_filename'] = file.filename

    return jsonify({'success': True, 'filename': file.filename, 'session_id': session_id})

@app.route('/process', methods=['POST'])
def process_file():
    filepath = session.get('uploaded_file')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'No file found'}), 400

    try:
        variants, df = parse_csv(filepath)
        results, error = predict_batch(variants, show_progress=True)

        if error:
            return jsonify({'error': error}), 500

        plot_data = generate_plot(results)

        counts = {'Pathogenic': 0, 'Benign': 0, 'Uncertain (VUS)': 0}
        for r in results:
            counts[r['classification']] += 1

        # Cache results for detail view
        session_id = session.get('session_id')
        filename = session.get('original_filename', 'unknown')

        response = {
            'success': True,
            'total': len(results),
            'pathogenic_count': counts['Pathogenic'],
            'benign_count': counts['Benign'],
            'uncertain_count': counts['Uncertain (VUS)'],
            'plot': plot_data,
            'results': results[:100],
            'processed_at': datetime.now().isoformat(),
            'filename': filename
        }

        if session_id:
            cache_results(session_id, response)

        return jsonify(response)

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/variant/<variant_id>')
def variant_detail_api(variant_id):
    """Get detailed information for a specific variant with SHAP explanation"""
    session_id = session.get('session_id')
    if not session_id:
        return jsonify({'error': 'No active session'}), 400

    cached = get_cached_results(session_id)

    variant_data = None
    if cached and 'results' in cached:
        for result in cached['results']:
            if result['id'] == variant_id:
                variant_data = result
                break

    if not variant_data:
        return jsonify({'error': 'Variant not found'}), 404

    # Get full variant data from original file
    filepath = session.get('uploaded_file')
    full_data = None
    features = None

    if filepath and os.path.exists(filepath) and filepath.endswith('.csv'):
        try:
            df = pd.read_csv(filepath)
            matching = df[(df['CHROM'].astype(str) == variant_data['chrom']) &
                         (df['POS'].astype(int) == variant_data['pos'])]
            if not matching.empty:
                full_data = matching.iloc[0].to_dict()
                features = extract_21_features({'data': full_data})
        except Exception as e:
            logger.error(f"Error loading full variant data: {e}")

    # Generate explanation
    explanation = None
    if features is not None:
        if SHAP_AVAILABLE and shap_explainer is not None:
            explanation = get_shap_explanation(features, variant_data.get('classification'))

    if explanation is None:
        explanation = {
            'features': [],
            'summary': 'Explanation not available',
            'type': 'none'
        }

    return jsonify({
        'variant': variant_data,
        'explanation': explanation,
        'features': full_data
    })

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'features': len(feature_names),
        'shap_available': SHAP_AVAILABLE and shap_explainer is not None
    })

@app.route('/download/<format>')
def download_results(format):
    """Download results in CSV, Excel, or PDF format"""
    session_id = session.get('session_id')

    if not session_id:
        return jsonify({'error': 'No session found. Please process a file first.'}), 400

    cached = get_cached_results(session_id)

    if not cached or 'results' not in cached:
        return jsonify({'error': 'No results found. Please process a file first.'}), 400

    results = cached['results']
    filename_base = cached.get('filename', 'results').replace('.csv', '')

    if format == 'csv':
        df = pd.DataFrame(results)
        output = io.StringIO()
        df.to_csv(output, index=False)
        return send_file(
            io.BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'{filename_base}_predictions.csv'
        )

    elif format == 'excel':
        try:
            df = pd.DataFrame(results)
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Predictions', index=False)
            output.seek(0)
            return send_file(
                output,
                mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                as_attachment=True,
                download_name=f'{filename_base}_predictions.xlsx'
            )
        except Exception as e:
            return jsonify({'error': f'Excel export failed: {str(e)}. Install openpyxl: pip install openpyxl'}), 500

    elif format == 'pdf':
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

            output = io.BytesIO()
            doc = SimpleDocTemplate(output, pagesize=letter)
            elements = []
            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#667eea')
            )
            elements.append(Paragraph("DNA Pathogenicity Predictor Report", title_style))
            elements.append(Spacer(1, 12))

            summary_text = f"""
            <b>File:</b> {filename_base}<br/>
            <b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>
            <b>Total Variants:</b> {len(results)}<br/>
            <b>Pathogenic:</b> {sum(1 for r in results if r.get('classification') == 'Pathogenic')}<br/>
            <b>Benign:</b> {sum(1 for r in results if r.get('classification') == 'Benign')}<br/>
            <b>VUS:</b> {sum(1 for r in results if r.get('classification') == 'Uncertain (VUS)')}
            """
            elements.append(Paragraph(summary_text, styles['Normal']))
            elements.append(Spacer(1, 24))

            table_data = [['#', 'Variant', 'Gene', 'Classification', 'Probability', 'Confidence']]
            for i, r in enumerate(results[:50], 1):
                table_data.append([
                    str(i),
                    r.get('id', 'N/A'),
                    r.get('gene', 'Unknown'),
                    r.get('classification', 'N/A'),
                    f"{r.get('probability', 0):.1%}",
                    f"{r.get('confidence', 0):.1%}"
                ])

            table = Table(table_data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
            ]))
            elements.append(table)

            doc.build(elements)
            output.seek(0)

            return send_file(
                output,
                mimetype='application/pdf',
                as_attachment=True,
                download_name=f'{filename_base}_report.pdf'
            )
        except ImportError:
            return jsonify({'error': 'PDF generation failed. Install reportlab: pip install reportlab'}), 500
        except Exception as e:
            return jsonify({'error': f'PDF generation failed: {str(e)}'}), 500

    return jsonify({'error': 'Invalid format'}), 400

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🧬 DNA PATHOGENICITY PREDICTOR")
    print("="*60)
    print(f"SHAP Available: {SHAP_AVAILABLE and shap_explainer is not None}")
    print("\n🌐 Starting web server...")
    print("   http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)