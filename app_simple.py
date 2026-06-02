# app_simple.py
from flask import Flask, render_template_string, request, jsonify
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

app = Flask(__name__)

# Load simple model
model = tf.keras.models.load_model('models/simple_working_model.h5')
scaler = joblib.load('models/simple_scaler.pkl')
features = joblib.load('models/simple_features.pkl')

HTML = '''
<!DOCTYPE html>
<html>
<head><title>DNA Predictor - Simple Version</title></head>
<body>
    <h1>🧬 DNA Pathogenicity Predictor (Simple Working Version)</h1>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="file" accept=".csv">
        <button type="submit">Predict</button>
    </form>
    <div id="results"></div>
    <script>
        document.querySelector('form').onsubmit = async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const res = await fetch('/predict', {method: 'POST', body: formData});
            const data = await res.json();
            let html = '<h2>Results</h2><table border="1"><tr><th>Variant</th><th>Prediction</th><th>Probability</th></tr>';
            data.results.forEach(r => {
                html += `<tr><td>${r.id}</td><td style="color:${r.probability > 0.7 ? 'red' : r.probability < 0.3 ? 'green' : 'orange'}">${r.classification}</td><td>${(r.probability*100).toFixed(1)}%</td></tr>`;
            });
            html += '</table>';
            document.getElementById('results').innerHTML = html;
        };
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    return HTML


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    df = pd.read_csv(file)

    results = []
    for idx, row in df.iterrows():
        # Extract features
        X = []
        for col in features:
            val = row.get(col, 0)
            if pd.isna(val):
                val = 0
            try:
                X.append(float(val))
            except:
                X.append(0)

        # Predict
        X_scaled = scaler.transform([X])
        prob = model.predict(X_scaled, verbose=0)[0][0]

        if prob > 0.7:
            classification = "Pathogenic"
        elif prob < 0.3:
            classification = "Benign"
        else:
            classification = "VUS"

        results.append({
            'id': f"{row.get('CHROM', 'chr1')}:{row.get('POS', 0)}",
            'classification': classification,
            'probability': float(prob)
        })

    return jsonify({'results': results})


if __name__ == '__main__':
    app.run(debug=True, port=5001)