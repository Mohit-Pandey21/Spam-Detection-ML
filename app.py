from flask import Flask, request, jsonify, render_template
import joblib
import os
import sys
import sqlite3
import numpy as np
from datetime import datetime

# We must import the specific cleaning function used by our vectorizer
from src.export_pipeline import production_clean_text
# Dynamically inject into __main__ for joblib unpickling
setattr(sys.modules['__main__'], 'production_clean_text', production_clean_text)

# 1. Initialize the Flask application
app = Flask(__name__)

# 2. Database Init for Live Feedback Loop
DB_PATH = "feedback.db"
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT,
            predicted_label TEXT,
            correct_label TEXT,
            timestamp DATETIME
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# 3. Load the pre-trained machine learning pipeline at startup.
MODEL_PATH = 'models/web_spam_pipeline.pkl'
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"[SUCCESS] Model loaded globally from {MODEL_PATH}")
    
    # [EXPLAINABLE AI] Pre-calculate importance scores for all vocabulary during startup!
    try:
        tfidf = model.named_steps['tfidf']
        clf = model.named_steps['classifier']
        # For MultinomialNB: feature_log_prob_[1] is Spam, [0] is Ham
        # Positives indicate strong spam words, negatives indicate strong ham words
        importance_scores = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    except Exception as e:
        print("[WARNING] Could not construct Explainable AI capabilities:", e)
        importance_scores = None
else:
    model = None
    print(f"[FATAL] Model not found at {MODEL_PATH}. API predictions will fail.")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """ API Endpoint for classifying Messages. """
    if not model:
        return jsonify({"error": "Spam model is currently unavailable on the server."}), 500

    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({"error": "Invalid request. Missing 'message' key."}), 400
            
        raw_text = data['message']
        
        # Base Prediction & Probability extraction
        prediction_val = model.predict([raw_text])[0]
        probabilities = model.predict_proba([raw_text])[0]
        spam_prob = float(probabilities[1]) * 100 
        result = "Spam" if prediction_val == 1 else "Not Spam"
        
        # [EXPLAINABLE AI] Feature Extraction
        trigger_words = []
        if prediction_val == 1 and importance_scores is not None:
            try:
                # Transform the current message into a mathematical vector
                X_vec = tfidf.transform([raw_text])
                
                # Get the column numbers for the words that actually exist in this text
                present_indices = X_vec[0].nonzero()[1]
                
                if len(present_indices) > 0:
                    # Grab our pre-calculated importance scores just for these words
                    present_importances = importance_scores[present_indices]
                    feature_names = tfidf.get_feature_names_out()
                    
                    # Sort them descending (the most "spammy" words float to the top)
                    sorted_idxs = np.argsort(present_importances)[::-1]
                    
                    # Extract the top 3 absolute worst offenders causing the alarm
                    for idx in sorted_idxs[:3]:
                        if present_importances[idx] > 0: 
                            actual_word_idx = present_indices[idx]
                            trigger_words.append(feature_names[actual_word_idx])
            except Exception as e:
                print("Explainability execution failed internally:", e)
        
        return jsonify({
            "prediction": result, 
            "spam_probability": round(spam_prob, 1),
            "trigger_words": trigger_words
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/report_feedback', methods=['POST'])
def report_feedback():
    """ 
    [LIVE FEEDBACK LOOP]
    Saves manually corrected false-positives directly to our SQLite DB 
    so our Data Scientists can use it as gold-standard training data next cycle.
    """
    try:
        data = request.get_json()
        message = data.get('message')
        predicted = data.get('predicted_label')
        correct = data.get('correct_label')
        
        if not all([message, predicted, correct]):
            return jsonify({"error": "Missing vital ML feedback data parameters."}), 400
            
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO user_feedback (message, predicted_label, correct_label, timestamp) VALUES (?, ?, ?, ?)",
            (message, predicted, correct, datetime.now())
        )
        conn.commit()
        conn.close()
        
        return jsonify({"status": "Success! Database intelligently updated for next training epoch."}), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Running in debug mode allows for easier development 
    print("Starting Spamshield ML Pipeline API...")
    app.run(host='0.0.0.0', port=5000, debug=True)
