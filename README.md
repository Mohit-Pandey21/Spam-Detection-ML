<h1 align="center">🛡️ Spamshield: AI Threat Detection</h1>

<p align="center">
  <strong>An end-to-end Machine Learning pipeline and REST API for real-time spam classification.</strong>
</p>

## 🌟 Key Features
* **Custom NLP Pipeline:** Built a robust data preprocessing system utilizing `NLTK` for tokenization, stop-word removal, and Porter Stemming to dramatically clean raw text.
* **Algorithm Tuning:** Resolved severe class imbalance using SMOTE and `class_weight` adjustments, then executed `GridSearchCV` to definitively optimize hyper-parameters. 
* **End-to-End Serialization:** Used `sklearn.pipeline.Pipeline` to bind the custom NLTK preprocessor directly to the TF-IDF Vectorizer and Multinomial Naive Bayes model into a single portable `.pkl` artifact. 
* **Microservice Architecture:** Deployed the exact model into a `Flask` REST API separating the Python backend completely from the Frontend interface.
* **Explainable UI Visualizer:** Dynamically extracts the mathematical `predict_proba` array and renders a real-time responsive CSS Confidence Meter to the end-user.

## 🛠️ Tech Stack
* **Languages:** Python, JavaScript, HTML5, CSS3
* **Machine Learning:** Scikit-Learn, Pandas, NumPy, NLTK, Imbalanced-Learn
* **Web Framework:** Flask

## 📊 Model Performance

Tested heavily against a 20% validation split of the benchmark UCI SMS dataset. The engineered features plus balancing algorithms yielded significant improvements mathematically: 

| Model Variant | Accuracy | Precision | Recall (Spam) | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (Naive Bayes)** | 97.13% | 100% | 78.5% | 0.8797 |
| **Tuned LR + Feature Eng.** | **98.38%** | **95.17%** | **92.62%** | **0.9388** |

*The aggressive tuning boosted our Spam catch rate (Recall) by ~14% while retaining phenomenal overall accuracy!*

## 🚀 Quick Start Guide

1. Clone the repository and move to directory.
2. Install standard dependencies:
   ```bash
   pip install Flask scikit-learn pandas numpy joblib nltk
   ```
3. Run the backend Flask server locally:
   ```bash
   python app.py
   ```
4. Access the web interface at `http://127.0.0.1:5000`

---
> *Developed as a comprehensive showcase of applied Machine Learning and backend engineering.*
