import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure nltk packages are available inside the script context
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
scikit_stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def production_clean_text(text):
    """
    Self-contained cleaning function for the production pipeline.
    Ensures that when the pipeline runs in the web server, it applies exactly the same logic.
    """
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = nltk.word_tokenize(text)
    cleaned_words = [stemmer.stem(word) for word in words if word not in scikit_stop_words]
    return " ".join(cleaned_words)

def train_and_export():
    print("Loading original raw text data...")
    # Load the pure raw data to ensure the pipeline learns exactly how to handle raw inputs
    df = pd.read_csv('data/raw/SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df = df.dropna()

    X = df['message']
    y = df['label']

    print("Building the single end-to-end Pipeline...")
    # The pipeline internally routes the raw text into `production_clean_text`,
    # passes the result to `TfidfVectorizer`, and the output to `MultinomialNB`.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(preprocessor=production_clean_text, max_features=3000)),
        ('classifier', MultinomialNB())
    ])

    print("Training the Pipeline...")
    pipeline.fit(X, y)

    # Save using joblib for web consumption
    export_path = 'models/web_spam_pipeline.pkl'
    joblib.dump(pipeline, export_path)
    print(f"\n[OK] Pipeline seamlessly packaged and saved to '{export_path}'")

def predict_spam(text):
    """
    Simulates what your web app backend will run.
    Loads the serialized pipeline, feeds it raw text, and returns the classification.
    """
    # 1. Load the model from disk
    model = joblib.load('models/web_spam_pipeline.pkl')
    
    # 2. Sklearn expects a list or 1D array of texts, so we wrap the string in a list
    prediction = model.predict([text])[0]
    
    # 3. Predict the probability for confidence scores
    probabilities = model.predict_proba([text])[0]
    spam_prob = probabilities[1]
    
    label = "Spam" if prediction == 1 else "Ham"
    
    # Print the output for visualization
    print(f"\n--- Testing Web Inference ---")
    print(f"Message: '{text}'")
    print(f"Prediction: {label} (Spam Probability: {spam_prob:.2%})")
    
    return label

def main():
    train_and_export()
    
    # Test a normal message (Ham)
    predict_spam("Hey man, are we still on for the game tonight? Let me know.")
    
    # Test a spammy message (Spam)
    predict_spam("URGENT! You have won a 1 week FREE membership in our $100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010")

if __name__ == "__main__":
    main()
