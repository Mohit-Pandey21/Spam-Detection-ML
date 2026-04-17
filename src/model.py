import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def load_data(filepath):
    """Loads the preprocessed dataset."""
    df = pd.read_csv(filepath)
    # Important: Drop any rows where clean_message might be NaN 
    # (e.g. if original message was just punctuation that got completely stripped)
    df = df.dropna(subset=['clean_message', 'label'])
    return df['clean_message'], df['label']

def prepare_features(X_train, X_test):
    """Vectorizes text using TF-IDF."""
    vectorizer = TfidfVectorizer(max_features=3000)
    # We FIT the vectorizer ONLY on the training data to avoid data leakage
    # Then we TRANSFORM both train and test using that fitted vocabulary
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    return X_train_vec, X_test_vec, vectorizer

def train_naive_bayes(X_train, y_train):
    """Trains a Multinomial Naive Bayes model."""
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    return nb_model

def train_logistic_regression(X_train, y_train):
    """Trains a Logistic Regression model."""
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    return lr_model

def evaluate_model(model_name, model, X_test, y_test):
    """Predicts on test data and prints evaluation metrics."""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"\n=========================================")
    print(f"--- {model_name} Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=['Ham (0)', 'Spam (1)']))
    print(f"=========================================\n")

def main():
    data_path = 'data/processed/spam_preprocessed.csv'
    
    print("Loading preprocessed data...")
    X, y = load_data(data_path)
    
    print("Splitting data into train and test sets (80% Train, 20% Test)...")
    # Using stratify=y ensures both train and test have the same proportion of spam/ham
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Vectorizing text features using TF-IDF...")
    X_train_vec, X_test_vec, vectorizer = prepare_features(X_train, X_test)
    
    # 1. Naive Bayes
    print("\nTraining Naive Bayes Model...")
    nb_model = train_naive_bayes(X_train_vec, y_train)
    evaluate_model("Multinomial Naive Bayes", nb_model, X_test_vec, y_test)
    
    # 2. Logistic Regression
    print("Training Logistic Regression Model...")
    lr_model = train_logistic_regression(X_train_vec, y_train)
    evaluate_model("Logistic Regression", lr_model, X_test_vec, y_test)
    
    # Save the models and vectorizer for future inference
    os.makedirs('models', exist_ok=True)
    joblib.dump(nb_model, 'models/naive_bayes.pkl')
    joblib.dump(lr_model, 'models/logistic_regression.pkl')
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("Models and TF-IDF vectorizer successfully saved to the 'models/' directory.")

if __name__ == "__main__":
    main()
