import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

def load_data(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna(subset=['clean_message', 'label'])
    return df['clean_message'], df['label']

def evaluate_and_print(model_name, model, X_test, y_test):
    predictions = model.predict(X_test)
    
    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions)
    rec = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    
    print(f"\n=========================================")
    print(f"--- {model_name} Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    
    print("\nConfusion Matrix:")
    print("                 Predicted ")
    print("               Ham(0)  Spam(1)")
    print(f"Actual Ham(0)  [{cm[0][0]:<5} {cm[0][1]}]")
    print(f"Actual Spam(1) [{cm[1][0]:<5} {cm[1][1]}]")
    print(f"=========================================\n")

def main():
    data_path = 'data/processed/spam_preprocessed.csv'
    
    print("Loading data for evaluation...")
    X, y = load_data(data_path)
    
    # We must split the same way we did during training to get the correct test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Loading saved models and vectorizer...")
    nb_model = joblib.load('models/naive_bayes.pkl')
    lr_model = joblib.load('models/logistic_regression.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    
    # Transform test set using the fitted vectorizer
    X_test_vec = vectorizer.transform(X_test)
    
    print("Evaluating models...")
    evaluate_and_print("Multinomial Naive Bayes", nb_model, X_test_vec, y_test)
    evaluate_and_print("Logistic Regression", lr_model, X_test_vec, y_test)

if __name__ == "__main__":
    main()
