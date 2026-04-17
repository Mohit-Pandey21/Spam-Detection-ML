import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack, csr_matrix
import string

def print_metrics(name, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"[{name}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
    
def main():
    print("Loading data...")
    df = pd.read_csv('data/processed/spam_preprocessed.csv')
    df = df.dropna(subset=['message', 'clean_message', 'label'])
    
    # Feature engineering
    print("Engineering features (length and punctuation count)...")
    df['msg_length'] = df['message'].apply(len)
    
    def count_punct(text):
         return sum([1 for char in str(text) if char in string.punctuation])
    df['punct_count'] = df['message'].apply(count_punct)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df[['clean_message', 'msg_length', 'punct_count']], 
        df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_text = vectorizer.fit_transform(X_train['clean_message'])
    X_test_text = vectorizer.transform(X_test['clean_message'])
    
    # Scale engineered features
    scaler = StandardScaler()
    X_train_eng = scaler.fit_transform(X_train[['msg_length', 'punct_count']])
    X_test_eng = scaler.transform(X_test[['msg_length', 'punct_count']])
    
    # Combine sparse TFIDF matrix with dense engineered features
    X_train_combined = hstack([X_train_text, csr_matrix(X_train_eng)])
    X_test_combined = hstack([X_test_text, csr_matrix(X_test_eng)])
    
    print("\n--- Baseline Recap ---")
    nb_base = MultinomialNB()
    nb_base.fit(X_train_text, y_train)
    print_metrics("Baseline NB (Text Only)", y_test, nb_base.predict(X_test_text))
    
    print("\n--- Improvement 1: Handling Class Imbalance (Class Weights) ---")
    lr_balanced = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr_balanced.fit(X_train_text, y_train)
    print_metrics("LR Balanced (Text Only)", y_test, lr_balanced.predict(X_test_text))

    print("\n--- Improvement 2: Handling Class Imbalance (SMOTE Synthetic Data) ---")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_text, y_train)
    nb_smote = MultinomialNB()
    nb_smote.fit(X_train_resampled, y_train_resampled)
    print_metrics("NB + SMOTE (Text Only)", y_test, nb_smote.predict(X_test_text))
    
    print("\n--- Improvement 3: Feature Engineering ---")
    lr_features = LogisticRegression(max_iter=1000, random_state=42)
    lr_features.fit(X_train_combined, y_train)
    print_metrics("LR (Text + Engineered Features)", y_test, lr_features.predict(X_test_combined))
    
    print("\n--- Improvement 4: Hyperparameter Tuning (GridSearchCV) ---")
    # Finding the best C (regularization strength) and class_weight for Logistic Regression with our new combined features
    param_grid = {'C': [0.1, 1, 10, 100], 'class_weight': [None, 'balanced']}
    grid = GridSearchCV(LogisticRegression(max_iter=2000, random_state=42), param_grid, scoring='f1', cv=5)
    grid.fit(X_train_combined, y_train)
    
    print(f"Best parameters found by GridSearch: {grid.best_params_}")
    best_model = grid.best_estimator_
    print_metrics("Best Tuned Model", y_test, best_model.predict(X_test_combined))

if __name__ == "__main__":
    main()
