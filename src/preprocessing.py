import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Download required NLTK data (quietly handles if already downloaded)
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True) # Usually required for newer nltk versions
except Exception:
    pass

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def extract_features_bow(text_series, max_features=None):
    """Converts a pandas Series of text into a Bag of Words matrix."""
    vectorizer = CountVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(text_series)
    return X, vectorizer

def extract_features_tfidf(text_series, max_features=None):
    """Converts a pandas Series of text into a TF-IDF matrix."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(text_series)
    return X, vectorizer

def clean_text(text):
    """
    Cleans text by lowercasing, removing punctuation, 
    tokenizing, removing stop words, and applying stemming.
    """
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Removing Punctuation
    # maketrans creates a translation table that maps punctuation characters to None
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Tokenization
    # Splits the string into a list of individual words
    words = nltk.word_tokenize(text)
    
    # 4 & 5. Removing Stopwords and Stemming
    # Iterates over each word, stems it, but only if it's not a common stop word
    cleaned_words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    # Join back into a continuous string (space-separated) for our vectorizers
    return " ".join(cleaned_words)

def main():
    print("--- Loading Cleaned Dataset ---")
    df = pd.read_csv('data/processed/spam_cleaned.csv')
    
    # Taking a specific example to showcase the transformation
    original_text = df['message'].iloc[2]
    print("\n[Original Text Example]:")
    print(original_text)
    
    print("\n--- Applying Text Preprocessing ---")
    # Apply our clean_text function to the entire 'message' column
    df['clean_message'] = df['message'].apply(clean_text)
    
    cleaned_text = df['clean_message'].iloc[2]
    print("\n[Cleaned Text Example]:")
    print(cleaned_text)
    
    print("\n--- Feature Extraction ---")
    
    # 1. Bag of Words (CountVectorizer)
    print("\n1. Bag of Words (CountVectorizer):")
    # Using the whole dataset, let's keep only max 2000 features as an example
    X_bow, bow_vectorizer = extract_features_bow(df['clean_message'], max_features=2000)
    print(f"Shape of BoW matrix: {X_bow.shape}")
    print(f"Sample of vocabulary list: {list(bow_vectorizer.get_feature_names_out())[150:160]}")
    
    # 2. TF-IDF
    print("\n2. TF-IDF (TfidfVectorizer):")
    X_tfidf, tfidf_vectorizer = extract_features_tfidf(df['clean_message'], max_features=2000)
    print(f"Shape of TF-IDF matrix: {X_tfidf.shape}")
    print(f"Sample of vocabulary list: {list(tfidf_vectorizer.get_feature_names_out())[150:160]}")
    
    # Save the preprocessed dataset
    output_path = 'data/processed/spam_preprocessed.csv'
    df.to_csv(output_path, index=False)
    print(f"\nPreprocessed dataset seamlessly saved to '{output_path}'")

if __name__ == "__main__":
    main()
