import os
import urllib.request
import zipfile
import pandas as pd

def main():
    # Set up project structure
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('src', exist_ok=True)
    os.makedirs('notebooks', exist_ok=True)
    
    # Download dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "data/raw/smsspamcollection.zip"
    
    print("Downloading dataset...")
    if not os.path.exists(zip_path):
        try:
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading: {e}")
            return
    else:
        print("Dataset already downloaded.")
        
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall('data/raw')
        
    # The extracted file is usually named 'SMSSpamCollection'
    data_file = 'data/raw/SMSSpamCollection'
    
    print("\n--- Loading Data ---")
    # Using \t as separator because 'SMSSpamCollection' is a tab-separated file
    df = pd.read_csv(data_file, sep='\t', header=None, names=['label', 'message'])
    
    print("\n--- Basic Exploration ---")
    print(f"Total Rows: {df.shape[0]}, Total Columns: {df.shape[1]}")
    
    print("\nFirst 5 Rows:")
    print(df.head())
    
    print("\nClass Distribution:")
    print(df['label'].value_counts())
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\n--- Preprocessing ---")
    # Convert labels to numerical format: ham=0, spam=1
    print("Converting labels to numerical (ham: 0, spam: 1)...")
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Drop any missing values just in case
    if df.isnull().sum().any():
        print("Dropping rows with missing values...")
        df.dropna(inplace=True)
        
    print("\nFirst 5 Rows after Preprocessing:")
    print(df.head())
    
    # Save the processed data for later use
    processed_path = 'data/processed/spam_cleaned.csv'
    df.to_csv(processed_path, index=False)
    print(f"\nCleaned dataset saved to: {processed_path}")

if __name__ == '__main__':
    main()
