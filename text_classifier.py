!pip install pandas numpy matplotlib scikit-learn seaborn nltk

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


class SentimentAnalyzer:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.vectorizer = None
        self.model = None

# TASK 1: Preprocessing
    def preprocess_text(self, text):
        """
        Cleans text: lowercase, remove special chars, remove stopwords, lemmatize.
        """
        try:
            # 1. Lowercase
            text = text.lower()
            # 2. Remove special characters/numbers (keep only letters)
            text = re.sub(r'[^a-z\s]', '', text)
            # 3. Tokenize
            tokens = text.split()
            # 4. Remove Stopwords & Lemmatize
            cleaned_tokens = [
                self.lemmatizer.lemmatize(word) 
                for word in tokens 
                if word not in self.stop_words
            ]
            return ' '.join(cleaned_tokens)
        except Exception as e:
            print(f"Error cleaning text: {e}")
            return ""
    def load_data(self):
        print("Loading Data from CSV...")
        
        try:
            # 1. Read the CSV file
            # Make sure the file name matches exactly what is in your Colab files
            df = pd.read_csv('/content/IMDB Dataset.csv')
            
            # 2. (Optional) Take a smaller sample to speed up testing
            # Using only 2000 rows makes it run faster during the lab
            df = df.iloc[:2000] 
            
            print(f"Success! Loaded {len(df)} rows.")
            
            # 3. CRITICAL: You must return the df variable!
            return df
            
        except FileNotFoundError:
            print("Error: The file '/content/IMDB Dataset.csv' was not found.")
            print("Please upload the file to the Colab 'Files' tab on the left.")
            return None

    def extract_features(self, corpus):
        print("\n--- Task 1: Feature Engineering Comparison ---")
        
        # 1. Bag of Words
        bow_vectorizer = CountVectorizer()
        X_bow = bow_vectorizer.fit_transform(corpus)
        print(f"Bag of Words Shape: {X_bow.shape}")
        
        # 2. TF-IDF
        tfidf_vectorizer = TfidfVectorizer()
        X_tfidf = tfidf_vectorizer.fit_transform(corpus)
        print(f"TF-IDF Shape:       {X_tfidf.shape}")
        
        print("Observation: Shapes are identical, but BoW contains integers while TF-IDF contains floats.")
        
        self.vectorizer = tfidf_vectorizer
        return X_tfidf

        # 2. Classificaion
    def train_model(self, X, y):
        print("\n--- Task 2: Model Training (Logistic Regression) ---")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Train (Logistic Regression is great for sparse text data)
        self.model = LogisticRegression()
        self.model.fit(X_train, y_train)
        
        # Predict
        y_pred = self.model.predict(X_test)
        
        # Metrics
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("\nClassification Report:\n", classification_report(y_test, y_pred))
        
        # Visualization
        plt.figure(figsize=(6, 5))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.model.classes_, yticklabels=self.model.classes_)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        return X_test, y_test, y_pred

    def analyze_failures(self, X_test, y_test, y_pred, raw_text_test):
        print("\n--- Task 3: Sarcasm and Ambiguity Analysis ---")
        
        # Create a dataframe of results
        results = pd.DataFrame({
            'text': raw_text_test,
            'actual': y_test,
            'predicted': y_pred
        })
        
        # Filter for errors
        errors = results[results['actual'] != results['predicted']]
        
        if errors.empty:
            print("Model achieved 100% accuracy on this small split! No errors to analyze.")
            print("In a real scenario, errors often look like this:")
            print("'I love how this movie wasted 2 hours of my life.' -> Pred: Positive (due to 'love'), Actual: Negative.")
        else:
            print(f"Found {len(errors)} misclassified instances.")
            print(errors.head())

        print("\nDiscussion on Sarcasm:")
        print("- Challenge: Sarcasm often uses positive words ('love', 'genius') to convey negative meaning.")
        print("- Solution: Bag-of-Words fails here. We need LSTM/BERT (context) or features like punctuation analysis (!, ...).")

    def analyze_failures(self, X_test, y_test, y_pred, raw_text_test):
        print("\n--- Task 3: Sarcasm and Ambiguity Analysis ---")
        
        # Create a dataframe of results
        results = pd.DataFrame({
            'text': raw_text_test,
            'actual': y_test,
            'predicted': y_pred
        })
        
        # Filter for errors
        errors = results[results['actual'] != results['predicted']]
        
        if errors.empty:
            print("Model achieved 100% accuracy on this small split! No errors to analyze.")
            print("In a real scenario, errors often look like this:")
            print("'I love how this movie wasted 2 hours of my life.' -> Pred: Positive (due to 'love'), Actual: Negative.")
        else:
            print(f"Found {len(errors)} misclassified instances.")
            print(errors.head())

        print("\nDiscussion on Sarcasm:")
        print("- Challenge: Sarcasm often uses positive words ('love', 'genius') to convey negative meaning.")
        print("- Solution: Bag-of-Words fails here. We need LSTM/BERT (context) or features like punctuation analysis (!, ...).")


if __name__ == "__main__":
    # Initialize
    analyzer = SentimentAnalyzer()
    
    # Load
    df = analyzer.load_data()
    
    # Preprocess
    df['clean_text'] = df['review'].apply(analyzer.preprocess_text)
    
    # Extract Features
    X_features = analyzer.extract_features(df['clean_text'])
    
    # Train & Evaluate
    # We pass raw indices to track the original text later
    X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], df['sentiment'], test_size=0.3, random_state=42)
    
    # Vectorize only split data to prevent leakage in a real scenario (simplified above for shape comparison)
    X_train_vec = analyzer.vectorizer.fit_transform(X_train)
    X_test_vec = analyzer.vectorizer.transform(X_test)
    
    # Run Model
    _, _, y_pred = analyzer.train_model(X_train_vec, y_train) # We used internal split in function, but re-doing for flow
    
    # Analyze Errors (Passing the original text corresponding to the test set)
    # Note: In this simplified run, we just look at the function's output logic
    analyzer.analyze_failures(None, y_test, analyzer.model.predict(X_test_vec), X_test)