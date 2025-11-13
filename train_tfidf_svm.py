"""
Training script for TF-IDF and SVM models for Igbo sentiment analysis
"""
import pandas as pd
import numpy as np
import pickle
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer
import nltk

# Download required NLTK data
nltk.download('stopwords', quiet=True)

def preprocess_tweet(tweet):
    """
    Preprocess a tweet by removing URLs, hashtags, and applying tokenization
    """
    # Remove old style retweet text "RT"
    tweet2 = re.sub(r'^RT[\s]+', '', tweet)
    
    # Remove hyperlinks
    tweet2 = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet2)
    
    # Remove hashtags (only the # sign)
    tweet2 = re.sub(r'#', '', tweet2)
    
    # Instantiate tokenizer class
    tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
    
    # Tokenize tweets
    tweet_tokens = tokenizer.tokenize(tweet2)
    
    # Get English stopwords
    stopwords_english = stopwords.words('english')
    
    tweets_clean = []
    for word in tweet_tokens:
        if (word not in stopwords_english and word not in string.punctuation):
            tweets_clean.append(word)
    
    # Instantiate stemming class
    stemmer = PorterStemmer()
    
    # Create an empty list to store the stems
    tweets_stem = []
    for word in tweets_clean:
        stem_word = stemmer.stem(word)
        tweets_stem.append(stem_word)
    
    return tweets_stem

def load_and_preprocess_data():
    """Load and preprocess the training and test data"""
    print("Loading data...")
    train = pd.read_csv('train.tsv', sep="\t")
    test = pd.read_csv('test.tsv', sep="\t")
    
    train_np = train.values
    test_np = test.values
    
    # Separate positive and negative tweets
    train_positive_tweets = train_np[train_np[:, 1] == 'positive']
    train_negative_tweets = train_np[train_np[:, 1] == 'negative']
    test_positive_tweets = test_np[test_np[:, 1] == 'positive']
    test_negative_tweets = test_np[test_np[:, 1] == 'negative']
    
    print(f"Training data: {len(train_positive_tweets)} positive, {len(train_negative_tweets)} negative")
    print(f"Test data: {len(test_positive_tweets)} positive, {len(test_negative_tweets)} negative")
    
    # Preprocess tweets
    print("Preprocessing tweets...")
    preprocessed_train_positive = [preprocess_tweet(tweet[0]) for tweet in train_positive_tweets]
    preprocessed_train_negative = [preprocess_tweet(tweet[0]) for tweet in train_negative_tweets]
    preprocessed_test_positive = [preprocess_tweet(tweet[0]) for tweet in test_positive_tweets]
    preprocessed_test_negative = [preprocess_tweet(tweet[0]) for tweet in test_negative_tweets]
    
    # Combine into strings
    combined_train_tweets = [" ".join(tweet) for tweet in preprocessed_train_positive + preprocessed_train_negative]
    combined_test_tweets = [" ".join(tweet) for tweet in preprocessed_test_positive + preprocessed_test_negative]
    
    # Create labels
    y_train = np.array(['positive'] * len(preprocessed_train_positive) + ['negative'] * len(preprocessed_train_negative))
    y_test = np.array(['positive'] * len(preprocessed_test_positive) + ['negative'] * len(preprocessed_test_negative))
    
    return combined_train_tweets, combined_test_tweets, y_train, y_test

def train_tfidf_model(X_train, X_test, y_train, y_test):
    """Train TF-IDF vectorizer and save it"""
    print("\nTraining TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    
    # Fit and transform training data
    tfidf_train = vectorizer.fit_transform(X_train)
    tfidf_test = vectorizer.transform(X_test)
    
    print(f"TF-IDF training matrix shape: {tfidf_train.shape}")
    print(f"TF-IDF test matrix shape: {tfidf_test.shape}")
    
    # Save the vectorizer
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("TF-IDF vectorizer saved to models/tfidf_vectorizer.pkl")
    
    return tfidf_train, tfidf_test, vectorizer

def train_svm_model(tfidf_train, tfidf_test, y_train, y_test):
    """Train SVM model and save it"""
    print("\nTraining SVM model...")
    svm_model = SVC(kernel='linear', C=1.0, random_state=42)
    svm_model.fit(tfidf_train, y_train)
    
    # Make predictions
    y_pred = svm_model.predict(tfidf_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\nSVM Model Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    with open('models/svm_model.pkl', 'wb') as f:
        pickle.dump(svm_model, f)
    print("SVM model saved to models/svm_model.pkl")
    
    return svm_model

def main():
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Train TF-IDF model
    tfidf_train, tfidf_test, vectorizer = train_tfidf_model(X_train, X_test, y_train, y_test)
    
    # Train SVM model
    svm_model = train_svm_model(tfidf_train, tfidf_test, y_train, y_test)
    
    print("\nTraining complete!")

if __name__ == "__main__":
    main()
