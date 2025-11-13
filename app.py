from flask import Flask, request, jsonify, send_from_directory
import pickle
import os
import re
import string
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW  # For compatibility
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer
import nltk

# Download required NLTK data
try:
    nltk.download('stopwords', quiet=True)
except:
    pass

app = Flask(__name__)

# Global variables for models
tfidf_vectorizer = None
svm_model = None
bert_model = None
bert_tokenizer = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def preprocess_tweet(tweet):
    """Preprocess a tweet for TF-IDF/SVM models"""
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
    try:
        stopwords_english = stopwords.words('english')
    except:
        stopwords_english = []
    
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
    
    return " ".join(tweets_stem)

def load_models():
    """Load all models at startup"""
    global tfidf_vectorizer, svm_model, bert_model, bert_tokenizer
    
    # Load TF-IDF vectorizer
    try:
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        print("✓ TF-IDF vectorizer loaded successfully")
    except Exception as e:
        print(f"✗ Could not load TF-IDF vectorizer: {e}")
    
    # Load SVM model
    try:
        with open('models/svm_model.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        print("✓ SVM model loaded successfully")
    except Exception as e:
        print(f"✗ Could not load SVM model: {e}")
    
    # Load BERT model (optional)
    try:
        if os.path.exists('models/bert_model.pth') and os.path.exists('models/bert_tokenizer'):
            bert_tokenizer = BertTokenizer.from_pretrained('models/bert_tokenizer')
            bert_model = BertForSequenceClassification.from_pretrained(
                'bert-base-multilingual-cased',
                num_labels=2
            )
            bert_model.load_state_dict(torch.load('models/bert_model.pth', map_location=device))
            bert_model = bert_model.to(device)
            bert_model.eval()
            print("✓ BERT model loaded successfully")
        else:
            print("ℹ BERT model not found (optional - run train_bert.py to create it)")
    except Exception as e:
        print(f"ℹ BERT model not available: {e}")

def analyze_tfidf(text):
    """Analyze text using TF-IDF + SVM model"""
    if tfidf_vectorizer is None or svm_model is None:
        return {
            'sentiment': 'Unknown',
            'confidence': 0.0,
            'error': 'TF-IDF/SVM model not loaded'
        }
    
    try:
        # Preprocess the text
        processed_text = preprocess_tweet(text)
        
        # Vectorize
        text_vector = tfidf_vectorizer.transform([processed_text])
        
        # Predict
        prediction = svm_model.predict(text_vector)[0]
        
        # Get confidence (decision function)
        try:
            decision = svm_model.decision_function(text_vector)[0]
            confidence = abs(decision) / 2.0  # Normalize to 0-1 range
            confidence = min(confidence, 1.0)
        except:
            confidence = 0.5
        
        return {
            'sentiment': prediction.capitalize(),
            'confidence': float(confidence)
        }
    except Exception as e:
        return {
            'sentiment': 'Error',
            'confidence': 0.0,
            'error': str(e)
        }

def analyze_svm(text):
    """Analyze text using SVM model (same as TF-IDF since they work together)"""
    return analyze_tfidf(text)

def analyze_bert(text):
    """Analyze text using BERT model"""
    if bert_model is None or bert_tokenizer is None:
        return {
            'sentiment': 'Unknown',
            'confidence': 0.0,
            'error': 'BERT model not loaded'
        }
    
    try:
        # Tokenize
        encoding = bert_tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Predict
        with torch.no_grad():
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probs, dim=1).item()
            confidence = probs[0][prediction].item()
        
        sentiment = 'Positive' if prediction == 1 else 'Negative'
        
        return {
            'sentiment': sentiment,
            'confidence': float(confidence)
        }
    except Exception as e:
        return {
            'sentiment': 'Error',
            'confidence': 0.0,
            'error': str(e)
        }


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Get predictions from all three models
        tfidf_result = analyze_tfidf(text)
        svm_result = analyze_svm(text)
        bert_result = analyze_bert(text)
        
        return jsonify({
            'tfidf': tfidf_result,
            'svm': svm_result,
            'bert': bert_result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    print("Starting African NLP Sentiment Analysis Server...")
    print("Loading models...")
    load_models()
    print("\nServer ready!")
    print("Visit http://localhost:5000 to use the application")
    
    app.run(debug=True, port=5000)
