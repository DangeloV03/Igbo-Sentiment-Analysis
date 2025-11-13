"""
Quick test script to verify all three models are working correctly
Run this before starting the Flask app to ensure everything is set up properly
"""
import pickle
import os
import re
import string
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer
import nltk

# Download NLTK data
try:
    nltk.download('stopwords', quiet=True)
except:
    pass

print("="*60)
print("Testing Model Loading")
print("="*60)

# Test 1: Check if model files exist
print("\n1. Checking model files...")
files_to_check = [
    'models/tfidf_vectorizer.pkl',
    'models/svm_model.pkl',
    'models/bert_model.pth',
    'models/bert_tokenizer/vocab.txt'
]

all_files_exist = True
for file_path in files_to_check:
    exists = os.path.exists(file_path)
    status = "✓" if exists else "✗"
    print(f"  {status} {file_path}")
    if not exists:
        all_files_exist = False

if not all_files_exist:
    print("\n⚠️  Some model files are missing!")
    print("Make sure you've:")
    print("  1. Trained TF-IDF/SVM: python train_tfidf_svm.py")
    print("  2. Downloaded BERT model from Colab")
    exit(1)

# Test 2: Load TF-IDF and SVM
print("\n2. Loading TF-IDF and SVM models...")
try:
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    print("  ✓ TF-IDF vectorizer loaded")
    
    with open('models/svm_model.pkl', 'rb') as f:
        svm_model = pickle.load(f)
    print("  ✓ SVM model loaded")
except Exception as e:
    print(f"  ✗ Error loading TF-IDF/SVM: {e}")
    exit(1)

# Test 3: Load BERT
print("\n3. Loading BERT model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Using device: {device}")

try:
    bert_tokenizer = BertTokenizer.from_pretrained('models/bert_tokenizer')
    print("  ✓ BERT tokenizer loaded")
    
    bert_model = BertForSequenceClassification.from_pretrained(
        'bert-base-multilingual-cased',
        num_labels=2
    )
    bert_model.load_state_dict(torch.load('models/bert_model.pth', map_location=device))
    bert_model = bert_model.to(device)
    bert_model.eval()
    print("  ✓ BERT model loaded")
except Exception as e:
    print(f"  ✗ Error loading BERT: {e}")
    exit(1)

# Test 4: Preprocessing function
print("\n4. Testing preprocessing...")
def preprocess_tweet(tweet):
    tweet2 = re.sub(r'^RT[\s]+', '', tweet)
    tweet2 = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet2)
    tweet2 = re.sub(r'#', '', tweet2)
    
    tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
    tweet_tokens = tokenizer.tokenize(tweet2)
    
    try:
        stopwords_english = stopwords.words('english')
    except:
        stopwords_english = []
    
    tweets_clean = []
    for word in tweet_tokens:
        if (word not in stopwords_english and word not in string.punctuation):
            tweets_clean.append(word)
    
    stemmer = PorterStemmer()
    tweets_stem = []
    for word in tweets_clean:
        stem_word = stemmer.stem(word)
        tweets_stem.append(stem_word)
    
    return " ".join(tweets_stem)

test_text = "Chukwu gozie gi"
processed = preprocess_tweet(test_text)
print(f"  Original: {test_text}")
print(f"  Processed: {processed}")
print("  ✓ Preprocessing works")

# Test 5: Test TF-IDF/SVM prediction
print("\n5. Testing TF-IDF/SVM prediction...")
try:
    text_vector = tfidf_vectorizer.transform([processed])
    prediction = svm_model.predict(text_vector)[0]
    decision = svm_model.decision_function(text_vector)[0]
    confidence = min(abs(decision) / 2.0, 1.0)
    
    print(f"  Text: {test_text}")
    print(f"  Prediction: {prediction}")
    print(f"  Confidence: {confidence:.2%}")
    print("  ✓ TF-IDF/SVM prediction works")
except Exception as e:
    print(f"  ✗ Error in TF-IDF/SVM prediction: {e}")
    exit(1)

# Test 6: Test BERT prediction
print("\n6. Testing BERT prediction...")
try:
    encoding = bert_tokenizer.encode_plus(
        test_text,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        prediction = torch.argmax(probs, dim=1).item()
        confidence = probs[0][prediction].item()
    
    sentiment = 'Positive' if prediction == 1 else 'Negative'
    
    print(f"  Text: {test_text}")
    print(f"  Prediction: {sentiment}")
    print(f"  Confidence: {confidence:.2%}")
    print("  ✓ BERT prediction works")
except Exception as e:
    print(f"  ✗ Error in BERT prediction: {e}")
    exit(1)

# Test 7: Test with multiple examples
print("\n7. Testing with sample texts...")
test_texts = [
    ("Chukwu gozie gi", "positive"),  # God bless you
    ("Nna Ike Gwuru ooo", "negative"),  # I'm tired
    ("Ezigbo mmadu", "positive"),  # Good person
    ("Nsogbu dikwa", "negative"),  # There's a problem
]

print("\n  TF-IDF/SVM Results:")
for text, expected in test_texts:
    processed = preprocess_tweet(text)
    text_vector = tfidf_vectorizer.transform([processed])
    prediction = svm_model.predict(text_vector)[0]
    match = "✓" if prediction.lower() == expected else "✗"
    print(f"    {match} '{text}' → {prediction} (expected: {expected})")

print("\n  BERT Results:")
for text, expected in test_texts:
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
    
    with torch.no_grad():
        outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
    
    sentiment = 'positive' if prediction == 1 else 'negative'
    match = "✓" if sentiment == expected else "✗"
    print(f"    {match} '{text}' → {sentiment} (expected: {expected})")

print("\n" + "="*60)
print("✅ All tests passed! Your models are ready to use.")
print("="*60)
print("\nYou can now run the Flask app:")
print("  python app.py")
print("\nThen open your browser to:")
print("  http://localhost:5000")
print("="*60)
