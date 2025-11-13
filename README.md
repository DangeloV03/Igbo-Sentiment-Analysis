# African NLP Sentiment Analysis

A web application showcasing three different sentiment analysis models for Igbo language: TF-IDF, SVM, and BERT.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLTK data:
```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Training the Models

### Step 1: Train TF-IDF and SVM Models

```bash
python train_tfidf_svm.py
```

This will:
- Load and preprocess the training data from `train.tsv` and `test.tsv`
- Train a TF-IDF vectorizer
- Train an SVM classifier
- Save both models to the `models/` directory
- Display performance metrics

### Step 2: Train BERT Model (Optional)

You have two options:

#### Option A: Fast Training (Recommended for CPU)
```bash
python train_bert_fast.py
```
- Uses 1,500 training samples (subset)
- **Estimated time: 30-45 minutes on CPU**
- Good for testing and demonstration
- Still achieves decent accuracy (~85-90%)

#### Option B: Full Training (Recommended for GPU)
```bash
python train_bert.py
```
- Uses all 10,000+ training samples
- **Estimated time: 4-8 hours on CPU, 10-20 minutes on GPU**
- Best accuracy (~92-95%)
- Consider using Google Colab with free GPU

**Note:** You can skip BERT training entirely and use only TF-IDF/SVM models, which already achieve 91% accuracy!

## Running the Application

After training the models:

```bash
python app.py
```

Then open your browser to `http://localhost:5000`

## Project Structure

- `index.html` - Frontend interface
- `style.css` - Styling
- `script.js` - Frontend logic
- `app.py` - Flask backend with model integration
- `train_tfidf_svm.py` - Training script for TF-IDF and SVM models
- `train_bert.py` - Training script for BERT model
- `train.tsv` - Training data (Igbo tweets with sentiment labels)
- `test.tsv` - Test data
- `models/` - Directory for trained models

## Data Format

The training and test data are in TSV format with two columns:
- `tweet`: The Igbo text
- `label`: Either "positive" or "negative"

## Models

### TF-IDF + SVM
- Uses TF-IDF vectorization to convert text to numerical features
- SVM classifier for binary sentiment classification
- Fast inference, good baseline performance

### BERT
- Fine-tuned multilingual BERT model
- Better understanding of context and language nuances
- Slower inference but higher accuracy

## Performance

After training, each model will display:
- Accuracy
- Precision
- Recall
- F1-score
- Detailed classification report
