# Models Directory

This directory contains the trained models for the sentiment analysis application.

## Files

### Included in Repository:
- `tfidf_vectorizer.pkl` - TF-IDF vectorizer (small, ~1-2 MB)
- `svm_model.pkl` - SVM classifier (small, ~1-2 MB)
- `bert_tokenizer/` - BERT tokenizer files (small)

### Not Included (Too Large for GitHub):
- `bert_model.pth` - BERT model weights (~500 MB)

## Getting the BERT Model

The BERT model file is too large for GitHub. To get it:

### Option 1: Train in Google Colab (Recommended)
1. Open `Train_BERT_Colab.ipynb` in Google Colab
2. Enable GPU (Runtime → Change runtime type → GPU)
3. Upload `train.tsv` and `test.tsv`
4. Run all cells (~10-20 minutes)
5. Download `bert_model.pth` and place it in this directory

### Option 2: Train Locally
```bash
# Fast training (30-45 minutes on CPU)
python train_bert_fast.py

# Full training (4-8 hours on CPU)
python train_bert.py
```

### Option 3: Download from Release
Check the [Releases](https://github.com/DangeloV03/Igbo-Sentiment-Analysis/releases) page for a pre-trained model.

## Directory Structure

After training, your directory should look like:
```
models/
├── tfidf_vectorizer.pkl (✓ in repo)
├── svm_model.pkl (✓ in repo)
├── bert_model.pth (download separately)
└── bert_tokenizer/ (✓ in repo)
    ├── special_tokens_map.json
    ├── tokenizer_config.json
    └── vocab.txt
```

## Model Performance

| Model | Accuracy | File Size | Training Time |
|-------|----------|-----------|---------------|
| TF-IDF | 91.17% | ~1 MB | 2 minutes |
| SVM | 91.17% | ~1 MB | 2 minutes |
| BERT | ~93-95% | ~500 MB | 10-20 min (GPU) |

## Note

The application will work with just TF-IDF and SVM models if you don't have the BERT model. BERT provides slightly better accuracy but requires more resources.
