# Training Guide for African NLP Sentiment Analysis

## Current Status

✅ **TF-IDF Model**: Trained successfully (91.17% accuracy)
✅ **SVM Model**: Trained successfully (91.17% accuracy)
⏳ **BERT Model**: Ready to train

## Training Time Estimates

### BERT Training Options

| Option | Dataset Size | CPU Time | GPU Time | Accuracy |
|--------|-------------|----------|----------|----------|
| **Fast** (train_bert_fast.py) | 1,500 samples | 30-45 min | 3-5 min | ~85-90% |
| **Full** (train_bert.py) | 10,192 samples | 4-8 hours | 10-20 min | ~92-95% |

### Recommendations

1. **For Quick Testing**: Use `train_bert_fast.py`
   - Good for demonstration and testing
   - Reasonable accuracy
   - Won't take too long

2. **For Best Results**: Use Google Colab with GPU
   - Free GPU access
   - Much faster training
   - Best accuracy

3. **Skip BERT**: Use only TF-IDF/SVM
   - Already 91% accurate
   - Instant inference
   - No additional training needed

## How to Train BERT

### Option 1: Fast Training (30-45 minutes)

```bash
python train_bert_fast.py
```

This will:
- Use 1,500 training samples
- Train for 2 epochs
- Save model to `models/bert_model.pth`
- Save tokenizer to `models/bert_tokenizer/`

### Option 2: Full Training (4-8 hours on CPU)

```bash
python train_bert.py
```

This will:
- Use all 10,192 training samples
- Train for 2 epochs
- Save model to `models/bert_model.pth`
- Save tokenizer to `models/bert_tokenizer/`

### Option 3: Use Google Colab (Recommended for Full Training)

1. Upload your files to Google Drive
2. Open a new Colab notebook
3. Enable GPU: Runtime → Change runtime type → GPU
4. Run the training script

## What Happens During Training

1. **Data Loading**: Loads train.tsv and test.tsv
2. **Preprocessing**: Tokenizes text using BERT tokenizer
3. **Training**: Fine-tunes BERT model for 2 epochs
4. **Evaluation**: Tests on test set and shows metrics
5. **Saving**: Saves model and tokenizer to models/ directory

## After Training

Once BERT is trained, you can run the Flask app:

```bash
python app.py
```

The app will automatically load all three models and display results from each.

## Performance Comparison

Based on the Igbo sentiment dataset:

| Model | Accuracy | Speed | Training Time |
|-------|----------|-------|---------------|
| TF-IDF | 91.17% | Very Fast | 2 minutes |
| SVM | 91.17% | Very Fast | 2 minutes |
| BERT (Fast) | ~87% | Slow | 30-45 min |
| BERT (Full) | ~93% | Slow | 4-8 hours (CPU) |

## Troubleshooting

### Out of Memory Error
- Reduce BATCH_SIZE in the training script
- Use train_bert_fast.py instead
- Close other applications

### Training Too Slow
- Use train_bert_fast.py for subset training
- Use Google Colab with GPU
- Skip BERT and use TF-IDF/SVM only

### Model Not Loading in Flask App
- Make sure models/ directory exists
- Check that .pth and tokenizer files are present
- Restart the Flask app

## Next Steps

1. **Train BERT** (choose fast or full)
2. **Test the Flask app** with all three models
3. **Compare results** on different Igbo texts
4. **Deploy** (optional) to a cloud service

## Questions?

- TF-IDF/SVM already work great (91% accuracy)
- BERT adds marginal improvement but takes much longer
- For a class project, TF-IDF/SVM might be sufficient
- BERT is impressive to show but not strictly necessary
