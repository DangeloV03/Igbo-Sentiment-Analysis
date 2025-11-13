# Google Colab Training Instructions

## Quick Start Guide

### Step 1: Open the Notebook in Colab

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click **File** → **Upload notebook**
3. Upload `Train_BERT_Colab.ipynb`

### Step 2: Enable GPU

1. Click **Runtime** → **Change runtime type**
2. Under **Hardware accelerator**, select **GPU**
3. Click **Save**

### Step 3: Upload Data Files

1. Click the **folder icon** 📁 in the left sidebar
2. Click the **upload** button
3. Upload both files:
   - `train.tsv`
   - `test.tsv`

### Step 4: Run the Notebook

1. Click **Runtime** → **Run all**
2. Wait for training to complete (~10-20 minutes)
3. Watch the progress bars and metrics

### Step 5: Download Trained Model

After training completes:

1. In the left sidebar (files), you'll see:
   - `bert_model.pth` (file)
   - `bert_tokenizer/` (folder)

2. Download the model:
   - Right-click `bert_model.pth` → **Download**

3. Download the tokenizer:
   - Right-click `bert_tokenizer` folder → **Download**
   - This downloads as a zip file

### Step 6: Set Up Locally

1. Extract the `bert_tokenizer.zip` if needed
2. Place files in your local project:
   ```
   models/
   ├── bert_model.pth
   ├── bert_tokenizer/
   │   ├── config.json
   │   ├── tokenizer_config.json
   │   ├── vocab.txt
   │   └── ...
   ├── svm_model.pkl (already there)
   └── tfidf_vectorizer.pkl (already there)
   ```

3. Run your Flask app:
   ```bash
   python app.py
   ```

## Expected Results

### Training Time
- **With GPU**: 10-20 minutes
- **Without GPU**: 4-8 hours (not recommended)

### Expected Accuracy
- **Training accuracy**: ~95-98%
- **Validation accuracy**: ~92-95%
- **Better than TF-IDF/SVM**: ~91%

### What You'll See

During training, you'll see:
```
Epoch 1/3
Training: 100%|██████████| 636/636 [03:45<00:00, loss: 0.2341]
Train loss: 0.2341, Train accuracy: 0.9234
Evaluating: 100%|██████████| 129/129 [00:32<00:00]
Val loss: 0.1876, Val accuracy: 0.9312
✓ Model saved! Best accuracy: 0.9312
```

## Troubleshooting

### "No GPU detected"
- Make sure you enabled GPU: Runtime → Change runtime type → GPU
- Restart runtime: Runtime → Restart runtime

### "Files not found"
- Make sure you uploaded `train.tsv` and `test.tsv`
- Check the files panel on the left

### "Out of memory"
- Reduce BATCH_SIZE from 16 to 8
- Reduce MAX_LENGTH from 128 to 64
- Restart runtime and try again

### "Session disconnected"
- Colab has a timeout after ~12 hours of inactivity
- Keep the tab open and check periodically
- Training should complete in 10-20 minutes, so this shouldn't be an issue

## Tips

1. **Keep the tab open** during training
2. **Don't close the browser** until download is complete
3. **Check the output** to ensure training is progressing
4. **Download immediately** after training completes
5. **Save to Google Drive** (optional) for backup:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !cp bert_model.pth /content/drive/MyDrive/
   !cp -r bert_tokenizer /content/drive/MyDrive/
   ```

## Alternative: Direct Upload to Colab

If you prefer, you can also:

1. Upload files to Google Drive
2. Mount Drive in Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Access files from Drive:
   ```python
   train = pd.read_csv('/content/drive/MyDrive/train.tsv', sep='\t')
   ```

## Next Steps

After downloading the trained model:

1. ✅ Place files in `models/` directory
2. ✅ Run `python app.py`
3. ✅ Open `http://localhost:5000`
4. ✅ Test all three models!

## Questions?

- Training too slow? → Make sure GPU is enabled
- Can't download files? → Try right-click → Download
- Model not loading locally? → Check file paths in `models/` directory
