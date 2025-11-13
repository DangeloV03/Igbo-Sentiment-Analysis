# 🚀 Quick Start Checklist

## For Google Colab Training (Recommended)

### ⏱️ Time: 10-20 minutes

- [ ] 1. Go to [colab.research.google.com](https://colab.research.google.com)
- [ ] 2. Upload `Train_BERT_Colab.ipynb`
- [ ] 3. Enable GPU: Runtime → Change runtime type → GPU → Save
- [ ] 4. Upload `train.tsv` and `test.tsv` (click folder icon, then upload)
- [ ] 5. Run all cells: Runtime → Run all (packages will auto-install)
- [ ] 6. Wait ~10-20 minutes (watch progress bars)
- [ ] 7. Download `bert_model.pth` (right-click → Download)
- [ ] 8. Download `bert_tokenizer` folder (right-click → Download)
- [ ] 9. Place files in your local `models/` directory
- [ ] 10. Run `python app.py`
- [ ] 11. Open browser to `http://localhost:5000`
- [ ] 12. Test with Igbo text! 🎉

**Note:** If you get import errors, see `COLAB_SETUP.md` for troubleshooting.

## Already Have Models?

If you just want to run the app with TF-IDF and SVM:

```bash
python app.py
```

Then open `http://localhost:5000`

## Files You Need

### In Colab:
- `Train_BERT_Colab.ipynb` ✓
- `train.tsv` ✓
- `test.tsv` ✓

### After Training:
- `models/bert_model.pth` (download from Colab)
- `models/bert_tokenizer/` (download from Colab)
- `models/svm_model.pkl` (already have)
- `models/tfidf_vectorizer.pkl` (already have)

## Test Texts to Try

Copy these into the web interface:

**Positive:**
```
Chukwu gozie gi
nime ndum niile ebe nwere olilianya
Ezigbo mmadu
```

**Negative:**
```
Nna Ike Gwuru ooo
Nsogbu dikwa
Onye ara
```

## Troubleshooting

### Colab Issues
- **No GPU?** → Runtime → Change runtime type → GPU
- **Files not found?** → Re-upload train.tsv and test.tsv
- **Out of memory?** → Restart runtime and try again

### Local Issues
- **Flask not found?** → `pip install flask`
- **Model not loading?** → Check files are in `models/` directory
- **Port in use?** → Change port in app.py or kill other process

## Need Help?

1. Check `COLAB_INSTRUCTIONS.md` for detailed Colab steps
2. Check `TRAINING_GUIDE.md` for training options
3. Check `PROJECT_SUMMARY.md` for overview

## Success! ✅

You'll know it's working when:
- Flask app starts without errors
- Browser shows the interface
- You can enter text and get results
- All three models show predictions

---

**That's it! You're ready to go! 🎓**
