# Google Colab Setup Commands

## If You Get Import Errors

Run these commands in a Colab cell:

```python
# Install all required packages
!pip install transformers torch pandas scikit-learn tqdm accelerate -q

# Verify installations
import torch
import transformers
import pandas
import sklearn
print(f"✓ PyTorch version: {torch.__version__}")
print(f"✓ Transformers version: {transformers.__version__}")
print(f"✓ Pandas version: {pandas.__version__}")
print(f"✓ Scikit-learn version: {sklearn.__version__}")
```

## Individual Package Installation

If you need to install packages one by one:

```python
# Core ML libraries
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 -q

# Transformers and dependencies
!pip install transformers -q
!pip install accelerate -q

# Data processing
!pip install pandas numpy -q

# ML utilities
!pip install scikit-learn -q

# Progress bars
!pip install tqdm -q
```

## Fix for AdamW Import Error

The error you encountered is because `AdamW` moved from `transformers` to `torch.optim` in newer versions.

**Old way (doesn't work):**
```python
from transformers import AdamW  # ❌ This fails
```

**New way (works):**
```python
from torch.optim import AdamW  # ✅ This works
```

The notebook has been updated to use the correct import.

## Verify GPU is Available

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU detected. Enable GPU: Runtime → Change runtime type → GPU")
```

## Complete Setup Cell

Copy and paste this into the first cell of your Colab notebook:

```python
# Install all dependencies
!pip install -q transformers torch pandas scikit-learn tqdm accelerate

# Import and verify
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Check GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ All packages installed successfully!")
print(f"✓ Using device: {device}")
if device.type == 'cuda':
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
```

## Common Issues and Fixes

### Issue 1: "No module named 'transformers'"
```python
!pip install transformers -q
```

### Issue 2: "cannot import name 'AdamW' from 'transformers'"
```python
# Use this import instead:
from torch.optim import AdamW
```

### Issue 3: "No GPU detected"
- Go to: Runtime → Change runtime type
- Select: GPU
- Click: Save
- Restart runtime

### Issue 4: "CUDA out of memory"
```python
# Reduce batch size
BATCH_SIZE = 8  # or even 4
```

### Issue 5: "Session disconnected"
- Keep the browser tab open
- Don't let computer sleep
- Training should complete in 10-20 minutes

## Package Versions (Tested)

These versions are known to work:
```
torch>=2.0.0
transformers>=4.30.0
pandas>=2.0.0
scikit-learn>=1.3.0
tqdm>=4.65.0
accelerate>=0.20.0
```

## Quick Test

After installation, test that everything works:

```python
# Test imports
try:
    from torch.optim import AdamW
    from transformers import BertTokenizer
    print("✓ All imports successful!")
except ImportError as e:
    print(f"✗ Import error: {e}")

# Test GPU
import torch
if torch.cuda.is_available():
    print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  No GPU - training will be slow")
```

## Ready to Train!

Once all packages are installed and GPU is enabled, you can proceed with the training cells in the notebook.
