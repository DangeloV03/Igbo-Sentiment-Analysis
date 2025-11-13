"""
Training script for BERT model for Igbo sentiment analysis
Note: This requires transformers and torch. Install with:
pip install transformers torch tqdm
"""
import pandas as pd
import numpy as np
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW  # AdamW is now in torch.optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cpu':
    print("WARNING: Training on CPU will be very slow. Consider using a GPU or reducing EPOCHS.")

class SentimentDataset(Dataset):
    """Custom Dataset for sentiment analysis"""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = 1 if self.labels[idx] == 'positive' else 0
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def load_data():
    """Load the training and test data"""
    print("Loading data...")
    train = pd.read_csv('train.tsv', sep="\t")
    test = pd.read_csv('test.tsv', sep="\t")
    
    X_train = train['tweet'].values
    y_train = train['label'].values
    X_test = test['tweet'].values
    y_test = test['label'].values
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test

def train_epoch(model, data_loader, optimizer, scheduler, device):
    """Train for one epoch"""
    model.train()
    losses = []
    correct_predictions = 0
    
    for batch in tqdm(data_loader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        logits = outputs.logits
        
        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        
        losses.append(loss.item())
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    
    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses)

def eval_model(model, data_loader, device):
    """Evaluate the model"""
    model.eval()
    losses = []
    correct_predictions = 0
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            
            losses.append(loss.item())
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = correct_predictions.double() / len(data_loader.dataset)
    return accuracy, np.mean(losses), predictions, true_labels

def main():
    # Hyperparameters
    BATCH_SIZE = 8  # Reduced for CPU training
    EPOCHS = 2  # Reduced for faster training
    MAX_LENGTH = 64  # Reduced for faster training
    LEARNING_RATE = 2e-5
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    
    # For faster training on CPU, use a subset of data (optional)
    # Uncomment the lines below to train on a smaller dataset
    # train_size = min(1000, len(X_train))
    # test_size = min(300, len(X_test))
    # X_train, y_train = X_train[:train_size], y_train[:train_size]
    # X_test, y_test = X_test[:test_size], y_test[:test_size]
    # print(f"Using subset: {train_size} train, {test_size} test samples")
    
    # Initialize tokenizer and model
    print("\nInitializing BERT model...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-multilingual-cased',
        num_labels=2
    )
    model = model.to(device)
    
    # Create datasets
    train_dataset = SentimentDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    test_dataset = SentimentDataset(X_test, y_test, tokenizer, MAX_LENGTH)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training loop
    print("\nStarting training...")
    best_accuracy = 0
    
    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch + 1}/{EPOCHS}')
        print('-' * 50)
        
        train_acc, train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        print(f'Train loss: {train_loss:.4f}, Train accuracy: {train_acc:.4f}')
        
        val_acc, val_loss, predictions, true_labels = eval_model(model, test_loader, device)
        print(f'Val loss: {val_loss:.4f}, Val accuracy: {val_acc:.4f}')
        
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(model.state_dict(), 'models/bert_model.pth')
            print(f'Model saved! Best accuracy: {best_accuracy:.4f}')
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation on Test Set")
    print("="*50)
    
    model.load_state_dict(torch.load('models/bert_model.pth'))
    val_acc, val_loss, predictions, true_labels = eval_model(model, test_loader, device)
    
    # Convert predictions back to labels
    pred_labels = ['positive' if p == 1 else 'negative' for p in predictions]
    true_labels_str = ['positive' if t == 1 else 'negative' for t in true_labels]
    
    print(f"\nAccuracy: {accuracy_score(true_labels_str, pred_labels):.4f}")
    print(f"Precision: {precision_score(true_labels_str, pred_labels, average='weighted'):.4f}")
    print(f"Recall: {recall_score(true_labels_str, pred_labels, average='weighted'):.4f}")
    print(f"F1-score: {f1_score(true_labels_str, pred_labels, average='weighted'):.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels_str, pred_labels))
    
    # Save tokenizer
    tokenizer.save_pretrained('models/bert_tokenizer')
    print("\nTokenizer saved to models/bert_tokenizer")
    
    print("\nTraining complete!")

if __name__ == "__main__":
    main()
