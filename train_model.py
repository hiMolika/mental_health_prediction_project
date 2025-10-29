
# ============================================================================
# FILE: train_model.py
# Complete model training script for Visual Studio Code
# Run this ONCE to train your model, then use app.py for predictions
# ============================================================================

"""
Mental Health Prediction Model Training

This script trains a BERT model for depression detection.
Run this script once to create the 'best_model.pt' file needed by the API.

Usage:
    python train_model.py
    
Output:
    - best_model.pt (trained model file)
    - training_history.png (training curves)
    - confusion_matrix.png (evaluation results)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🧠 MENTAL HEALTH PREDICTION - MODEL TRAINING")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Training configuration"""
    # Data settings
    DATA_PATH = "C:\Mental_Health_Project\depression_reddit_cleaned.csv"  # UPDATE THIS PATH!
    TEXT_COLUMN = 'clean_text'
    LABEL_COLUMN = 'is_depression'
    
    # Model settings
    MODEL_NAME = 'bert-base-uncased'
    MAX_LENGTH = 128
    NUM_LABELS = 2
    
    # Training settings
    BATCH_SIZE = 16  # Reduce to 8 if out of memory
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    
    # Split settings
    TEST_SIZE = 0.15
    VAL_SIZE = 0.15
    RANDOM_STATE = 42
    
    # Output settings
    MODEL_SAVE_PATH = 'best_model.pt'
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = TrainingConfig()

print(f"\n📊 Configuration:")
print(f"   Data: {config.DATA_PATH}")
print(f"   Model: {config.MODEL_NAME}")
print(f"   Device: {config.DEVICE}")
print(f"   Batch Size: {config.BATCH_SIZE}")
print(f"   Epochs: {config.EPOCHS}")
print("="*70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

try:
    df = pd.read_csv(config.DATA_PATH)
    print(f"✅ Dataset loaded successfully!")
    print(f"   Total samples: {len(df)}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"\n   First few rows:")
    print(df.head(3))
    
    # Check label distribution
    if config.LABEL_COLUMN in df.columns:
        print(f"\n   Label distribution:")
        print(df[config.LABEL_COLUMN].value_counts())
    
except FileNotFoundError:
    print(f"❌ ERROR: File not found at {config.DATA_PATH}")
    print(f"\n📥 Please download the dataset from:")
    print(f"   https://www.kaggle.com/datasets/infamouscoder/depression-reddit-cleaned")
    print(f"\n   Then place it in the project root folder.")
    print(f"\n💡 Or update DATA_PATH in this file to point to your CSV file.")
    exit(1)
except Exception as e:
    print(f"❌ ERROR loading data: {str(e)}")
    exit(1)

# ============================================================================
# STEP 2: PREPROCESS DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: PREPROCESSING DATA")
print("="*70)

def clean_text(text):
    """Clean text data"""
    if pd.isna(text):
        return ""
    text = str(text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove special characters (keep basic punctuation)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

print("Cleaning text data...")
df['cleaned_text'] = df[config.TEXT_COLUMN].apply(clean_text)

# Remove empty or very short texts
original_len = len(df)
df = df[df['cleaned_text'].str.len() > 10]
df = df.reset_index(drop=True)

removed = original_len - len(df)
print(f"✅ Removed {removed} empty/short texts")
print(f"✅ Remaining samples: {len(df)}")

# Show sample
print(f"\n📝 Sample cleaned text:")
print(f"   {df['cleaned_text'].iloc[0][:150]}...")

# ============================================================================
# STEP 3: SPLIT DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 3: SPLITTING DATA")
print("="*70)

X = df['cleaned_text'].values
y = df[config.LABEL_COLUMN].values

# First split: separate test set (15%)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=config.TEST_SIZE, 
    random_state=config.RANDOM_STATE, stratify=y
)

# Second split: separate train and validation (15% of remaining)
val_size_adjusted = config.VAL_SIZE / (1 - config.TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_size_adjusted,
    random_state=config.RANDOM_STATE, stratify=y_temp
)

print(f"✅ Train set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"✅ Validation set: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
print(f"✅ Test set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")

print(f"\n📊 Label distribution:")
print(f"   Train - Class 0: {np.sum(y_train==0)} | Class 1: {np.sum(y_train==1)}")
print(f"   Val   - Class 0: {np.sum(y_val==0)} | Class 1: {np.sum(y_val==1)}")
print(f"   Test  - Class 0: {np.sum(y_test==0)} | Class 1: {np.sum(y_test==1)}")

# ============================================================================
# STEP 4: CREATE DATASET CLASS
# ============================================================================

class DepressionDataset(Dataset):
    """PyTorch Dataset for depression detection"""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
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
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ============================================================================
# STEP 5: INITIALIZE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 4: INITIALIZING MODEL")
print("="*70)

print("Loading tokenizer...")
try:
    tokenizer = BertTokenizer.from_pretrained(config.MODEL_NAME)
    print("✅ Tokenizer loaded")
except Exception as e:
    print(f"❌ Failed to load tokenizer: {str(e)}")
    print("💡 Make sure you have internet connection for first-time download")
    exit(1)

print("Loading BERT model...")
try:
    model = BertForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS
    )
    model = model.to(config.DEVICE)
    print("✅ Model loaded")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    print(f"   Model size: ~{total_params * 4 / (1024**2):.1f} MB")
except Exception as e:
    print(f"❌ Failed to load model: {str(e)}")
    exit(1)

# ============================================================================
# STEP 6: CREATE DATALOADERS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: CREATING DATALOADERS")
print("="*70)

train_dataset = DepressionDataset(X_train, y_train, tokenizer, config.MAX_LENGTH)
val_dataset = DepressionDataset(X_val, y_val, tokenizer, config.MAX_LENGTH)
test_dataset = DepressionDataset(X_test, y_test, tokenizer, config.MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

print(f"✅ Train batches: {len(train_loader)}")
print(f"✅ Validation batches: {len(val_loader)}")
print(f"✅ Test batches: {len(test_loader)}")
print(f"   Batch size: {config.BATCH_SIZE}")

# ============================================================================
# STEP 7: TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, data_loader, optimizer, scheduler, device):
    """Train for one epoch"""
    model.train()
    losses = []
    correct = 0
    total = 0
    
    progress_bar = tqdm(data_loader, desc='Training')
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits
        
        # Calculate accuracy
        _, preds = torch.max(logits, dim=1)
        correct += torch.sum(preds == labels)
        total += labels.size(0)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        losses.append(loss.item())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    accuracy = correct.double() / total
    avg_loss = np.mean(losses)
    
    return avg_loss, accuracy.item()


def eval_model(model, data_loader, device):
    """Evaluate model"""
    model.eval()
    losses = []
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            
            _, preds = torch.max(logits, dim=1)
            correct += torch.sum(preds == labels)
            total += labels.size(0)
            losses.append(loss.item())
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct.double() / total
    avg_loss = np.mean(losses)
    
    return avg_loss, accuracy.item(), all_preds, all_labels

# ============================================================================
# STEP 8: TRAIN MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 6: TRAINING MODEL")
print("="*70)
print(f"⏱️  Estimated time:")
print(f"   With GPU: 30-60 minutes")
print(f"   With CPU: 2-4 hours")
print("="*70)
print(f"💡 Training will start in 3 seconds...")
import time
time.sleep(3)

# Setup optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE)
total_steps = len(train_loader) * config.EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=0, 
    num_training_steps=total_steps
)

# Training history
best_val_accuracy = 0
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

# Training loop
for epoch in range(config.EPOCHS):
    print(f"\n{'='*70}")
    print(f"📚 Epoch {epoch + 1}/{config.EPOCHS}")
    print(f"{'='*70}")
    
    # Train
    train_loss, train_acc = train_epoch(
        model, train_loader, optimizer, scheduler, config.DEVICE
    )
    print(f"✅ Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} ({train_acc*100:.2f}%)")
    
    # Validate
    val_loss, val_acc, _, _ = eval_model(model, val_loader, config.DEVICE)
    print(f"✅ Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} ({val_acc*100:.2f}%)")
    
    # Save history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    # Save best model
    if val_acc > best_val_accuracy:
        best_val_accuracy = val_acc
        torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
        print(f"💾 Model saved! (Best Val Acc: {val_acc:.4f})")

print(f"\n{'='*70}")
print(f"🎉 TRAINING COMPLETE!")
print(f"   Best Validation Accuracy: {best_val_accuracy:.4f} ({best_val_accuracy*100:.2f}%)")
print("="*70)

# ============================================================================
# STEP 9: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "="*70)
print("STEP 7: EVALUATING ON TEST SET")
print("="*70)

# Load best model
model.load_state_dict(torch.load(config.MODEL_SAVE_PATH))
model.eval()

# Evaluate
test_loss, test_acc, preds, labels = eval_model(model, test_loader, config.DEVICE)

# Calculate metrics
accuracy = accuracy_score(labels, preds)
precision = precision_score(labels, preds, average='binary')
recall = recall_score(labels, preds, average='binary')
f1 = f1_score(labels, preds, average='binary')

print(f"\n{'='*70}")
print(f"📊 TEST SET RESULTS")
print(f"{'='*70}")
print(f"✅ Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"✅ Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"✅ Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"✅ F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
print("="*70)

# Detailed classification report
print(f"\n📋 DETAILED CLASSIFICATION REPORT:")
print("="*70)
print(classification_report(labels, preds, target_names=['Non-Depressed', 'Depressed']))

# ============================================================================
# STEP 10: SAVE VISUALIZATIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 8: CREATING VISUALIZATIONS")
print("="*70)

# Training history plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

epochs_range = range(1, config.EPOCHS + 1)

# Loss plot
ax1.plot(epochs_range, history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=8)
ax1.plot(epochs_range, history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=8)
ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(epochs_range)

# Accuracy plot
ax2.plot(epochs_range, history['train_acc'], 'b-o', label='Train Accuracy', linewidth=2, markersize=8)
ax2.plot(epochs_range, history['val_acc'], 'r-s', label='Val Accuracy', linewidth=2, markersize=8)
ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(epochs_range)
ax2.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✅ Saved: training_history.png")
plt.close()

# Confusion matrix plot
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Depressed', 'Depressed'],
            yticklabels=['Non-Depressed', 'Depressed'],
            annot_kws={'size': 16, 'weight': 'bold'})
plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Saved: confusion_matrix.png")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("🎉 MODEL TRAINING COMPLETE!")
print("="*70)
print(f"\n📁 Output Files:")
print(f"   ✅ {config.MODEL_SAVE_PATH} - Trained model ({best_val_accuracy*100:.2f}% accuracy)")
print(f"   ✅ training_history.png - Training curves")
print(f"   ✅ confusion_matrix.png - Evaluation results")

print(f"\n📊 Final Results:")
print(f"   Accuracy:  {accuracy*100:.2f}%")
print(f"   Precision: {precision*100:.2f}%")
print(f"   Recall:    {recall*100:.2f}%")
print(f"   F1-Score:  {f1*100:.2f}%")

print(f"\n📝 Next Steps:")
print(f"   1. ✅ Model file '{config.MODEL_SAVE_PATH}' is ready to use")
print(f"   2. Run 'python app.py' to start the API server")
print(f"   3. Open 'index.html' in your browser to use the frontend")
print(f"   4. Test predictions with the beautiful interface!")

print("\n" + "="*70)
print("💡 To test the model directly, run:")
print("   python predictor.py")
print("="*70)