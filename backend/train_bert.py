import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =============================
# CONFIG
# =============================
DATA_PATH = "../data/newsdata.csv"
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LR = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# =============================
# LOAD DATA
# =============================
df = pd.read_csv(DATA_PATH, low_memory=False)

df = df.iloc[:, :2]
df.columns = ["text", "label"]

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)
df = df[df["label"].isin([0, 1])]

print("Dataset cleaned successfully")
print("Total valid samples:", len(df))
print("Label Distribution:")
print(df["label"].value_counts())

# =============================
# SPLIT
# =============================
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42
)

# =============================
# TOKENIZER
# =============================
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

# =============================
# DATASET CLASS
# =============================
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

# =============================
# DATALOADERS
# =============================
train_dataset = NewsDataset(train_texts, train_labels, tokenizer, MAX_LEN)
val_dataset = NewsDataset(val_texts, val_labels, tokenizer, MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# =============================
# MODEL
# =============================
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=LR)

# =============================
# TRAINING LOOP
# =============================
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    print(f"\nStarting Epoch {epoch+1}/{EPOCHS}")

    for batch in tqdm(train_loader):
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1} Completed - Loss: {avg_loss:.4f}")

# =============================
# SAVE MODEL
# =============================
model.save_pretrained("../model/bert_fake_news")
tokenizer.save_pretrained("../model/bert_fake_news")

print("\n✅ BERT training completed successfully")