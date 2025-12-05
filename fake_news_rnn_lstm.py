import os
import re
import argparse
import json
from collections import Counter
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def simple_tokenize(text: str) -> List[str]:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    tokens = text.split()
    return tokens

class Vocab:
    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self, min_freq=2, max_size=None):
        self.min_freq = min_freq
        self.max_size = max_size
        self.token2idx = {self.PAD:0, self.UNK:1}
        self.idx2token = {0:self.PAD, 1:self.UNK}
        self.freqs = Counter()

    def add_texts(self, texts):
        for t in texts:
            self.freqs.update(t)

    def build(self):
        items = [(tok, cnt) for tok, cnt in self.freqs.items() if cnt >= self.min_freq]
        items.sort(key=lambda x: (-x[1], x[0]))
        if self.max_size:
            items = items[: (self.max_size - len(self.token2idx))]
        for tok, _ in items:
            if tok in self.token2idx:
                continue
            idx = len(self.token2idx)
            self.token2idx[tok] = idx
            self.idx2token[idx] = tok

    def encode(self, tokens: List[str], max_len: int) -> List[int]:
        ids = []
        for t in tokens[:max_len]:
            ids.append(self.token2idx.get(t, self.token2idx[self.UNK]))
        # pad
        while len(ids) < max_len:
            ids.append(self.token2idx[self.PAD])
        return ids

    def __len__(self):
        return len(self.token2idx)

class NewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], vocab: Vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = simple_tokenize(self.texts[idx])
        ids = torch.tensor(self.vocab.encode(tokens, self.max_len), dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return ids, label
        
class BaselineRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=1, dropout=0.3, bidirectional=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, nonlinearity='tanh', bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * factor, 2)

    def forward(self, x):
        emb = self.embed(x) 
        out, hn = self.rnn(emb)  
        last = out[:, -1, :]
        out = self.dropout(last)
        logits = self.fc(out)
        return logits

class ImprovedLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=1, dropout=0.3, bidirectional=True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if num_layers>1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * factor, 2)

    def forward(self, x):
        emb = self.embed(x)
        out, (hn, cn) = self.lstm(emb)
        pooled = out.mean(dim=1)
        out = self.dropout(pooled)
        logits = self.fc(out)
        return logits

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    losses = []
    all_preds = []
    all_labels = []
    for X, y in tqdm(dataloader, desc="Train batches", leave=False):
        X = X.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(y.detach().cpu().numpy().tolist())
    acc = accuracy_score(all_labels, all_preds)
    return np.mean(losses), acc

def eval_model(model, dataloader, criterion, device):
    model.eval()
    losses = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            losses.append(loss.item())
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.detach().cpu().numpy().tolist())
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    return np.mean(losses), acc, precision, recall, f1, cm, all_labels, all_preds

def plot_curves(train_losses, val_losses, train_accs, val_accs, out_prefix="out"):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="train_loss")
    plt.plot(val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1,2,2)
    plt.plot(train_accs, label="train_acc")
    plt.plot(val_accs, label="val_acc")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Accuracy")

    plt.tight_layout()
    fname = f"{out_prefix}_curves.png"
    plt.savefig(fname, dpi=150)
    print(f"Saved training curves to {fname}")

def plot_confusion(cm, classes=["real","fake"], out_prefix="out"):
    plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    fname = f"{out_prefix}_confusion.png"
    plt.savefig(fname, dpi=150)
    print(f"Saved confusion matrix to {fname}")

# Main
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    fake_path = os.path.join(SCRIPT_DIR, "News_dataset", "Fake.csv")
    true_path = os.path.join(SCRIPT_DIR, "News_dataset", "True.csv")

    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(f"Missing files:\n{fake_path}\n{true_path}")

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    text_col_candidates = ["text", "content", "title"]

    def detect_text_column(df):
        for col in text_col_candidates:
            if col in df.columns:
                return col
        raise ValueError(f"No valid text column found in {df.columns}")

    fake_text_col = detect_text_column(fake_df)
    true_text_col = detect_text_column(true_df)

    # assign labels (fake=1, real=0)
    fake_df["label"] = 1
    true_df["label"] = 0

    fake_df = fake_df.rename(columns={fake_text_col: "text"})
    true_df = true_df.rename(columns={true_text_col: "text"})

    df = pd.concat([fake_df[["text","label"]], true_df[["text","label"]]], ignore_index=True)

    print("Dataset loaded. Total samples:", len(df))

    
    df = df.dropna(subset=[args.text_col, args.label_col])
    texts = df[args.text_col].astype(str).tolist()
    labels_raw = df[args.label_col].tolist()
    labels = []
    for l in labels_raw:
        if isinstance(l, str):
            l2 = l.strip().lower()
            if l2 in ("fake","1","true","t","yes"):
                labels.append(1)
            elif l2 in ("real","0","false","f","no"):
                labels.append(0)
            else:
                labels.append(1)
        else:
            labels.append(int(l))

    # split
    if args.test_csv:
        df_test = pd.read_csv(args.test_csv)
        test_texts = df_test[args.text_col].astype(str).tolist()
        test_labels = [1 if str(x).strip().lower() in ("fake","1","true","t","yes") else 0 for x in df_test[args.label_col].tolist()]
        train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.15, random_state=42, stratify=labels)
        test_texts = test_texts
        test_labels = test_labels
    else:
        train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.20, random_state=42, stratify=labels)
        train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=0.15, random_state=42, stratify=train_labels)

    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")

    tokenized = [simple_tokenize(t) for t in train_texts]
    vocab = Vocab(min_freq=args.min_freq, max_size=args.max_vocab)
    vocab.add_texts(tokenized)
    vocab.build()
    print("Vocab size:", len(vocab))

    train_ds = NewsDataset(train_texts, train_labels, vocab, max_len=args.max_len)
    val_ds = NewsDataset(val_texts, val_labels, vocab, max_len=args.max_len)
    test_ds = NewsDataset(test_texts, test_labels, vocab, max_len=args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    models_to_run = []
    if args.model in ("rnn", "both"):
        models_to_run.append("rnn")
    if args.model in ("lstm", "both"):
        models_to_run.append("lstm")

    results_summary = {}

    for model_name in models_to_run:
        print("="*40)
        print("Running model:", model_name)
        if model_name == "rnn":
            model = BaselineRNN(vocab_size=len(vocab), embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
                                num_layers=args.num_layers, dropout=args.dropout, bidirectional=args.bidirectional)
        else:
            model = ImprovedLSTM(vocab_size=len(vocab), embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
                                 num_layers=args.num_layers, dropout=args.dropout, bidirectional=args.bidirectional)
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        best_val_f1 = 0.0
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []

        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch}/{args.epochs}")
            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_prec, val_rec, val_f1, cm, _, _ = eval_model(model, val_loader, criterion, device)
            print(f"  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}")
            print(f"  val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_precision={val_prec:.4f} val_recall={val_rec:.4f}")

            train_losses.append(tr_loss)
            val_losses.append(val_loss)
            train_accs.append(tr_acc)
            val_accs.append(val_acc)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                save_path = f"{model_name}_best.pt"
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab.token2idx,
                    "args": vars(args)
                }, save_path)
                print(f"  Saved best model to {save_path}")

        test_loss, test_acc, test_prec, test_rec, test_f1, test_cm, test_labels_list, test_preds_list = eval_model(model, test_loader, criterion, device)
        print("Final test results:")
        print(f"  loss={test_loss:.4f} acc={test_acc:.4f} prec={test_prec:.4f} rec={test_rec:.4f} f1={test_f1:.4f}")
        print("Classification report:\n", classification_report(test_labels_list, test_preds_list, target_names=["real","fake"], zero_division=0))

        out_prefix = f"results_{model_name}"
        plot_curves(train_losses, val_losses, train_accs, val_accs, out_prefix)
        plot_confusion(test_cm, classes=["real","fake"], out_prefix=out_prefix)

        results_summary[model_name] = {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_precision": test_prec,
            "test_recall": test_rec,
            "test_f1": test_f1,
            "confusion_matrix": test_cm.tolist()
        }

    with open("results_summary.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    print("Saved results_summary.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV with columns text,label")#DEPRACATED
    parser.add_argument("--test_csv", type=str, default=None, help="Optional separate test CSV")
    parser.add_argument("--text_col", type=str, default="text")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--model", type=str, choices=["rnn","lstm","both"], default="both")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_freq", type=int, default=2)
    parser.add_argument("--max_vocab", type=int, default=20000)
    parser.add_argument("--max_len", type=int, default=200)
    args = parser.parse_args()
    main(args)
