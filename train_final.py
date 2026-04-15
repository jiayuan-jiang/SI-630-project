import pandas as pd
import numpy as np
import torch
import os, json, logging
from datetime import datetime
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    f1_score, accuracy_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
DATA_CSV   = "./data/data.csv"
WA_CSV     = "./data/wa_tweets.csv"
MODEL_NAME = "microsoft/deberta-v3-base"
CKPT_DIR   = "./checkpoints"
REPORT_DIR = "./reports"
MAX_LEN       = 256
BATCH_SIZE    = 32
EPOCHS        = 8
LR            = 1e-5
SEED          = 42
EARLY_STOP    = 3   # patience

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,   exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────
log_path = f"{REPORT_DIR}/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
)
log = logging.getLogger()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device: {device}")

# ─────────────────────────────────────────
# Data loading and balanced sampling
# ─────────────────────────────────────────
log.info("Loading data.csv ...")
df = pd.read_csv(DATA_CSV, on_bad_lines="skip", engine="python")[["text", "outage"]].dropna()
df = df.rename(columns={"outage": "label"})
df["label"] = df["label"].astype(int)
log.info(f"Raw samples: {len(df)}  distribution: {df['label'].value_counts().to_dict()}")

# 15000 per class; 10000 train / 5000 test
outage_df    = df[df["label"] == 1].sample(n=15000, random_state=SEED)
no_outage_df = df[df["label"] == 0].sample(n=15000, random_state=SEED)
train_out, test_out = train_test_split(outage_df,    test_size=5000, random_state=SEED)
train_no,  test_no  = train_test_split(no_outage_df, test_size=5000, random_state=SEED)
train_df = pd.concat([train_out, train_no]).sample(frac=1, random_state=SEED).reset_index(drop=True)
test_df  = pd.concat([test_out,  test_no]).sample(frac=1, random_state=SEED).reset_index(drop=True)
log.info(f"Train: {len(train_df)}  Test: {len(test_df)}")

# ─────────────────────────────────────────
# Tokenization
# ─────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
log.info("Tokenizing ...")

def encode(texts):
    return tokenizer(
        texts, truncation=True, max_length=MAX_LEN,
        padding="max_length", return_tensors="pt",
    )

train_enc    = encode(train_df["text"].tolist())
test_enc     = encode(test_df["text"].tolist())
train_labels = torch.tensor(train_df["label"].values)
test_labels  = torch.tensor(test_df["label"].values)

train_loader = DataLoader(
    TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], train_labels),
    batch_size=BATCH_SIZE, shuffle=True,
)
test_loader = DataLoader(
    TensorDataset(test_enc["input_ids"], test_enc["attention_mask"], test_labels),
    batch_size=64, shuffle=False,
)

# ─────────────────────────────────────────
# Model / optimizer / scheduler
# ─────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, torch_dtype=torch.float32,
).to(device)

optimizer   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
total_steps = len(train_loader) * EPOCHS
scheduler   = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=500, num_training_steps=total_steps,
)
# fp32 throughout — mixed precision causes numerical instability with DeBERTa-v3
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

# ─────────────────────────────────────────
# FGM adversarial training
# ─────────────────────────────────────────
class FGM:
    def __init__(self, model, epsilon=0.5):
        self.model   = model
        self.epsilon = epsilon
        self.backup  = {}

    def attack(self, emb_name="embeddings"):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0:
                    param.data.add_(self.epsilon * param.grad / norm)

    def restore(self, emb_name="embeddings"):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

fgm = FGM(model)

# ─────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────
epoch_logs    = []
best_f1       = 0.0
no_improve    = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss, steps = 0.0, 0
    for input_ids, attention_mask, labels in train_loader:
        input_ids      = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels         = labels.to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = criterion(outputs.logits, labels)
        loss.backward()
        # FGM: adversarial step
        fgm.attack()
        outputs_adv = model(input_ids=input_ids, attention_mask=attention_mask)
        loss_adv    = criterion(outputs_adv.logits, labels)
        loss_adv.backward()
        fgm.restore()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        steps      += 1
        if steps % 100 == 0:
            log.info(f"Epoch {epoch} step {steps}/{len(train_loader)} "
                     f"loss={total_loss/steps:.4f}")

    avg_loss = total_loss / steps

    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids      = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs   = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            preds   = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    f1_macro  = f1_score(all_labels, all_preds, average="macro")
    f1_outage = f1_score(all_labels, all_preds, average=None)[1]
    acc       = accuracy_score(all_labels, all_preds)

    result = {
        "epoch":     epoch,
        "loss":      round(avg_loss,  4),
        "f1_macro":  round(f1_macro,  4),
        "f1_outage": round(float(f1_outage), 4),
        "accuracy":  round(acc,       4),
    }
    epoch_logs.append(result)
    log.info(f"Epoch {epoch} eval: {result}")

    if f1_macro > best_f1:
        best_f1    = f1_macro
        no_improve = 0
        model.save_pretrained(CKPT_DIR + "/best")
        tokenizer.save_pretrained(CKPT_DIR + "/best")
        log.info(f"  -> best model saved (f1_macro={best_f1:.4f})")
    else:
        no_improve += 1
        log.info(f"  -> no improvement ({no_improve}/{EARLY_STOP})")
        if no_improve >= EARLY_STOP:
            log.info("Early stopping triggered.")
            break

log.info("Training complete")

# ─────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────
def save_training_curves(logs, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title, color in zip(
        axes,
        ["f1_macro", "f1_outage", "accuracy"],
        ["F1 Macro", "F1 Outage", "Accuracy"],
        ["steelblue", "tomato", "seagreen"],
    ):
        vals   = [e[key] for e in logs]
        epochs = range(1, len(vals) + 1)
        ax.plot(epochs, vals, marker="o", color=color, lw=2)
        ax.set_title(title); ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1);   ax.grid(True, alpha=0.3)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.4f}", (i + 1, v),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9)
    plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")


def save_confusion_matrix(labels, preds, path, title="Confusion Matrix"):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Outage", "Outage"],
                yticklabels=["Non-Outage", "Outage"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")


def save_roc_pr(labels, probs, path):
    fpr, tpr, _          = roc_curve(labels, probs)
    roc_auc              = auc(fpr, tpr)
    prec_arr, rec_arr, _ = precision_recall_curve(labels, probs)
    pr_auc               = auc(rec_arr, prec_arr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC={roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(rec_arr, prec_arr, color="tomato", lw=2, label=f"AUC={pr_auc:.4f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.suptitle("ROC & PR Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")
    return roc_auc, pr_auc


def save_threshold_sweep(labels, probs, path):
    thresholds = np.arange(0.05, 0.95, 0.01)
    f1s, precs, recs = [], [], []
    for t in thresholds:
        p_t = (probs >= t).astype(int)
        tp  = ((p_t == 1) & (labels == 1)).sum()
        fp  = ((p_t == 1) & (labels == 0)).sum()
        fn  = ((p_t == 0) & (labels == 1)).sum()
        p   = tp / (tp + fp) if (tp + fp) > 0 else 0
        r   = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1  = 2 * p * r / (p + r) if (p + r) > 0 else 0
        precs.append(p); recs.append(r); f1s.append(f1)

    best_idx = int(np.argmax(f1s))
    best_t   = thresholds[best_idx]
    fig, ax  = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, f1s,   color="tomato",    lw=2, label="F1 (Outage)")
    ax.plot(thresholds, precs, color="steelblue", lw=2, linestyle="--", label="Precision")
    ax.plot(thresholds, recs,  color="seagreen",  lw=2, linestyle="--", label="Recall")
    ax.axvline(best_t, color="gray", linestyle=":", lw=1.5,
               label=f"Best t={best_t:.2f}  F1={f1s[best_idx]:.4f}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Score")
    ax.set_title("Threshold Sweep — Outage Class", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}  best threshold={best_t:.2f}")
    return best_t, f1s[best_idx]

# ─────────────────────────────────────────
# Evaluation — in-domain test set
# ─────────────────────────────────────────
log.info("\n========== In-domain evaluation (data.csv) ==========")
save_training_curves(epoch_logs, f"{REPORT_DIR}/training_curves.png")
save_confusion_matrix(all_labels, all_preds,
                      f"{REPORT_DIR}/cm_data.png", "Confusion Matrix (data.csv test)")
roc_auc, pr_auc = save_roc_pr(all_labels, all_probs, f"{REPORT_DIR}/roc_pr_data.png")
best_t, best_f1_t = save_threshold_sweep(all_labels, all_probs,
                                         f"{REPORT_DIR}/threshold_sweep_data.png")

preds_best = (all_probs >= best_t).astype(int)
log.info("\n--- Threshold 0.5 ---")
log.info("\n" + classification_report(all_labels, all_preds,
          target_names=["Non-Outage", "Outage"], digits=4, zero_division=0))
log.info(f"\n--- Best threshold {best_t:.2f} ---")
log.info("\n" + classification_report(all_labels, preds_best,
          target_names=["Non-Outage", "Outage"], digits=4, zero_division=0))

# ─────────────────────────────────────────
# Evaluation — cross-domain (wa_tweets.csv)
# ─────────────────────────────────────────
log.info("\n========== Cross-domain evaluation (wa_tweets.csv) ==========")
df_wa = pd.read_csv(WA_CSV)[["text", "outage"]].dropna()
df_wa = df_wa[df_wa["outage"] != -1].copy()
df_wa = df_wa.rename(columns={"outage": "label"})
df_wa["label"] = df_wa["label"].astype(int)
log.info(f"WA samples: {len(df_wa)}  distribution: {df_wa['label'].value_counts().to_dict()}")

wa_enc    = encode(df_wa["text"].tolist())
wa_labels = torch.tensor(df_wa["label"].values)
wa_loader = DataLoader(
    TensorDataset(wa_enc["input_ids"], wa_enc["attention_mask"], wa_labels),
    batch_size=64, shuffle=False,
)

best_model = AutoModelForSequenceClassification.from_pretrained(
    CKPT_DIR + "/best", num_labels=2, torch_dtype=torch.float32,
).to(device)
best_model.eval()

wa_preds, wa_labels_list, wa_probs = [], [], []
with torch.no_grad():
    for input_ids, attention_mask, labels in wa_loader:
        input_ids      = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        outputs = best_model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
        preds   = outputs.logits.argmax(dim=-1).cpu().numpy()
        wa_probs.extend(probs)
        wa_preds.extend(preds)
        wa_labels_list.extend(labels.numpy())

wa_preds  = np.array(wa_preds)
wa_labels = np.array(wa_labels_list)
wa_probs  = np.array(wa_probs)

save_confusion_matrix(wa_labels, wa_preds,
                      f"{REPORT_DIR}/cm_wa.png", "Confusion Matrix (wa_tweets test)")
wa_roc_auc, wa_pr_auc = save_roc_pr(wa_labels, wa_probs, f"{REPORT_DIR}/roc_pr_wa.png")
wa_best_t, _ = save_threshold_sweep(wa_labels, wa_probs,
                                    f"{REPORT_DIR}/threshold_sweep_wa.png")

wa_preds_best = (wa_probs >= wa_best_t).astype(int)
log.info("\n--- WA threshold 0.5 ---")
log.info("\n" + classification_report(wa_labels, wa_preds,
          target_names=["Non-Outage", "Outage"], digits=4, zero_division=0))
log.info(f"\n--- WA best threshold {wa_best_t:.2f} ---")
log.info("\n" + classification_report(wa_labels, wa_preds_best,
          target_names=["Non-Outage", "Outage"], digits=4, zero_division=0))

# ─────────────────────────────────────────
# Save summary JSON
# ─────────────────────────────────────────
summary = {
    "model": MODEL_NAME,
    "best_epoch": int(np.argmax([e["f1_macro"] for e in epoch_logs])) + 1,
    "epoch_logs": epoch_logs,
    "data_test": {
        "roc_auc": float(roc_auc),
        "pr_auc":  float(pr_auc),
        "best_threshold": float(best_t),
        "report_default": classification_report(all_labels, all_preds,
                              output_dict=True, zero_division=0),
        "report_best":    classification_report(all_labels, preds_best,
                              output_dict=True, zero_division=0),
    },
    "wa_test": {
        "roc_auc": float(wa_roc_auc),
        "pr_auc":  float(wa_pr_auc),
        "best_threshold": float(wa_best_t),
        "report_default": classification_report(wa_labels, wa_preds,
                              output_dict=True, zero_division=0),
        "report_best":    classification_report(wa_labels, wa_preds_best,
                              output_dict=True, zero_division=0),
    },
}
with open(f"{REPORT_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

log.info(f"\nAll reports saved to {REPORT_DIR}/")
for fname in sorted(os.listdir(REPORT_DIR)):
    log.info(f"  {REPORT_DIR}/{fname}")
