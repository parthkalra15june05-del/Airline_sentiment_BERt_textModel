import os
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on Windows
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_NAME  = "bert-base-uncased"
NUM_PROC    = 1        # must be 1 on Windows
BATCH_SIZE  = 16
EPOCHS      = 3
MAX_LEN     = 128
TEST_SIZE   = 0.15
SEED        = 42
PLOTS_DIR   = "./plots"


# ═══════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ═══════════════════════════════════════════════════════════════════

def save(fig, name):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 1. Class distribution bar chart ──────────────────────────────
def plot_class_distribution(df):
    counts = df["airline_sentiment"].value_counts()
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
                f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sentiment"); ax.set_ylabel("Count")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "01_class_distribution.png")


# ── 2. Tweet length distribution ─────────────────────────────────
def plot_text_length(df):
    df = df.copy()
    df["length"] = df["text"].str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    palette = {"negative": "#e74c3c", "neutral": "#95a5a6", "positive": "#2ecc71"}

    # Histogram
    for sentiment, grp in df.groupby("airline_sentiment"):
        axes[0].hist(grp["length"], bins=30, alpha=0.6,
                     label=sentiment, color=palette[sentiment])
    axes[0].set_title("Tweet Length Distribution (words)")
    axes[0].set_xlabel("Word count"); axes[0].set_ylabel("Frequency")
    axes[0].legend(); axes[0].spines[["top", "right"]].set_visible(False)

    # Box plot
    order = ["negative", "neutral", "positive"]
    data_by_class = [df[df["airline_sentiment"] == s]["length"].values for s in order]
    bp = axes[1].boxplot(data_by_class, tick_labels=order, patch_artist=True, notch=True)
    for patch, color in zip(bp["boxes"], [palette[s] for s in order]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    axes[1].set_title("Tweet Length by Sentiment")
    axes[1].set_ylabel("Word count")
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Tweet Length Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "02_tweet_length_distribution.png")


# ── 3. Training & eval loss curves ───────────────────────────────
def plot_loss_curves(log_history):
    train_steps, train_loss = [], []
    eval_epochs, eval_loss  = [], []

    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            train_steps.append(entry["step"])
            train_loss.append(entry["loss"])
        if "eval_loss" in entry:
            eval_epochs.append(entry.get("epoch", len(eval_epochs) + 1))
            eval_loss.append(entry["eval_loss"])

    fig, ax = plt.subplots(figsize=(9, 4))
    if train_steps:
        ax.plot(train_steps, train_loss, color="#3498db", alpha=0.8,
                linewidth=1.5, label="Train loss")
    if eval_loss:
        # map eval epochs → approximate steps for dual-axis clarity
        ax.plot(eval_epochs, eval_loss, "o--", color="#e74c3c",
                linewidth=2, markersize=6, label="Eval loss (per epoch)")
    ax.set_title("Training & Evaluation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Step / Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "03_loss_curves.png")


# ── 4. Accuracy / F1 / Precision / Recall per epoch ──────────────
def plot_metric_curves(log_history):
    records = [e for e in log_history if "eval_accuracy" in e]
    if not records:
        return
    epochs     = [r["epoch"] for r in records]
    metrics    = {
        "Accuracy":  [r["eval_accuracy"]  for r in records],
        "F1":        [r["eval_f1"]        for r in records],
        "Precision": [r["eval_precision"] for r in records],
        "Recall":    [r["eval_recall"]    for r in records],
    }
    colors = ["#2ecc71", "#3498db", "#9b59b6", "#e67e22"]

    fig, ax = plt.subplots(figsize=(9, 4))
    for (name, vals), color in zip(metrics.items(), colors):
        ax.plot(epochs, vals, "o-", label=name, color=color, linewidth=2, markersize=6)
        for x, y in zip(epochs, vals):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5, color=color)
    ax.set_ylim(0, 1.05)
    ax.set_title("Evaluation Metrics per Epoch", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_xticks(epochs)
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "04_metric_curves.png")


# ── 5. Confusion matrix heatmap ───────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2%"],
        ["Confusion Matrix (counts)", "Confusion Matrix (row-normalised)"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, linecolor="white",
            cbar_kws={"shrink": 0.8}, ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    save(fig, "05_confusion_matrix.png")


# ── 6. Per-class metrics bar chart ───────────────────────────────
def plot_per_class_metrics(y_true, y_pred, class_names):
    report = classification_report(y_true, y_pred,
                                   target_names=class_names, output_dict=True)
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(class_names))
    width = 0.25
    colors = ["#3498db", "#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [report[cls][metric] for cls in class_names]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=color, alpha=0.85, edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names)
    ax.set_ylim(0, 1.12)
    ax.set_title("Per-Class Precision / Recall / F1", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score"); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "06_per_class_metrics.png")


# ── 7. ROC curves (one-vs-rest) ───────────────────────────────────
def plot_roc_curves(y_true, y_prob, class_names):
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (cls, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{cls}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "07_roc_curves.png")


# ── 8. Prediction confidence distribution ────────────────────────
def plot_confidence_distribution(y_prob, y_pred, y_true, class_names):
    confidence = y_prob.max(axis=1)
    correct    = (y_pred == y_true)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Overall confidence histogram
    axes[0].hist(confidence[correct],  bins=30, alpha=0.7, color="#2ecc71", label="Correct")
    axes[0].hist(confidence[~correct], bins=30, alpha=0.7, color="#e74c3c", label="Wrong")
    axes[0].set_title("Prediction Confidence (correct vs wrong)")
    axes[0].set_xlabel("Max softmax probability"); axes[0].set_ylabel("Count")
    axes[0].legend(); axes[0].spines[["top", "right"]].set_visible(False)

    # Per-class confidence violin
    data_per_class = [confidence[y_pred == i] for i in range(len(class_names))]
    parts = axes[1].violinplot(data_per_class, showmedians=True)
    colors_v = ["#e74c3c", "#95a5a6", "#2ecc71"]
    for pc, color in zip(parts["bodies"], colors_v):
        pc.set_facecolor(color); pc.set_alpha(0.7)
    axes[1].set_xticks(range(1, len(class_names) + 1))
    axes[1].set_xticklabels(class_names)
    axes[1].set_title("Confidence Distribution per Predicted Class")
    axes[1].set_ylabel("Confidence"); axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Prediction Confidence Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "08_confidence_distribution.png")


# ── 9. Error analysis — misclassification heatmap ────────────────
def plot_error_heatmap(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    np.fill_diagonal(cm, 0)   # zero-out correct predictions → errors only

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="white", ax=ax)
    ax.set_title("Misclassification Heatmap\n(diagonal zeroed)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted → wrong class"); ax.set_ylabel("True class")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    save(fig, "09_error_heatmap.png")


# ── 10. Summary radar / spider chart ─────────────────────────────
def plot_radar(y_true, y_pred, class_names):
    report = classification_report(y_true, y_pred,
                                   target_names=class_names, output_dict=True)
    metric_names = ["precision", "recall", "f1-score"]
    angles = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]
    for cls, color in zip(class_names, colors):
        vals = [report[cls][m] for m in metric_names] + [report[cls][metric_names[0]]]
        ax.plot(angles, vals, "o-", linewidth=2, color=color, label=cls)
        ax.fill(angles, vals, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.capitalize() for m in metric_names], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("Per-Class Metrics Radar", fontsize=13, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15))
    fig.tight_layout()
    save(fig, "10_radar_chart.png")


# ── 11. Training loss smoothed + LR schedule ─────────────────────
def plot_training_dynamics(log_history):
    train_entries = [e for e in log_history if "loss" in e and "eval_loss" not in e]
    if not train_entries:
        return
    steps = [e["step"] for e in train_entries]
    loss  = [e["loss"] for e in train_entries]
    lrs   = [e.get("learning_rate", np.nan) for e in train_entries]

    # Smooth loss with rolling mean
    window = max(1, len(loss) // 10)
    smoothed = pd.Series(loss).rolling(window, min_periods=1, center=True).mean().values

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(steps, loss, color="#aed6f1", linewidth=1, alpha=0.5, label="Raw loss")
    ax1.plot(steps, smoothed, color="#2980b9", linewidth=2.5, label="Smoothed loss")
    ax1.set_xlabel("Step"); ax1.set_ylabel("Loss", color="#2980b9")
    ax1.tick_params(axis="y", labelcolor="#2980b9")
    ax1.spines[["top", "right"]].set_visible(False)

    if any(not np.isnan(lr) for lr in lrs):
        ax2 = ax1.twinx()
        ax2.plot(steps, lrs, color="#e67e22", linewidth=1.5,
                 linestyle="--", alpha=0.8, label="Learning rate")
        ax2.set_ylabel("Learning rate", color="#e67e22")
        ax2.tick_params(axis="y", labelcolor="#e67e22")
        ax2.spines["top"].set_visible(False)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax1.legend(loc="upper right")

    ax1.set_title("Training Dynamics: Loss & Learning Rate", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "11_training_dynamics.png")


# ── 12. Final metrics summary bar ────────────────────────────────
def plot_summary_bar(final_results):
    keys   = ["eval_accuracy", "eval_f1", "eval_precision", "eval_recall"]
    labels = ["Accuracy", "F1", "Precision", "Recall"]
    values = [final_results.get(k, 0) for k in keys]
    colors = ["#2ecc71", "#3498db", "#9b59b6", "#e67e22"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.45)
    for bar, val in zip(bars, values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.set_title("Final Evaluation Summary", fontsize=13, fontweight="bold")
    ax.set_xlabel("Score")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "12_final_summary.png")


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    # ── 1. Load & validate ─────────────────────────────────────────
    df = pd.read_csv("Tweets.csv")
    missing = {"text", "airline_sentiment"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df.dropna(subset=["text", "airline_sentiment"]).reset_index(drop=True)
    print(f"Dataset size after cleaning: {len(df)}")
    print(f"Label distribution:\n{df['airline_sentiment'].value_counts()}\n")

    # ── EDA plots (before training) ────────────────────────────────
    print("Generating EDA plots...")
    plot_class_distribution(df)
    plot_text_length(df)

    # ── 2. Encode labels ───────────────────────────────────────────
    label_encoder = LabelEncoder()
    df["label"]   = label_encoder.fit_transform(df["airline_sentiment"])
    num_labels    = len(label_encoder.classes_)
    class_names   = list(label_encoder.classes_)
    print(f"Classes: {class_names}\n")

    # ── 3. Train / eval split ──────────────────────────────────────
    train_df, eval_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df["label"]
    )
    train_df = train_df.reset_index(drop=True)
    eval_df  = eval_df.reset_index(drop=True)
    print(f"Train: {len(train_df)} | Eval: {len(eval_df)}\n")

    # ── 4. HuggingFace datasets ────────────────────────────────────
    train_hf = Dataset.from_pandas(train_df[["text", "label"]])
    eval_hf  = Dataset.from_pandas(eval_df[["text", "label"]])

    # ── 5. Tokenise ────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    train_hf = train_hf.map(tokenize, batched=True, num_proc=NUM_PROC)
    eval_hf  = eval_hf.map(tokenize,  batched=True, num_proc=NUM_PROC)

    cols = ["input_ids", "attention_mask", "label"]
    train_hf.set_format(type="torch", columns=cols)
    eval_hf.set_format(type="torch",  columns=cols)

    # ── 6. Model ───────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    )

    # ── 7. Weighted loss ───────────────────────────────────────────
    class_counts  = np.bincount(train_df["label"])
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float32)
    class_weights = class_weights / class_weights.sum()

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels  = inputs.pop("labels")
            outputs = model(**inputs)
            logits  = outputs.logits
            loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
            loss    = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

    # ── 8. Training args ───────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=0,
    )

    # ── 9. Metrics ─────────────────────────────────────────────────
    def compute_metrics(pred):
        labels = pred.label_ids
        preds  = pred.predictions.argmax(-1)
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )
        acc = accuracy_score(labels, preds)
        return {"accuracy": acc, "f1": f1, "precision": p, "recall": r}

    # ── 10. Trainer ────────────────────────────────────────────────
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=eval_hf,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # ── 11. Train ──────────────────────────────────────────────────
    trainer.train()
    log_history = trainer.state.log_history

    # ── 12. Training-curve plots ───────────────────────────────────
    print("\nGenerating training-curve plots...")
    plot_loss_curves(log_history)
    plot_metric_curves(log_history)
    plot_training_dynamics(log_history)

    # ── 13. Final evaluation ───────────────────────────────────────
    final_results = trainer.evaluate()
    print("\n=== Final Evaluation ===")
    for k, v in final_results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # ── 14. Get predictions + probabilities for post-eval plots ────
    raw_preds   = trainer.predict(eval_hf)
    logits      = raw_preds.predictions                    # (N, num_labels)
    y_prob      = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    y_pred      = y_prob.argmax(axis=1)
    y_true      = np.array(eval_df["label"])

    # ── 15. Post-training visualisations ──────────────────────────
    print("\nGenerating post-training plots...")
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_per_class_metrics(y_true, y_pred, class_names)
    plot_roc_curves(y_true, y_prob, class_names)
    plot_confidence_distribution(y_prob, y_pred, y_true, class_names)
    plot_error_heatmap(y_true, y_pred, class_names)
    plot_radar(y_true, y_pred, class_names)
    plot_summary_bar(final_results)

    print(f"\nAll plots saved to {PLOTS_DIR}/")

    # ── 16. Save model ─────────────────────────────────────────────
    os.makedirs("./sentiment_model", exist_ok=True)
    trainer.save_model("./sentiment_model")
    tokenizer.save_pretrained("./sentiment_model")
    joblib.dump(label_encoder, "./sentiment_model/label_encoder.pkl")
    print("Model, tokenizer, and label encoder saved to ./sentiment_model/")


if __name__ == "__main__":
    main()