import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from itertools import combinations
import random
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# ============================================================
# 1. Load data
# ============================================================
rows = []
with open("llm-week-3-experiment.csv", "r") as f:
    f.readline()  # skip header
    for line in f:
        label, text = line.strip().split(",", 1)
        rows.append({"label": label, "text": text})
df = pd.DataFrame(rows)
print(f"Loaded {len(df)} rows with labels: {df['label'].unique().tolist()}")

label2id = {l: i for i, l in enumerate(sorted(df["label"].unique()))}
df["label_id"] = df["label"].map(label2id)

# ============================================================
# 2. Create contrastive pairs
# ============================================================
class ContrastivePairDataset(Dataset):
    """Generates positive (same class) and negative (different class) pairs."""
    def __init__(self, texts, labels, tokenizer, num_pairs=3000, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pairs = []

        indices_by_label = {}
        for i, l in enumerate(labels):
            indices_by_label.setdefault(l, []).append(i)

        unique_labels = list(indices_by_label.keys())

        # Positive pairs (label=1, same class)
        for _ in range(num_pairs // 2):
            l = random.choice(unique_labels)
            i, j = random.sample(indices_by_label[l], 2)
            self.pairs.append((texts[i], texts[j], 1.0))

        # Negative pairs (label=0, different class)
        for _ in range(num_pairs // 2):
            l1, l2 = random.sample(unique_labels, 2)
            i = random.choice(indices_by_label[l1])
            j = random.choice(indices_by_label[l2])
            self.pairs.append((texts[i], texts[j], 0.0))

        random.shuffle(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        t1, t2, label = self.pairs[idx]
        enc1 = self.tokenizer(t1, return_tensors="pt", truncation=True,
                              max_length=self.max_length, padding="max_length")
        enc2 = self.tokenizer(t2, return_tensors="pt", truncation=True,
                              max_length=self.max_length, padding="max_length")
        return {
            "input_ids_1": enc1["input_ids"].squeeze(0),
            "attention_mask_1": enc1["attention_mask"].squeeze(0),
            "input_ids_2": enc2["input_ids"].squeeze(0),
            "attention_mask_2": enc2["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float),
        }

# ============================================================
# 3. Contrastive loss (cosine-based)
# ============================================================
class ContrastiveLoss(nn.Module):
    """Contrastive loss: pulls same-class pairs together, pushes different-class apart."""
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, label):
        cos_sim = nn.functional.cosine_similarity(emb1, emb2)
        # label=1 → same class → maximize similarity (minimize 1-sim)
        # label=0 → diff class → push apart beyond margin
        loss = label * (1 - cos_sim) + (1 - label) * torch.clamp(cos_sim - self.margin, min=0)
        return loss.mean()

# ============================================================
# 4. Fine-tune BERT with contrastive loss
# ============================================================
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

dataset = ContrastivePairDataset(df["text"].tolist(), df["label_id"].tolist(),
                                  tokenizer, num_pairs=1500)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
criterion = ContrastiveLoss(margin=0.3)

model.train()
num_epochs = 3
print(f"\nFine-tuning BERT with contrastive loss ({num_epochs} epochs, {len(dataset)} pairs)...")

num_batches = len(dataloader)
for epoch in range(num_epochs):
    total_loss = 0
    for batch_idx, batch in enumerate(dataloader):
        out1 = model(input_ids=batch["input_ids_1"],
                     attention_mask=batch["attention_mask_1"])
        out2 = model(input_ids=batch["input_ids_2"],
                     attention_mask=batch["attention_mask_2"])
        emb1 = out1.last_hidden_state[:, 0, :]  # [CLS]
        emb2 = out2.last_hidden_state[:, 0, :]

        loss = criterion(emb1, emb2, batch["label"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (batch_idx + 1) % 10 == 0:
            print(f"  Epoch {epoch+1} - Batch {batch_idx+1}/{num_batches} - Loss: {loss.item():.4f}", flush=True)

    avg_loss = total_loss / num_batches
    print(f"  Epoch {epoch+1}/{num_epochs} - Avg Loss: {avg_loss:.4f}", flush=True)

# ============================================================
# 4b. Save the fine-tuned model
# ============================================================
model.save_pretrained("contrastive_bert_model")
tokenizer.save_pretrained("contrastive_bert_model")
print("Saved fine-tuned model to contrastive_bert_model/")

# ============================================================
# 5. Generate vectors with fine-tuned model
# ============================================================
model.eval()
print("\nGenerating contrastive BERT vectors...")
vectors = []
for i, row in df.iterrows():
    inputs = tokenizer(row["text"], return_tensors="pt", truncation=True,
                       max_length=128, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_emb = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    vectors.append(cls_emb)
    if (i + 1) % 50 == 0:
        print(f"  Processed {i + 1}/{len(df)} rows")

vectors = np.array(vectors)
labels = df["label"].values
print(f"Generated vectors with shape: {vectors.shape}")

np.save("contrastive_bert_vectors.npy", vectors)
np.save("contrastive_bert_labels.npy", labels)

# ============================================================
# 6. Within-class cosine similarity histograms
# ============================================================
unique_labels = sorted(set(labels))

fig, axes = plt.subplots(1, len(unique_labels), figsize=(18, 5))
for ax, label in zip(axes, unique_labels):
    mask = labels == label
    class_vectors = vectors[mask]
    sim_matrix = cosine_similarity(class_vectors)
    triu = np.triu_indices(len(class_vectors), k=1)
    sims = sim_matrix[triu]
    ax.hist(sims, bins=40, edgecolor="black", alpha=0.7)
    ax.set_title(f"{label} (n={len(class_vectors)}, pairs={len(sims)})")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.axvline(np.mean(sims), color="red", linestyle="--", label=f"mean={np.mean(sims):.3f}")
    ax.legend()

plt.suptitle("Within-Class Cosine Similarity (Contrastive BERT)", fontsize=14)
plt.tight_layout()
plt.savefig("contrastive_within_class_cosine.png", dpi=150)
print("Saved contrastive_within_class_cosine.png")

# ============================================================
# 7. Cross-class cosine similarity histograms
# ============================================================
label_pairs = list(combinations(unique_labels, 2))
fig, axes = plt.subplots(1, len(label_pairs), figsize=(18, 5))
for ax, (la, lb) in zip(axes, label_pairs):
    va = vectors[labels == la]
    vb = vectors[labels == lb]
    cross_sim = cosine_similarity(va, vb).flatten()
    ax.hist(cross_sim, bins=40, edgecolor="black", alpha=0.7)
    ax.set_title(f"{la} vs {lb} (pairs={len(cross_sim)})")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.axvline(np.mean(cross_sim), color="red", linestyle="--", label=f"mean={np.mean(cross_sim):.3f}")
    ax.legend()

plt.suptitle("Cross-Class Cosine Similarity (Contrastive BERT)", fontsize=14)
plt.tight_layout()
plt.savefig("contrastive_cross_class_cosine.png", dpi=150)
print("Saved contrastive_cross_class_cosine.png")

# ============================================================
# 8. PCA, t-SNE, UMAP
# ============================================================
colors = {"anthropology": "#1f77b4", "physics": "#ff7f0e", "politics": "#2ca02c"}

pca_result = PCA(n_components=2).fit_transform(vectors)
tsne_result = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(vectors)
umap_result = umap.UMAP(n_components=2, random_state=42).fit_transform(vectors)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (title, data) in zip(axes, [("PCA", pca_result), ("t-SNE", tsne_result), ("UMAP", umap_result)]):
    for label in unique_labels:
        mask = labels == label
        ax.scatter(data[mask, 0], data[mask, 1],
                   c=colors[label], label=label, alpha=0.7, s=30, edgecolors="w", linewidths=0.3)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend()

plt.suptitle("Contrastive BERT Embedding Visualizations by Label", fontsize=16)
plt.tight_layout()
plt.savefig("contrastive_embedding_visualizations.png", dpi=150)
print("Saved contrastive_embedding_visualizations.png")
print("\nDone!")
