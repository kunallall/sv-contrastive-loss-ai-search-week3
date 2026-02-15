import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations

# Load data
vanilla_vectors = np.load("bert_vectors.npy")
contrastive_vectors = np.load("contrastive_bert_vectors.npy")
labels = np.load("bert_labels.npy", allow_pickle=True)

unique_labels = sorted(set(labels))
label_pairs = list(combinations(unique_labels, 2))

# ============================================================
# Within-class comparison: Vanilla vs Contrastive side by side
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

for ax, label in zip(axes, unique_labels):
    mask = labels == label

    # Vanilla
    v_sim = cosine_similarity(vanilla_vectors[mask])
    v_triu = v_sim[np.triu_indices(mask.sum(), k=1)]

    # Contrastive
    c_sim = cosine_similarity(contrastive_vectors[mask])
    c_triu = c_sim[np.triu_indices(mask.sum(), k=1)]

    ax.hist(v_triu, bins=40, alpha=0.6, edgecolor="black", linewidth=0.5,
            label=f"Vanilla (mean={np.mean(v_triu):.3f})", color="#1f77b4")
    ax.hist(c_triu, bins=40, alpha=0.6, edgecolor="black", linewidth=0.5,
            label=f"Contrastive (mean={np.mean(c_triu):.3f})", color="#ff7f0e")
    ax.set_title(f"{label}", fontsize=13)
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.suptitle("Within-Class Cosine Similarity: Vanilla BERT vs Contrastive BERT", fontsize=15)
plt.tight_layout()
plt.savefig("comparison_within_class.png", dpi=150)
print("Saved comparison_within_class.png")

# ============================================================
# Cross-class comparison: Vanilla vs Contrastive side by side
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

for ax, (la, lb) in zip(axes, label_pairs):
    va_v = vanilla_vectors[labels == la]
    vb_v = vanilla_vectors[labels == lb]
    v_sims = cosine_similarity(va_v, vb_v).flatten()

    va_c = contrastive_vectors[labels == la]
    vb_c = contrastive_vectors[labels == lb]
    c_sims = cosine_similarity(va_c, vb_c).flatten()

    ax.hist(v_sims, bins=40, alpha=0.6, edgecolor="black", linewidth=0.5,
            label=f"Vanilla (mean={np.mean(v_sims):.3f})", color="#1f77b4")
    ax.hist(c_sims, bins=40, alpha=0.6, edgecolor="black", linewidth=0.5,
            label=f"Contrastive (mean={np.mean(c_sims):.3f})", color="#ff7f0e")
    ax.set_title(f"{la} vs {lb}", fontsize=13)
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.suptitle("Cross-Class Cosine Similarity: Vanilla BERT vs Contrastive BERT", fontsize=15)
plt.tight_layout()
plt.savefig("comparison_cross_class.png", dpi=150)
print("Saved comparison_cross_class.png")
