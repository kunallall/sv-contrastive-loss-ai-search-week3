import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations

# Load saved vectors and labels
vectors = np.load("bert_vectors.npy")
labels = np.load("bert_labels.npy", allow_pickle=True)

unique_labels = sorted(set(labels))
label_pairs = list(combinations(unique_labels, 2))

fig, axes = plt.subplots(1, len(label_pairs), figsize=(18, 5))

for ax, (label_a, label_b) in zip(axes, label_pairs):
    vecs_a = vectors[labels == label_a]
    vecs_b = vectors[labels == label_b]

    # Cosine similarity between all pairs across the two classes
    cross_sim = cosine_similarity(vecs_a, vecs_b)
    sims = cross_sim.flatten()

    ax.hist(sims, bins=40, edgecolor="black", alpha=0.7)
    ax.set_title(f"{label_a} vs {label_b} (pairs={len(sims)})")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.axvline(np.mean(sims), color="red", linestyle="--", label=f"mean={np.mean(sims):.3f}")
    ax.legend()

plt.suptitle("Pairwise Cosine Similarity Across Classes (BERT Embeddings)", fontsize=14)
plt.tight_layout()
plt.savefig("cross_class_cosine_histograms.png", dpi=150)
plt.show()
print("Saved to cross_class_cosine_histograms.png")
