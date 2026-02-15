import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# Load saved vectors and labels
vectors = np.load("bert_vectors.npy")
labels = np.load("bert_labels.npy", allow_pickle=True)

unique_labels = sorted(set(labels))

fig, axes = plt.subplots(1, len(unique_labels), figsize=(18, 5))

for ax, label in zip(axes, unique_labels):
    # Get vectors for this label
    mask = labels == label
    class_vectors = vectors[mask]

    # Compute pairwise cosine similarity
    sim_matrix = cosine_similarity(class_vectors)

    # Extract upper triangle (exclude diagonal = self-similarity of 1.0)
    triu_indices = np.triu_indices(len(class_vectors), k=1)
    pairwise_sims = sim_matrix[triu_indices]

    ax.hist(pairwise_sims, bins=40, edgecolor="black", alpha=0.7)
    ax.set_title(f"{label} (n={len(class_vectors)}, pairs={len(pairwise_sims)})")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.axvline(np.mean(pairwise_sims), color="red", linestyle="--", label=f"mean={np.mean(pairwise_sims):.3f}")
    ax.legend()

plt.suptitle("Pairwise Cosine Similarity Within Each Label (BERT Embeddings)", fontsize=14)
plt.tight_layout()
plt.savefig("cosine_similarity_histograms.png", dpi=150)
plt.show()
print("Saved to cosine_similarity_histograms.png")
