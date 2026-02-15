import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# Load saved vectors and labels
vectors = np.load("bert_vectors.npy")
labels = np.load("bert_labels.npy", allow_pickle=True)

unique_labels = sorted(set(labels))
colors = {"anthropology": "#1f77b4", "physics": "#ff7f0e", "politics": "#2ca02c"}

# --- PCA ---
pca = PCA(n_components=2)
pca_result = pca.fit_transform(vectors)

# --- t-SNE ---
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
tsne_result = tsne.fit_transform(vectors)

# --- UMAP ---
umap_reducer = umap.UMAP(n_components=2, random_state=42)
umap_result = umap_reducer.fit_transform(vectors)

# --- Plot all three ---
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
results = [("PCA", pca_result), ("t-SNE", tsne_result), ("UMAP", umap_result)]

for ax, (title, data) in zip(axes, results):
    for label in unique_labels:
        mask = labels == label
        ax.scatter(data[mask, 0], data[mask, 1],
                   c=colors[label], label=label, alpha=0.7, s=30, edgecolors="w", linewidths=0.3)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend()

plt.suptitle("BERT Embedding Visualizations by Label", fontsize=16)
plt.tight_layout()
plt.savefig("embedding_visualizations.png", dpi=150)
plt.show()
print("Saved to embedding_visualizations.png")
