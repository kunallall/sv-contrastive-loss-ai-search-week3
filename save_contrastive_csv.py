import numpy as np
import pandas as pd

vectors = np.load("contrastive_bert_vectors.npy")
labels = np.load("contrastive_bert_labels.npy", allow_pickle=True)

rows = []
with open("llm-week-3-experiment.csv", "r") as f:
    f.readline()
    for line in f:
        _, text = line.strip().split(",", 1)
        rows.append(text)

output_df = pd.DataFrame(vectors, columns=[f"dim_{i}" for i in range(vectors.shape[1])])
output_df.insert(0, "label", labels)
output_df.insert(1, "text", rows)
output_df.to_csv("contrastive_bert_vectors.csv", index=False)
print(f"Saved contrastive_bert_vectors.csv — shape: {output_df.shape}")
