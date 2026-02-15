import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load data
rows = []
with open("llm-week-3-experiment.csv", "r") as f:
    f.readline()
    for line in f:
        label, text = line.strip().split(",", 1)
        rows.append({"label": label, "text": text})
df = pd.DataFrame(rows)

vanilla_vectors = np.load("bert_vectors.npy")
contrastive_vectors = np.load("contrastive_bert_vectors.npy")

K = 5

def find_knn(vectors, k=5):
    """For each text, find k nearest neighbors by cosine similarity."""
    sim_matrix = cosine_similarity(vectors)
    results = []
    for i in range(len(vectors)):
        # Zero out self-similarity
        sims = sim_matrix[i].copy()
        sims[i] = -1
        top_k = np.argsort(sims)[-k:][::-1]
        results.append([(idx, sims[idx]) for idx in top_k])
    return results

print("Computing 5-NN for Vanilla BERT...")
vanilla_knn = find_knn(vanilla_vectors, K)

print("Computing 5-NN for Contrastive BERT...")
contrastive_knn = find_knn(contrastive_vectors, K)

# Build output rows
output_rows = []
for i in range(len(df)):
    for rank in range(K):
        v_idx, v_sim = vanilla_knn[i][rank]
        c_idx, c_sim = contrastive_knn[i][rank]
        output_rows.append({
            "query_idx": i,
            "query_label": df.iloc[i]["label"],
            "query_text": df.iloc[i]["text"],
            "neighbor_rank": rank + 1,
            "vanilla_neighbor_idx": v_idx,
            "vanilla_neighbor_label": df.iloc[v_idx]["label"],
            "vanilla_neighbor_text": df.iloc[v_idx]["text"],
            "vanilla_cosine_sim": round(v_sim, 4),
            "contrastive_neighbor_idx": c_idx,
            "contrastive_neighbor_label": df.iloc[c_idx]["label"],
            "contrastive_neighbor_text": df.iloc[c_idx]["text"],
            "contrastive_cosine_sim": round(c_sim, 4),
        })

out_df = pd.DataFrame(output_rows)
out_df.to_csv("nearest_neighbors.csv", index=False)
print(f"Saved nearest_neighbors.csv ({len(out_df)} rows)")

# Print accuracy: how often are neighbors from the same class?
print("\n=== Neighbor Label Match Accuracy (same class as query) ===")
for model, knn in [("Vanilla BERT", vanilla_knn), ("Contrastive BERT", contrastive_knn)]:
    correct = 0
    total = 0
    for i in range(len(df)):
        query_label = df.iloc[i]["label"]
        for idx, sim in knn[i]:
            if df.iloc[idx]["label"] == query_label:
                correct += 1
            total += 1
    print(f"  {model}: {correct}/{total} = {correct/total:.1%}")

# Print a few examples
print("\n=== Sample: First 3 texts with their 5-NN ===")
for i in range(3):
    print(f"\n--- Query {i}: [{df.iloc[i]['label']}] {df.iloc[i]['text'][:80]}...")
    print(f"  {'Rank':<5} {'Vanilla BERT':<60} {'Contrastive BERT':<60}")
    print(f"  {'':5} {'Label':<14} {'Sim':>6}  {'Text':<38} {'Label':<14} {'Sim':>6}  {'Text':<38}")
    for rank in range(K):
        v_idx, v_sim = vanilla_knn[i][rank]
        c_idx, c_sim = contrastive_knn[i][rank]
        v_text = df.iloc[v_idx]["text"][:35]
        c_text = df.iloc[c_idx]["text"][:35]
        print(f"  {rank+1:<5} {df.iloc[v_idx]['label']:<14} {v_sim:.4f}  {v_text:<38} {df.iloc[c_idx]['label']:<14} {c_sim:.4f}  {c_text:<38}")
