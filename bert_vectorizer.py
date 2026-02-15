import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertModel

# Load the CSV - text column may contain commas, so split on first comma only
rows = []
with open("llm-week-3-experiment.csv", "r") as f:
    header = f.readline().strip()
    for line in f:
        label, text = line.strip().split(",", 1)
        rows.append({"label": label, "text": text})
df = pd.DataFrame(rows)
print(f"Loaded {len(df)} rows with labels: {df['label'].unique().tolist()}")

# Load pre-trained BERT model and tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")
model.eval()

def get_bert_vector(text: str) -> np.ndarray:
    """Get the [CLS] token embedding from BERT as the sentence vector."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    # Use the [CLS] token representation (first token) as sentence embedding
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return cls_embedding

# Generate vectors for each row
print("Generating BERT vectors...")
vectors = []
for i, row in df.iterrows():
    vec = get_bert_vector(row["text"])
    vectors.append(vec)
    if (i + 1) % 50 == 0:
        print(f"  Processed {i + 1}/{len(df)} rows")

vectors = np.array(vectors)
print(f"Generated vectors with shape: {vectors.shape}")

# Save vectors alongside labels
output_df = pd.DataFrame(vectors, columns=[f"dim_{i}" for i in range(vectors.shape[1])])
output_df.insert(0, "label", df["label"].values)
output_df.insert(1, "text", df["text"].values)
output_df.to_csv("bert_vectors.csv", index=False)
print(f"Saved vectors to bert_vectors.csv")

# Also save as numpy for easier downstream use
np.save("bert_vectors.npy", vectors)
np.save("bert_labels.npy", df["label"].values)
print("Saved bert_vectors.npy and bert_labels.npy")
