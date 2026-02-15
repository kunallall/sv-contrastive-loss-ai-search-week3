# Contrastive BERT AI Search

A project demonstrating how contrastive loss fine-tuning improves BERT embeddings for semantic search. Includes a side-by-side comparison UI showing raw text search vs AI vector search.

## Dataset

`llm-week-3-experiment.csv` — 299 text documents across 3 categories:
- **Physics** (103 docs)
- **Anthropology** (102 docs)
- **Politics** (93 docs)

## Project Structure

```
├── llm-week-3-experiment.csv         # Source dataset
├── bert_vectorizer.py                # Generate vanilla BERT embeddings
├── bert_contrastive.py               # Fine-tune BERT with contrastive loss
├── cosine_similarity_histograms.py   # Within-class cosine similarity histograms
├── cross_class_cosine_histograms.py  # Cross-class cosine similarity histograms
├── comparison_histograms.py          # Vanilla vs contrastive overlaid histograms
├── embedding_visualizations.py       # PCA, t-SNE, UMAP visualizations
├── nearest_neighbors.py              # 5-NN analysis for vanilla and contrastive
├── save_contrastive_csv.py           # Export contrastive vectors to CSV
├── app.py                            # NiceGUI comparison UI
├── ai_search.csv                     # Contrastive embeddings (unnormalized)
├── ai_search_normalized.csv          # Contrastive embeddings (L2 normalized)
├── pyproject.toml                    # Project dependencies
└── README.md
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# Create virtual environment and install dependencies
uv venv
uv sync
```

## Usage

### Step 1: Generate vanilla BERT embeddings

```bash
uv run python bert_vectorizer.py
```

Outputs: `bert_vectors.csv`, `bert_vectors.npy`, `bert_labels.npy`

### Step 2: Fine-tune BERT with contrastive loss

```bash
uv run python bert_contrastive.py
```

This will:
- Create 1500 contrastive pairs (positive = same class, negative = different class)
- Fine-tune BERT for 3 epochs
- Save the fine-tuned model to `contrastive_bert_model/`
- Generate contrastive embeddings (`contrastive_bert_vectors.npy`)
- Output within-class, cross-class cosine similarity histograms
- Output PCA, t-SNE, UMAP visualizations

### Step 3: Generate search CSVs

```bash
uv run python save_contrastive_csv.py

# Add ID column
uv run python -c "
import pandas as pd
df = pd.read_csv('contrastive_bert_vectors.csv')
df.insert(0, 'id', range(1, len(df) + 1))
df.to_csv('ai_search.csv', index=False)
"

# Create normalized version
uv run python -c "
import pandas as pd, numpy as np
df = pd.read_csv('ai_search.csv')
dim_cols = [c for c in df.columns if c.startswith('dim_')]
vectors = df[dim_cols].values
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
df[dim_cols] = vectors / norms
df.to_csv('ai_search_normalized.csv', index=False)
"
```

### Step 4: Run additional analysis (optional)

```bash
# Within-class cosine similarity histograms (vanilla BERT)
uv run python cosine_similarity_histograms.py

# Cross-class cosine similarity histograms (vanilla BERT)
uv run python cross_class_cosine_histograms.py

# Vanilla vs contrastive comparison histograms
uv run python comparison_histograms.py

# PCA, t-SNE, UMAP (vanilla BERT)
uv run python embedding_visualizations.py

# 5 nearest neighbors analysis
uv run python nearest_neighbors.py
```

### Step 5: Launch the search UI

```bash
uv run python app.py
```

Open http://localhost:8080 in your browser.

The UI shows a side-by-side comparison:
- **Left panel — Raw Text Search**: Exact keyword matching
- **Right panel — AI Vector Search**: Semantic similarity using fine-tuned contrastive BERT

Try queries like:
- `gravity` — raw text finds exact matches; AI search also finds spacetime, relativity docs
- `tribal customs` — raw text may find nothing; AI search finds related anthropology docs
- `voting` — raw text is limited; AI search surfaces election/democracy/governance docs

## How It Works

### Contrastive Loss

The contrastive loss reshapes BERT's embedding space so that:
- **Same-class pairs** are pulled closer together (high cosine similarity)
- **Different-class pairs** are pushed further apart (low cosine similarity)

```
L = y * (1 - cos_sim) + (1 - y) * max(cos_sim - margin, 0)
```

### Results

| Metric | Vanilla BERT | Contrastive BERT |
|--------|-------------|-----------------|
| Within-class similarity (mean) | 0.78–0.81 | 0.998–0.999 |
| Cross-class similarity (mean) | 0.73–0.75 | 0.17–0.20 |
| 5-NN label accuracy | 94.1% | 100.0% |

### Visualizations

The project generates:
- **Within-class cosine similarity histograms** — shows how tight each class cluster is
- **Cross-class cosine similarity histograms** — shows separation between classes
- **Comparison histograms** — vanilla vs contrastive overlaid
- **PCA, t-SNE, UMAP** — 2D projections of the embedding space

## Dependencies

- `transformers` — BERT model and tokenizer
- `torch` — PyTorch for model training
- `scikit-learn` — cosine similarity, PCA, t-SNE
- `umap-learn` — UMAP dimensionality reduction
- `matplotlib` — plotting
- `pandas`, `numpy` — data handling
- `nicegui` — web UI
