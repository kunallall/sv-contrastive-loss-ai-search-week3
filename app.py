import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from nicegui import ui

# Load data with normalized embeddings
df = pd.read_csv("ai_search_normalized.csv")
dim_cols = [c for c in df.columns if c.startswith("dim_")]
vectors = df[dim_cols].values

# Load the fine-tuned contrastive BERT model
tokenizer = BertTokenizer.from_pretrained("contrastive_bert_model")
model = BertModel.from_pretrained("contrastive_bert_model")
model.eval()
print("Loaded fine-tuned contrastive BERT model")


# --- Raw text search ---
def raw_text_search(query: str, top_k: int = 10):
    query_lower = query.lower()
    results = []
    for _, row in df.iterrows():
        if query_lower in row["text"].lower():
            results.append({
                "id": int(row["id"]),
                "label": row["label"],
                "text": row["text"],
            })
            if len(results) >= top_k:
                break
    return results


# --- AI vector search ---
def encode_query(text: str) -> np.ndarray:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    vec = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    vec = vec / np.linalg.norm(vec)
    return vec


def ai_search(query: str, top_k: int = 5):
    query_vec = encode_query(query)
    scores = vectors @ query_vec
    top_indices = np.argsort(scores)[-top_k:][::-1]
    results = []
    for idx in top_indices:
        results.append({
            "id": int(df.iloc[idx]["id"]),
            "label": df.iloc[idx]["label"],
            "text": df.iloc[idx]["text"],
            "score": round(float(scores[idx]), 4),
        })
    return results


# --- UI ---
@ui.page("/")
def home():
    ui.page_title("Search Comparison")

    with ui.column().classes("w-full max-w-6xl mx-auto p-8"):
        ui.label("Search Comparison Demo").classes("text-3xl font-bold mb-2")
        ui.label("Type a query to compare raw text search vs AI vector search side by side").classes("text-gray-500 mb-6")

        with ui.row().classes("w-full gap-2 mb-6"):
            search_input = ui.input(placeholder="Enter your search query...").classes("flex-grow")
            search_btn = ui.button("Search").props("color=primary")

        with ui.row().classes("w-full gap-6 items-start"):
            # Left panel - Raw Text Search
            with ui.column().classes("flex-1"):
                ui.label("Raw Text Search").classes("text-xl font-bold mb-2 text-blue-700")
                ui.label("Exact keyword matching — only finds documents containing your exact words").classes("text-xs text-gray-400 mb-3")
                raw_results = ui.column().classes("w-full")

            ui.separator().props("vertical")

            # Right panel - AI Vector Search
            with ui.column().classes("flex-1"):
                ui.label("AI Vector Search").classes("text-xl font-bold mb-2 text-orange-700")
                ui.label("Semantic similarity — finds conceptually related documents using contrastive BERT").classes("text-xs text-gray-400 mb-3")
                ai_results = ui.column().classes("w-full")

        def on_search():
            query = search_input.value.strip()
            if not query:
                return

            raw_hits = raw_text_search(query)
            ai_hits = ai_search(query)

            raw_results.clear()
            ai_results.clear()

            with raw_results:
                if not raw_hits:
                    ui.label("No results found.").classes("text-gray-400 italic")
                else:
                    ui.label(f"{len(raw_hits)} result(s)").classes("text-sm text-gray-500 mb-2")
                    for hit in raw_hits:
                        with ui.card().classes("w-full mb-2"):
                            with ui.row().classes("items-center gap-3"):
                                ui.badge(f"ID: {hit['id']}").props("color=primary")
                                ui.badge(hit["label"]).props("outline color=dark")
                            ui.label(hit["text"]).classes("mt-1 text-sm")

            with ai_results:
                for hit in ai_hits:
                    with ui.card().classes("w-full mb-2"):
                        with ui.row().classes("items-center gap-3"):
                            ui.badge(f"ID: {hit['id']}").props("color=primary")
                            ui.badge(hit["label"]).props("outline color=dark")
                            ui.badge(f"Score: {hit['score']}").props("color=positive")
                        ui.label(hit["text"]).classes("mt-1 text-sm")

        search_input.on("keydown.enter", on_search)
        search_btn.on_click(on_search)


ui.run(port=8080)
