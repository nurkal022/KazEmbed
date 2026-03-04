"""
Ablation Study: Analyze contribution of each training stage
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
import random

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def evaluate_retrieval(model, is_e5, kazqad_test, corpus_texts, n_queries=50):
    """Evaluate retrieval performance"""
    hits_1, mrr = 0, 0
    
    for i in range(min(n_queries, len(kazqad_test))):
        sample = kazqad_test[i]
        question = sample["question"]
        correct_context = sample["context"]
        
        candidates = [correct_context] + list(random.sample(corpus_texts, 99))
        
        if is_e5:
            q_emb = model.encode("query: " + question)
            cand_embs = model.encode(["passage: " + c for c in candidates], show_progress_bar=False)
        else:
            q_emb = model.encode(question)
            cand_embs = model.encode(candidates, show_progress_bar=False)
        
        sims = [cosine_sim(q_emb, c) for c in cand_embs]
        ranked = np.argsort(sims)[::-1]
        rank = np.where(ranked == 0)[0][0] + 1
        
        if rank == 1: hits_1 += 1
        mrr += 1.0 / rank
    
    return hits_1 / n_queries, mrr / n_queries

# Checkpoints for ablation
CHECKPOINTS = {
    "Baseline (no training)": ("intfloat/multilingual-e5-base", True),
    "After Stage 1 (SNLI)": ("./kazakh-e5-embedding/stage1-snli/checkpoint-5732", True),
    "After Stage 2 (+ KazQAD)": ("./kazakh-e5-embedding/stage2-kazqad/checkpoint-198", True),
    "Final (+ STSB)": ("./kazakh-e5-embedding/final", True),
}

# Load data
print("Loading data...")
kazqad = load_from_disk("./datasetEMBEDING/datasets/kazqad")
corpus = load_from_disk("./datasetEMBEDING/datasets/kazqad-retrieval")
corpus_texts = list(corpus["train"]["text"][:500])

print("\n" + "=" * 60)
print("ABLATION STUDY: Contribution of Each Training Stage")
print("=" * 60)

results = {}

for name, (path, is_e5) in CHECKPOINTS.items():
    print(f"\nEvaluating: {name}...")
    try:
        model = SentenceTransformer(path)
        hits1, mrr = evaluate_retrieval(model, is_e5, kazqad["test"], corpus_texts)
        results[name] = {"Hits@1": hits1, "MRR": mrr}
        del model
    except Exception as e:
        print(f"  Error: {e}")
        results[name] = {"Hits@1": "N/A", "MRR": "N/A"}

print("\n" + "=" * 60)
print("ABLATION RESULTS")
print("=" * 60)
print(f"{'Stage':<35} | {'Hits@1':>10} | {'MRR':>10} | {'Δ Hits@1':>10}")
print("-" * 75)

prev_hits = 0
for name, metrics in results.items():
    h = metrics["Hits@1"]
    m = metrics["MRR"]
    if isinstance(h, float):
        delta = f"+{(h - prev_hits)*100:.1f}%" if prev_hits > 0 else "-"
        prev_hits = h
        print(f"{name:<35} | {h*100:>9.1f}% | {m:>10.4f} | {delta:>10}")
    else:
        print(f"{name:<35} | {'N/A':>10} | {'N/A':>10} | {'-':>10}")

# LaTeX table
print("\n" + "=" * 60)
print("LATEX TABLE")
print("=" * 60)
print(r"""
\begin{table}[h]
\centering
\caption{Ablation study: Contribution of each training stage}
\label{tab:ablation}
\begin{tabular}{lccc}
\toprule
\textbf{Training Stage} & \textbf{Hits@1} & \textbf{MRR} & \textbf{$\Delta$} \\
\midrule""")

prev = 0
for name, metrics in results.items():
    h = metrics.get("Hits@1", 0)
    m = metrics.get("MRR", 0)
    if isinstance(h, float):
        delta = f"+{(h-prev)*100:.1f}\\%" if prev > 0 else "-"
        prev = h
        print(f"{name} & {h*100:.1f}\\% & {m:.3f} & {delta} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")

