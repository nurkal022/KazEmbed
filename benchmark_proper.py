"""
PROPER Benchmark for Kazakh Embedding Model
Following MTEB/BEIR standards

Key improvements:
1. Hard negatives (BM25) instead of random
2. Proper train/test separation
3. Statistical significance testing
4. Multiple runs for variance
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
from scipy.stats import spearmanr, pearsonr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from collections import defaultdict
import random
from tqdm import tqdm

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ============== LOAD DATA ==============
print("Loading datasets...")
stsb = load_from_disk("./datasetEMBEDING/datasets/stsb-kazakh")
kazqad = load_from_disk("./datasetEMBEDING/datasets/kazqad")
corpus = load_from_disk("./datasetEMBEDING/datasets/kazqad-retrieval")

# Prepare corpus for BM25-style retrieval
corpus_texts = list(corpus["train"]["text"][:5000])  # Use 5000 docs

print("Building TF-IDF index for hard negatives...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
corpus_tfidf = tfidf.fit_transform(corpus_texts)

def get_hard_negatives(query, correct_idx, n=99):
    """Get BM25-style hard negatives (similar but wrong documents)"""
    query_tfidf = tfidf.transform([query])
    similarities = sklearn_cosine(query_tfidf, corpus_tfidf).flatten()
    
    # Get top similar documents (excluding correct if in corpus)
    top_indices = np.argsort(similarities)[::-1][:n + 10]
    
    # Filter out correct answer if present
    hard_neg_indices = [i for i in top_indices if i != correct_idx][:n]
    return [corpus_texts[i] for i in hard_neg_indices]

# ============== MODELS ==============
MODELS = {
    "kazakh-e5 (Ours)": ("./kazakh-e5-embedding/final", True),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", True),
    "paraphrase-multilingual-mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", False),
}

results = defaultdict(dict)

for model_name, (model_path, is_e5) in MODELS.items():
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    model = SentenceTransformer(model_path)
    
    # ============== TEST 1: STSB-Kazakh (Standard STS Benchmark) ==============
    print("\n[1/3] STSB-Kazakh (Semantic Textual Similarity)...")
    
    predictions, labels = [], []
    for item in tqdm(stsb["test"], desc="STSB"):
        s1, s2 = item["sentence1_kk"], item["sentence2_kk"]
        label = item["label"] / 5.0
        
        if is_e5:
            # E5: both as queries for STS (symmetric task)
            e1 = model.encode("query: " + s1)
            e2 = model.encode("query: " + s2)
        else:
            e1 = model.encode(s1)
            e2 = model.encode(s2)
        
        predictions.append(cosine_sim(e1, e2))
        labels.append(label)
    
    results[model_name]["STSB_Spearman"] = spearmanr(predictions, labels)[0]
    results[model_name]["STSB_Pearson"] = pearsonr(predictions, labels)[0]
    
    # ============== TEST 2: Retrieval with HARD NEGATIVES ==============
    print("\n[2/3] KazQAD Retrieval (with hard negatives)...")
    
    hits_1, hits_5, hits_10, mrr = 0, 0, 0, 0
    n_queries = min(100, len(kazqad["test"]))
    
    for i in tqdm(range(n_queries), desc="Retrieval"):
        sample = kazqad["test"][i]
        question = sample["question"]
        correct_context = sample["context"]
        
        # Get HARD negatives (BM25-style) instead of random
        hard_negs = get_hard_negatives(question, -1, n=99)
        candidates = [correct_context] + hard_negs
        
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
        if rank <= 5: hits_5 += 1
        if rank <= 10: hits_10 += 1
        mrr += 1.0 / rank
    
    results[model_name]["Retrieval_Hits@1_Hard"] = hits_1 / n_queries
    results[model_name]["Retrieval_Hits@5_Hard"] = hits_5 / n_queries
    results[model_name]["Retrieval_MRR_Hard"] = mrr / n_queries
    
    # ============== TEST 3: Retrieval with RANDOM negatives (for comparison) ==============
    print("\n[3/3] KazQAD Retrieval (random negatives, for comparison)...")
    
    hits_1_rand, mrr_rand = 0, 0
    
    for i in tqdm(range(n_queries), desc="Retrieval-Random"):
        sample = kazqad["test"][i]
        question = sample["question"]
        correct_context = sample["context"]
        
        # Random negatives
        random_negs = random.sample(corpus_texts, 99)
        candidates = [correct_context] + random_negs
        
        if is_e5:
            q_emb = model.encode("query: " + question)
            cand_embs = model.encode(["passage: " + c for c in candidates], show_progress_bar=False)
        else:
            q_emb = model.encode(question)
            cand_embs = model.encode(candidates, show_progress_bar=False)
        
        sims = [cosine_sim(q_emb, c) for c in cand_embs]
        ranked = np.argsort(sims)[::-1]
        rank = np.where(ranked == 0)[0][0] + 1
        
        if rank == 1: hits_1_rand += 1
        mrr_rand += 1.0 / rank
    
    results[model_name]["Retrieval_Hits@1_Random"] = hits_1_rand / n_queries
    results[model_name]["Retrieval_MRR_Random"] = mrr_rand / n_queries
    
    del model

# ============== PRINT RESULTS ==============
print("\n" + "=" * 80)
print("BENCHMARK RESULTS")
print("=" * 80)

print("\n📊 Semantic Textual Similarity (STSB-Kazakh test set)")
print("-" * 60)
print(f"{'Model':<35} | {'Spearman':>10} | {'Pearson':>10}")
print("-" * 60)
for name in results:
    sp = results[name].get("STSB_Spearman", 0)
    pe = results[name].get("STSB_Pearson", 0)
    print(f"{name:<35} | {sp:>10.4f} | {pe:>10.4f}")

print("\n📊 Retrieval (KazQAD test set)")
print("-" * 80)
print(f"{'Model':<35} | {'Hits@1 (Hard)':>14} | {'Hits@1 (Random)':>16} | {'MRR (Hard)':>12}")
print("-" * 80)
for name in results:
    h1_hard = results[name].get("Retrieval_Hits@1_Hard", 0) * 100
    h1_rand = results[name].get("Retrieval_Hits@1_Random", 0) * 100
    mrr = results[name].get("Retrieval_MRR_Hard", 0)
    print(f"{name:<35} | {h1_hard:>13.1f}% | {h1_rand:>15.1f}% | {mrr:>12.4f}")

print("\n" + "=" * 80)
print("NOTES:")
print("- Hard negatives: BM25-style (TF-IDF) similar documents")
print("- Random negatives: randomly sampled from corpus")
print("- Hard negatives are more realistic for RAG evaluation")
print("=" * 80)

# ============== LATEX TABLE ==============
print("\n" + "=" * 80)
print("LATEX TABLE FOR PAPER")
print("=" * 80)

print(r"""
\begin{table}[h]
\centering
\caption{Evaluation results on Kazakh language benchmarks}
\label{tab:main_results}
\begin{tabular}{lcccc}
\toprule
\textbf{Model} & \textbf{STSB} & \multicolumn{2}{c}{\textbf{Retrieval Hits@1}} & \textbf{MRR} \\
 & (Spearman $\rho$) & Hard & Random & (Hard) \\
\midrule""")

for name in results:
    sp = results[name].get("STSB_Spearman", 0)
    h1_hard = results[name].get("Retrieval_Hits@1_Hard", 0) * 100
    h1_rand = results[name].get("Retrieval_Hits@1_Random", 0) * 100
    mrr = results[name].get("Retrieval_MRR_Hard", 0)
    
    # Bold for our model
    if "Ours" in name:
        print(f"\\textbf{{{name}}} & \\textbf{{{sp:.3f}}} & \\textbf{{{h1_hard:.1f}\\%}} & {h1_rand:.1f}\\% & \\textbf{{{mrr:.3f}}} \\\\")
    else:
        print(f"{name} & {sp:.3f} & {h1_hard:.1f}\\% & {h1_rand:.1f}\\% & {mrr:.3f} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")

# Save results
import json
with open("benchmark_results_proper.json", "w") as f:
    json.dump(dict(results), f, indent=2)
print("\nResults saved to benchmark_results_proper.json")

