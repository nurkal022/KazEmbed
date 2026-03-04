"""
Full Benchmark Suite for Kazakh Embedding Model
Run this to generate results for your paper
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
from scipy.stats import spearmanr, pearsonr
import random
from tqdm import tqdm

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ============== MODELS TO COMPARE ==============
MODELS = {
    "kazakh-e5-finetuned (Ours)": ("./kazakh-e5-embedding/final", True),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", True),
    "multilingual-e5-large": ("intfloat/multilingual-e5-large", True),
    "paraphrase-multilingual-mpnet-base-v2": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", False),
    "LaBSE": ("sentence-transformers/LaBSE", False),
    "distiluse-base-multilingual-cased-v2": ("sentence-transformers/distiluse-base-multilingual-cased-v2", False),
}

# ============== LOAD DATASETS ==============
print("Loading datasets...")
stsb = load_from_disk("./datasetEMBEDING/datasets/stsb-kazakh")
snli = load_from_disk("./datasetEMBEDING/datasets/snli-kazakh")
kazqad = load_from_disk("./datasetEMBEDING/datasets/kazqad")
corpus = load_from_disk("./datasetEMBEDING/datasets/kazqad-retrieval")

results = {}

for model_name, (model_path, is_e5) in MODELS.items():
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    try:
        model = SentenceTransformer(model_path)
        results[model_name] = {}
        
        # ============== 1. STSB-KAZAKH (Semantic Textual Similarity) ==============
        print("\n[1/4] STSB-Kazakh benchmark...")
        predictions, labels = [], []
        
        for item in tqdm(stsb["test"], desc="STSB"):
            s1, s2 = item["sentence1_kk"], item["sentence2_kk"]
            label = item["label"] / 5.0
            
            if is_e5:
                e1 = model.encode("query: " + s1)
                e2 = model.encode("passage: " + s2)
            else:
                e1 = model.encode(s1)
                e2 = model.encode(s2)
            
            predictions.append(cosine_sim(e1, e2))
            labels.append(label)
        
        results[model_name]["STSB_Spearman"] = spearmanr(predictions, labels)[0]
        results[model_name]["STSB_Pearson"] = pearsonr(predictions, labels)[0]
        
        # ============== 2. SNLI-KAZAKH (NLI Classification) ==============
        print("\n[2/4] SNLI-Kazakh benchmark...")
        correct = 0
        total = 0
        
        # Sample 1000 examples for speed
        test_samples = list(snli["test"])[:1000]
        
        for item in tqdm(test_samples, desc="SNLI"):
            premise = item["premise_kk"]
            hypothesis = item["hypothesis_kk"]
            true_label = item["label"]  # 0=entailment, 1=neutral, 2=contradiction
            
            if is_e5:
                e1 = model.encode("query: " + premise)
                e2 = model.encode("passage: " + hypothesis)
            else:
                e1 = model.encode(premise)
                e2 = model.encode(hypothesis)
            
            sim = cosine_sim(e1, e2)
            
            # Simple threshold classification
            if sim > 0.7:
                pred = 0  # entailment
            elif sim > 0.4:
                pred = 1  # neutral
            else:
                pred = 2  # contradiction
            
            if pred == true_label:
                correct += 1
            total += 1
        
        results[model_name]["SNLI_Accuracy"] = correct / total
        
        # ============== 3. KAZQAD RETRIEVAL ==============
        print("\n[3/4] KazQAD Retrieval benchmark...")
        
        # Prepare corpus (first 500 docs)
        corpus_texts = corpus["train"]["text"][:500]
        if is_e5:
            corpus_embs = model.encode(["passage: " + t for t in corpus_texts], show_progress_bar=True)
        else:
            corpus_embs = model.encode(corpus_texts, show_progress_bar=True)
        
        hits_1, hits_5, hits_10, mrr = 0, 0, 0, 0
        n_queries = min(100, len(kazqad["test"]))
        
        for i in tqdm(range(n_queries), desc="Retrieval"):
            sample = kazqad["test"][i]
            question = sample["question"]
            correct_context = sample["context"]
            
            # Add correct context to candidates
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
            if rank <= 5: hits_5 += 1
            if rank <= 10: hits_10 += 1
            mrr += 1.0 / rank
        
        results[model_name]["Retrieval_Hits@1"] = hits_1 / n_queries
        results[model_name]["Retrieval_Hits@5"] = hits_5 / n_queries
        results[model_name]["Retrieval_Hits@10"] = hits_10 / n_queries
        results[model_name]["Retrieval_MRR"] = mrr / n_queries
        
        # ============== 4. CROSS-LINGUAL (RU→KK) ==============
        print("\n[4/4] Cross-lingual benchmark...")
        
        cross_tests = [
            ("Столица Казахстана", "Қазақстанның астанасы - Астана", "Алматы - үлкен қала"),
            ("Казахский язык", "Қазақ тілі - түркі тілдерінің бірі", "Футбол ойыны танымал"),
            ("Население Казахстана", "Қазақстанда 19 миллион адам тұрады", "Тау шаңғысы әдемі спорт"),
            ("История Казахстана", "Қазақстан 1991 жылы тәуелсіздік алды", "Музыка өмірде маңызды"),
            ("Экономика страны", "Қазақстан мұнай мен газ экспорттайды", "Кітаптар білім береді"),
        ]
        
        diffs = []
        for ru, kk_pos, kk_neg in cross_tests:
            if is_e5:
                e_ru = model.encode("query: " + ru)
                e_pos = model.encode("passage: " + kk_pos)
                e_neg = model.encode("passage: " + kk_neg)
            else:
                e_ru = model.encode(ru)
                e_pos = model.encode(kk_pos)
                e_neg = model.encode(kk_neg)
            
            sim_pos = cosine_sim(e_ru, e_pos)
            sim_neg = cosine_sim(e_ru, e_neg)
            diffs.append(sim_pos - sim_neg)
        
        results[model_name]["CrossLingual_AvgDiff"] = np.mean(diffs)
        
        del model
        
    except Exception as e:
        print(f"Error with {model_name}: {e}")
        results[model_name] = {"error": str(e)}

# ============== SAVE RESULTS ==============
print("\n" + "=" * 80)
print("FINAL RESULTS")
print("=" * 80)

# Print as table
metrics = ["STSB_Spearman", "STSB_Pearson", "SNLI_Accuracy", 
           "Retrieval_Hits@1", "Retrieval_MRR", "CrossLingual_AvgDiff"]

print(f"\n{'Model':<45} | " + " | ".join([f"{m:<12}" for m in metrics]))
print("-" * 140)

for model_name, model_results in results.items():
    row = f"{model_name:<45} | "
    for metric in metrics:
        val = model_results.get(metric, "N/A")
        if isinstance(val, float):
            row += f"{val:>12.4f} | "
        else:
            row += f"{str(val):>12} | "
    print(row)

# Save to JSON
with open("benchmark_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to benchmark_results.json")

# ============== LATEX TABLE ==============
print("\n" + "=" * 80)
print("LATEX TABLE (copy to your paper)")
print("=" * 80)

print(r"""
\begin{table}[h]
\centering
\caption{Performance comparison of embedding models on Kazakh language tasks}
\label{tab:results}
\begin{tabular}{lccccc}
\toprule
\textbf{Model} & \textbf{STSB} & \textbf{SNLI} & \textbf{Hits@1} & \textbf{MRR} & \textbf{Cross-ling} \\
 & (Spearman) & (Acc) & & & (RU→KK) \\
\midrule""")

for model_name, model_results in results.items():
    if "error" not in model_results:
        short_name = model_name.replace("sentence-transformers/", "").replace("intfloat/", "")
        stsb = model_results.get("STSB_Spearman", 0)
        snli = model_results.get("SNLI_Accuracy", 0) * 100
        hits = model_results.get("Retrieval_Hits@1", 0) * 100
        mrr = model_results.get("Retrieval_MRR", 0)
        cross = model_results.get("CrossLingual_AvgDiff", 0)
        
        stsb_str = f"\\textbf{{{stsb:.3f}}}" if "Ours" in model_name else f"{stsb:.3f}"
        hits_str = f"\\textbf{{{hits:.1f}}}" if "Ours" in model_name else f"{hits:.1f}"
        
        print(f"{short_name} & {stsb_str} & {snli:.1f}\\% & {hits_str}\\% & {mrr:.3f} & {cross:.3f} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")

