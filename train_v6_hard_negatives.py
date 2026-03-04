"""
Training V6: HARD NEGATIVES MINING
Goal: Match e5-large performance (85% Hits@1)

Key improvements:
1. TF-IDF hard negatives (similar but wrong documents)
2. Triplet loss with hard negatives
3. Larger batch size
4. More epochs with early stopping logic
"""

import torch
import numpy as np
import random
from datasets import load_from_disk, Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

# ============== CONFIG ==============
BASE_MODEL = "intfloat/multilingual-e5-base"
OUTPUT_DIR = "./kazakh-e5-v6"
DATASETS_PATH = "./datasetEMBEDING/datasets"

BATCH_SIZE = 8  # Triplet requires 3x memory (anchor+pos+neg)
EPOCHS = 3
LEARNING_RATE = 2e-5  # Slightly higher for faster convergence
N_HARD_NEGATIVES = 3  # Hard negatives per positive

# ============== LOAD DATA ==============
print("="*70)
print("V6: HARD NEGATIVES MINING")
print("Goal: Match e5-large (85% Hits@1)")
print("="*70)

kazqad = load_from_disk(f"{DATASETS_PATH}/kazqad")
kazqad_retrieval = load_from_disk(f"{DATASETS_PATH}/kazqad-retrieval")
dialogue = load_from_disk(f"{DATASETS_PATH}/powerful-kazakh-dialogue")

# ============== BUILD TF-IDF FOR HARD NEGATIVES ==============
print("\n[1/4] Building TF-IDF index for hard negative mining...")

# Collect all passages
all_passages = []
passage_to_idx = {}

# From KazQAD
for split in ["train", "validation", "test"]:
    for item in kazqad[split]:
        ctx = item["context"]
        if ctx not in passage_to_idx:
            passage_to_idx[ctx] = len(all_passages)
            all_passages.append(ctx)

# From retrieval corpus (sample)
retrieval_texts = list(kazqad_retrieval["train"]["text"][:30000])
for text in retrieval_texts:
    if text and len(text) > 50 and text not in passage_to_idx:
        passage_to_idx[text] = len(all_passages)
        all_passages.append(text[:500])

print(f"  Corpus size: {len(all_passages):,} passages")

# Build TF-IDF
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2))
corpus_tfidf = tfidf.fit_transform(all_passages)
print(f"  TF-IDF matrix: {corpus_tfidf.shape}")

def get_hard_negatives(query, positive, n=3):
    """Find passages similar to query but NOT the positive"""
    query_tfidf = tfidf.transform([query])
    sims = sklearn_cosine(query_tfidf, corpus_tfidf).flatten()
    
    # Get top similar, excluding the positive
    positive_idx = passage_to_idx.get(positive, -1)
    top_indices = np.argsort(sims)[::-1]
    
    hard_negs = []
    for idx in top_indices:
        if idx != positive_idx and len(hard_negs) < n:
            hard_negs.append(all_passages[idx])
    
    return hard_negs

# ============== PREPARE TRAINING DATA WITH HARD NEGATIVES ==============
print("\n[2/4] Preparing training data with hard negatives...")

triplets = []

# --- KazQAD with hard negatives ---
print("  Processing KazQAD...")
for split in ["train", "validation"]:
    for item in kazqad[split]:
        q = item["question"]
        pos = item["context"]
        hard_negs = get_hard_negatives(q, pos, N_HARD_NEGATIVES)
        
        for neg in hard_negs:
            triplets.append({
                "anchor": "query: " + q,
                "positive": "passage: " + pos,
                "negative": "passage: " + neg,
            })

print(f"  KazQAD triplets: {len(triplets):,}")

# --- KazQAD-Retrieval with hard negatives ---
print("  Processing KazQAD-Retrieval...")
count_before = len(triplets)
retrieval_sample = list(kazqad_retrieval["train"])[:20000]
random.shuffle(retrieval_sample)

for item in retrieval_sample:
    if item["title"] and item["text"] and len(item["text"]) > 50:
        q = item["title"]
        pos = item["text"][:500]
        
        # Get hard negatives based on title similarity
        hard_negs = get_hard_negatives(q, pos, N_HARD_NEGATIVES)
        
        for neg in hard_negs:
            triplets.append({
                "anchor": "query: " + q,
                "positive": "passage: " + pos,
                "negative": "passage: " + neg,
            })

print(f"  Retrieval triplets: {len(triplets) - count_before:,}")

# --- Dialogues (pairs only, no hard negatives needed) ---
print("  Processing Dialogues...")
pairs = []
for item in dialogue["train"]:
    turns = item["dialogue"]
    for i in range(len(turns) - 1):
        if turns[i]["role"] == "user" and turns[i+1]["role"] == "assistant":
            user_msg = turns[i]["content"]
            assistant_msg = turns[i+1]["content"]
            if len(user_msg) > 10 and len(assistant_msg) > 20:
                pairs.append({
                    "anchor": "query: " + user_msg[:300],
                    "positive": "passage: " + assistant_msg[:500],
                })

print(f"  Dialogue pairs: {len(pairs):,}")

# ============== CREATE DATASETS ==============
print("\n" + "="*70)
print(f"TOTAL: {len(triplets):,} triplets + {len(pairs):,} pairs")
print("="*70)

random.shuffle(triplets)
random.shuffle(pairs)

triplet_dataset = Dataset.from_list(triplets)
pair_dataset = Dataset.from_list(pairs)

# ============== LOAD MODEL ==============
print(f"\n[3/4] Loading: {BASE_MODEL}")
model = SentenceTransformer(BASE_MODEL)

# ============== TRAINING ==============
print("\n[4/4] Training...")
print("="*70)
print(f"Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
print("Loss: TripletLoss (hard negatives) + MNRL (in-batch)")
print("="*70)

# Two losses:
# 1. TripletLoss for explicit hard negatives
triplet_loss = losses.TripletLoss(model)

# 2. MNRL for in-batch negatives (pairs)
mnrl_loss = losses.MultipleNegativesRankingLoss(model)

# Training args
args = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,  # Effective batch = 8*4 = 32
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=100,
    dataloader_num_workers=2,
)

# Train with triplets (hard negatives)
print(f"\nPhase 1: Training on {len(triplet_dataset):,} triplets with hard negatives...")
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=triplet_dataset,
    loss=triplet_loss,
)
trainer.train()

# Train with pairs (in-batch negatives)
print(f"\nPhase 2: Training on {len(pair_dataset):,} pairs with in-batch negatives...")
args.num_train_epochs = 1  # Just 1 epoch for pairs
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=pair_dataset,
    loss=mnrl_loss,
)
trainer.train()

# ============== SAVE ==============
final_path = f"{OUTPUT_DIR}/final"
model.save(final_path)
print(f"\n✅ Model saved to: {final_path}")

# ============== QUICK TEST ==============
print("\n" + "="*70)
print("Quick Benchmark vs Baseline...")
print("="*70)

from sentence_transformers import SentenceTransformer as ST

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_model(model_path, name):
    m = ST(model_path)
    hits = 0
    n = 50
    test_data = kazqad["test"]
    
    for i in range(n):
        q = "query: " + test_data[i]["question"]
        correct = "passage: " + test_data[i]["context"]
        
        # Hard negatives for testing
        hard_negs = get_hard_negatives(test_data[i]["question"], test_data[i]["context"], 19)
        candidates = [correct] + ["passage: " + neg for neg in hard_negs]
        
        q_emb = m.encode(q)
        c_embs = m.encode(candidates)
        sims = [cosine_sim(q_emb, c) for c in c_embs]
        
        if np.argmax(sims) == 0:
            hits += 1
    
    print(f"  {name}: {hits/n*100:.1f}% Hits@1")
    del m
    return hits/n

print()
test_model("intfloat/multilingual-e5-base", "E5-base (baseline)")
test_model("./kazakh-e5-v5/final", "V5 (previous best)")
v6_score = test_model(final_path, "V6 (hard negatives)")

print()
if v6_score > 0.72:
    print("🎉 V6 IMPROVED!")
else:
    print("⚠️ Need more tuning")

print(f"\n✅ Done! Full benchmark: python benchmark_proper.py")


