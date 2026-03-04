"""
Training V5: RETRIEVAL-ONLY data
NO SNLI (it hurts retrieval!)
Only: KazQAD + KazQAD-retrieval + Dialogue

Hypothesis: Pure retrieval data = better retrieval model
"""

import torch
from datasets import load_from_disk, Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers
import random

# ============== CONFIG ==============
BASE_MODEL = "intfloat/multilingual-e5-base"
OUTPUT_DIR = "./kazakh-e5-v5"
DATASETS_PATH = "./datasetEMBEDING/datasets"

BATCH_SIZE = 16   # Larger batch = more negatives
EPOCHS = 2        # 2 epochs (middle ground)
LEARNING_RATE = 1e-5  # Lower LR for stability

# ============== LOAD DATA ==============
print("="*60)
print("V5: RETRIEVAL-ONLY Training")
print("="*60)

kazqad = load_from_disk(f"{DATASETS_PATH}/kazqad")
kazqad_retrieval = load_from_disk(f"{DATASETS_PATH}/kazqad-retrieval")
dialogue = load_from_disk(f"{DATASETS_PATH}/powerful-kazakh-dialogue")

# ============== PREPARE DATA ==============
print("\nPreparing RETRIEVAL-ONLY datasets...")

all_pairs = []

# --- 1. KazQAD: Question → Context (ALL splits) ---
print("\n[1/3] KazQAD (question→context)...")
for split in ["train", "validation", "test"]:
    for item in kazqad[split]:
        all_pairs.append({
            "anchor": "query: " + item["question"],
            "positive": "passage: " + item["context"],
        })
print(f"  Added {len(all_pairs)} pairs from KazQAD")

# --- 2. KazQAD-Retrieval: Title → Text (sample 50K) ---
print("\n[2/3] KazQAD-Retrieval (title→text)...")
count_before = len(all_pairs)
retrieval_data = list(kazqad_retrieval["train"])
random.shuffle(retrieval_data)

for item in retrieval_data[:50000]:
    if item["title"] and item["text"] and len(item["text"]) > 50:
        all_pairs.append({
            "anchor": "query: " + item["title"],
            "positive": "passage: " + item["text"][:500],
        })
print(f"  Added {len(all_pairs) - count_before} pairs from KazQAD-Retrieval")

# --- 3. Dialogue: User → Assistant ---
print("\n[3/3] Dialogue (user→assistant)...")
count_before = len(all_pairs)
for item in dialogue["train"]:
    turns = item["dialogue"]
    for i in range(len(turns) - 1):
        if turns[i]["role"] == "user" and turns[i+1]["role"] == "assistant":
            user_msg = turns[i]["content"]
            assistant_msg = turns[i+1]["content"]
            if len(user_msg) > 10 and len(assistant_msg) > 20:
                all_pairs.append({
                    "anchor": "query: " + user_msg[:300],
                    "positive": "passage: " + assistant_msg[:500],
                })
print(f"  Added {len(all_pairs) - count_before} pairs from Dialogue")

# ============== CREATE DATASET ==============
print("\n" + "="*60)
print(f"TOTAL RETRIEVAL PAIRS: {len(all_pairs):,}")
print("NO SNLI, NO STSB - Pure retrieval data!")
print("="*60)

random.shuffle(all_pairs)
train_dataset = Dataset.from_list(all_pairs)

# ============== LOAD MODEL ==============
print(f"\nLoading: {BASE_MODEL}")
model = SentenceTransformer(BASE_MODEL)

# ============== TRAINING ==============
print("\n" + "="*60)
print(f"TRAINING: {EPOCHS} epochs, batch={BATCH_SIZE}")
print("="*60)

loss = losses.MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=200,
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss,
)

print(f"\nTraining on {len(train_dataset):,} retrieval pairs...")
trainer.train()

# ============== SAVE ==============
final_path = f"{OUTPUT_DIR}/final"
model.save(final_path)
print(f"\n✅ Model saved to: {final_path}")

# ============== TEST ==============
print("\n" + "="*60)
print("Quick Test...")
print("="*60)

import numpy as np

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

test_data = kazqad["test"]
hits = 0
n = 50

for i in range(n):
    q = "query: " + test_data[i]["question"]
    correct = "passage: " + test_data[i]["context"]
    negs = ["passage: " + test_data[j]["context"] for j in range(n) if j != i][:19]
    candidates = [correct] + negs
    
    q_emb = model.encode(q)
    c_embs = model.encode(candidates)
    sims = [cosine_sim(q_emb, c) for c in c_embs]
    if np.argmax(sims) == 0:
        hits += 1

print(f"Quick test Hits@1: {hits/n*100:.1f}%")
print(f"\n✅ Done! Run benchmark_proper.py for full evaluation")

