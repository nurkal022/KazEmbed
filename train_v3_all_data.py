"""
Training V3: Use ALL datasets for Kazakh Embedding
Total: ~1.4M training pairs

Datasets:
1. KazQAD (4K) - question→context retrieval
2. KazQAD-retrieval (825K) - title→text pairs  
3. SNLI-kazakh (183K entailment) - premise→hypothesis
4. STSB-kazakh (5.7K) - similarity pairs
5. Dialogue (10K) - user→assistant pairs

Strategy:
- Combine all as positive pairs for contrastive learning
- Use MultipleNegativesRankingLoss (in-batch negatives)
- More data = better generalization
"""

import torch
from datasets import load_from_disk, concatenate_datasets, Dataset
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
OUTPUT_DIR = "./kazakh-e5-v4"
DATASETS_PATH = "./datasetEMBEDING/datasets"

BATCH_SIZE = 8   # Small batch for GPU memory
EPOCHS = 3       # More epochs for better training
LEARNING_RATE = 2e-5
MAX_SAMPLES_PER_DATASET = 200000  # Use all data
USE_CPU = False  # Use GPU

# ============== LOAD ALL DATASETS ==============
print("="*60)
print("Loading ALL datasets...")
print("="*60)

kazqad = load_from_disk(f"{DATASETS_PATH}/kazqad")
kazqad_retrieval = load_from_disk(f"{DATASETS_PATH}/kazqad-retrieval")
snli = load_from_disk(f"{DATASETS_PATH}/snli-kazakh")
stsb = load_from_disk(f"{DATASETS_PATH}/stsb-kazakh")
dialogue = load_from_disk(f"{DATASETS_PATH}/powerful-kazakh-dialogue")

# ============== PREPARE EACH DATASET ==============
print("\nPreparing datasets...")

all_pairs = []

# --- 1. KazQAD: Question → Context ---
print("\n[1/5] KazQAD...")
for split in ["train", "validation"]:
    for item in kazqad[split]:
        all_pairs.append({
            "anchor": "query: " + item["question"],
            "positive": "passage: " + item["context"],
        })
print(f"  Added {len(all_pairs)} pairs from KazQAD")

# --- 2. KazQAD-Retrieval: Title → Text ---
print("\n[2/5] KazQAD-Retrieval (title→text)...")
count_before = len(all_pairs)
retrieval_data = kazqad_retrieval["train"]

# Sample if too large
if len(retrieval_data) > MAX_SAMPLES_PER_DATASET:
    indices = random.sample(range(len(retrieval_data)), MAX_SAMPLES_PER_DATASET)
    retrieval_data = retrieval_data.select(indices)

for item in retrieval_data:
    if item["title"] and item["text"] and len(item["text"]) > 50:
        all_pairs.append({
            "anchor": "query: " + item["title"],
            "positive": "passage: " + item["text"][:500],  # Truncate long texts
        })
print(f"  Added {len(all_pairs) - count_before} pairs from KazQAD-Retrieval")

# --- 3. SNLI: Entailment pairs only ---
print("\n[3/5] SNLI-kazakh (entailment only)...")
count_before = len(all_pairs)
snli_train = snli["train"].filter(lambda x: x["label"] == 0)  # 0 = entailment

# Sample if too large
if len(snli_train) > MAX_SAMPLES_PER_DATASET:
    indices = random.sample(range(len(snli_train)), MAX_SAMPLES_PER_DATASET)
    snli_train = snli_train.select(indices)

for item in snli_train:
    all_pairs.append({
        "anchor": "query: " + item["premise_kk"],
        "positive": "passage: " + item["hypothesis_kk"],
    })
print(f"  Added {len(all_pairs) - count_before} pairs from SNLI")

# --- 4. STSB: High similarity pairs only (score > 3) ---
print("\n[4/5] STSB-kazakh (high similarity only)...")
count_before = len(all_pairs)
for item in stsb["train"]:
    if item["label"] >= 3.0:  # Only high similarity pairs
        all_pairs.append({
            "anchor": "query: " + item["sentence1_kk"],
            "positive": "passage: " + item["sentence2_kk"],
        })
print(f"  Added {len(all_pairs) - count_before} pairs from STSB")

# --- 5. Dialogue: User → Assistant ---
print("\n[5/5] Powerful-kazakh-dialogue...")
count_before = len(all_pairs)
for item in dialogue["train"]:
    turns = item["dialogue"]
    for i in range(len(turns) - 1):
        if turns[i]["role"] == "user" and turns[i+1]["role"] == "assistant":
            user_msg = turns[i]["content"]
            assistant_msg = turns[i+1]["content"]
            if len(user_msg) > 10 and len(assistant_msg) > 10:
                all_pairs.append({
                    "anchor": "query: " + user_msg[:300],
                    "positive": "passage: " + assistant_msg[:500],
                })
print(f"  Added {len(all_pairs) - count_before} pairs from Dialogue")

# ============== CREATE FINAL DATASET ==============
print("\n" + "="*60)
print(f"TOTAL TRAINING PAIRS: {len(all_pairs):,}")
print("="*60)

# Shuffle
random.shuffle(all_pairs)

# Create HuggingFace dataset
train_dataset = Dataset.from_list(all_pairs)
print(f"Dataset created: {train_dataset}")

# ============== LOAD MODEL ==============
print(f"\nLoading model: {BASE_MODEL}")
if USE_CPU:
    model = SentenceTransformer(BASE_MODEL, device="cpu")
    print("Using CPU for training")
else:
    model = SentenceTransformer(BASE_MODEL)

# ============== TRAINING ==============
print("\n" + "="*60)
print("TRAINING with MultipleNegativesRankingLoss")
print(f"Batch size: {BATCH_SIZE} (= {BATCH_SIZE-1} in-batch negatives)")
print("="*60)

loss = losses.MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.1,
    fp16=False if USE_CPU else torch.cuda.is_available(),
    bf16=False,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy="steps",
    save_steps=2000,
    save_total_limit=2,
    logging_steps=200,
    dataloader_num_workers=0 if USE_CPU else 4,
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss,
)

print(f"\nStarting training on {len(train_dataset):,} pairs...")
trainer.train()

# ============== SAVE ==============
print("\n" + "="*60)
print("Saving final model...")
print("="*60)

final_path = f"{OUTPUT_DIR}/final"
model.save(final_path)
print(f"Model saved to: {final_path}")

# ============== QUICK TEST ==============
print("\n" + "="*60)
print("Quick Retrieval Test...")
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
    
    # Random negatives (quick test)
    negs = ["passage: " + test_data[j]["context"] for j in range(n) if j != i][:19]
    candidates = [correct] + negs
    
    q_emb = model.encode(q)
    c_embs = model.encode(candidates)
    
    sims = [cosine_sim(q_emb, c) for c in c_embs]
    if np.argmax(sims) == 0:
        hits += 1

print(f"Quick test Hits@1 (20 candidates): {hits/n*100:.1f}%")
print(f"\n✅ Done! Model at: {final_path}")
print(f"\nTo test properly, run:")
print(f"  python benchmark_proper.py")

