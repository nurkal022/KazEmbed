"""
Training V2: Kazakh Embedding Model
FIXED: Remove SNLI stage, focus on retrieval

Changes from v1:
- NO SNLI training (it hurt retrieval performance)
- More epochs on KazQAD (retrieval-specific)
- Lower learning rate for fine-tuning
"""

import torch
from datasets import load_from_disk
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from sentence_transformers.training_args import BatchSamplers

# ============== CONFIG ==============
BASE_MODEL = "intfloat/multilingual-e5-base"
OUTPUT_DIR = "./kazakh-e5-v2"
DATASETS_PATH = "./datasetEMBEDING/datasets"

BATCH_SIZE = 32
LEARNING_RATE = 1e-5  # Lower LR for fine-tuning
EPOCHS_KAZQAD = 5     # More epochs on retrieval data
EPOCHS_STSB = 2       # Less on STS

# ============== LOAD DATA ==============
print("Loading datasets...")
kazqad = load_from_disk(f"{DATASETS_PATH}/kazqad")
stsb = load_from_disk(f"{DATASETS_PATH}/stsb-kazakh")

# ============== PREPARE DATA ==============
print("Preparing datasets...")

# KazQAD: Question-Context pairs (E5 format)
def prepare_kazqad(example):
    return {
        "anchor": "query: " + example["question"],
        "positive": "passage: " + example["context"],
    }

kazqad_train = kazqad["train"].map(
    prepare_kazqad,
    remove_columns=kazqad["train"].column_names,
)
print(f"KazQAD pairs: {len(kazqad_train)}")

# Also use validation and test for more data (retrieval specific)
kazqad_val = kazqad["validation"].map(
    prepare_kazqad,
    remove_columns=kazqad["validation"].column_names,
)
kazqad_test_data = kazqad["test"].map(
    prepare_kazqad,
    remove_columns=kazqad["test"].column_names,
)

# Combine all KazQAD data for training
from datasets import concatenate_datasets
kazqad_all = concatenate_datasets([kazqad_train, kazqad_val])
print(f"KazQAD total (train+val): {len(kazqad_all)}")

# STSB for evaluation
def prepare_stsb(example):
    return {
        "sentence1": "query: " + example["sentence1_kk"],
        "sentence2": "query: " + example["sentence2_kk"],  # Both as query for STS
        "score": example["label"] / 5.0,
    }

stsb_test = stsb["test"].map(
    prepare_stsb,
    remove_columns=stsb["test"].column_names,
)

# ============== LOAD MODEL ==============
print(f"\nLoading: {BASE_MODEL}")
model = SentenceTransformer(BASE_MODEL)
print(f"Embedding dim: {model.get_sentence_embedding_dimension()}")

# ============== EVALUATOR ==============
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=stsb_test["sentence1"],
    sentences2=stsb_test["sentence2"],
    scores=stsb_test["score"],
    name="stsb-kk-test",
)

# ============== STAGE 1: KazQAD Retrieval ==============
print("\n" + "="*50)
print("STAGE 1: KazQAD Retrieval Training")
print("="*50)

loss_mnrl = losses.MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/stage1-kazqad",
    num_train_epochs=EPOCHS_KAZQAD,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
    load_best_model_at_end=False,
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=kazqad_all,
    loss=loss_mnrl,
    evaluator=evaluator,
)

print(f"Training on {len(kazqad_all)} KazQAD examples for {EPOCHS_KAZQAD} epochs...")
trainer.train()

# ============== STAGE 2: Light STSB tuning ==============
print("\n" + "="*50)
print("STAGE 2: Light STSB Fine-tuning")
print("="*50)

# Prepare STSB train
stsb_train = stsb["train"].map(
    prepare_stsb,
    remove_columns=stsb["train"].column_names,
)

loss_cosine = losses.CosineSimilarityLoss(model)

args2 = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/stage2-stsb",
    num_train_epochs=EPOCHS_STSB,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE / 5,  # Very low LR
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
)

trainer2 = SentenceTransformerTrainer(
    model=model,
    args=args2,
    train_dataset=stsb_train,
    loss=loss_cosine,
    evaluator=evaluator,
)

print(f"Training on {len(stsb_train)} STSB examples...")
trainer2.train()

# ============== SAVE ==============
print("\n" + "="*50)
print("Saving model...")
print("="*50)

final_path = f"{OUTPUT_DIR}/final"
model.save(final_path)
print(f"Model saved to: {final_path}")

# ============== QUICK TEST ==============
print("\n" + "="*50)
print("Quick Retrieval Test...")
print("="*50)

import numpy as np

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

test_samples = kazqad["test"]
hits = 0
n = 30

for i in range(n):
    q = "query: " + test_samples[i]["question"]
    correct = "passage: " + test_samples[i]["context"]
    
    # Random negatives (quick test)
    negs = ["passage: " + test_samples[j]["context"] for j in range(n) if j != i][:9]
    candidates = [correct] + negs
    
    q_emb = model.encode(q)
    c_embs = model.encode(candidates)
    
    sims = [cosine_sim(q_emb, c) for c in c_embs]
    if np.argmax(sims) == 0:
        hits += 1

print(f"Quick test Hits@1: {hits/n*100:.1f}%")
print(f"\nDone! Model at: {final_path}")

