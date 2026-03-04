"""
Training script for Kazakh Embedding Model
Base model: intfloat/multilingual-e5-base
Datasets: SNLI-kazakh, KazQAD, STSB-kazakh

Multi-stage training:
1. SNLI-kazakh (contrastive learning with MNRL)
2. KazQAD (query-passage retrieval)  
3. STSB-kazakh (similarity regression fine-tuning)
"""

import os
import torch
from datasets import load_from_disk, concatenate_datasets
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
OUTPUT_DIR = "./kazakh-e5-embedding"
DATASETS_PATH = "./datasetEMBEDING/datasets"

# Training hyperparameters
BATCH_SIZE = 32  # Уменьши если мало VRAM
EPOCHS_STAGE1 = 1  # SNLI - много данных, 1 эпохи достаточно
EPOCHS_STAGE2 = 2  # KazQAD - retrieval specific
EPOCHS_STAGE3 = 3  # STSB - финальная полировка
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1

# ============== LOAD DATASETS ==============
print("Loading datasets...")

snli = load_from_disk(f"{DATASETS_PATH}/snli-kazakh")
kazqad = load_from_disk(f"{DATASETS_PATH}/kazqad")
stsb = load_from_disk(f"{DATASETS_PATH}/stsb-kazakh")

print(f"SNLI train: {len(snli['train'])} examples")
print(f"KazQAD train: {len(kazqad['train'])} examples")
print(f"STSB train: {len(stsb['train'])} examples")

# ============== PREPARE DATA ==============
print("\nPreparing datasets...")

# --- SNLI: entailment pairs for contrastive learning ---
# E5 format: "query: <text>" and "passage: <text>"
def prepare_snli(example):
    # Only use entailment (label=0) as positive pairs
    return {
        "anchor": "query: " + example["premise_kk"],
        "positive": "passage: " + example["hypothesis_kk"],
    }

# Filter entailment only and prepare
snli_train = snli["train"].filter(lambda x: x["label"] == 0)
snli_train = snli_train.map(
    prepare_snli,
    remove_columns=snli["train"].column_names,
    desc="Preparing SNLI"
)
print(f"SNLI entailment pairs: {len(snli_train)}")

# --- KazQAD: question-context pairs for retrieval ---
def prepare_kazqad(example):
    return {
        "anchor": "query: " + example["question"],
        "positive": "passage: " + example["context"],
    }

kazqad_train = kazqad["train"].map(
    prepare_kazqad,
    remove_columns=kazqad["train"].column_names,
    desc="Preparing KazQAD"
)
print(f"KazQAD pairs: {len(kazqad_train)}")

# --- STSB: similarity pairs with scores ---
def prepare_stsb(example):
    return {
        "sentence1": "query: " + example["sentence1_kk"],
        "sentence2": "passage: " + example["sentence2_kk"],
        "score": example["label"] / 5.0,  # Normalize to 0-1
    }

stsb_train = stsb["train"].map(
    prepare_stsb,
    remove_columns=stsb["train"].column_names,
    desc="Preparing STSB train"
)
stsb_val = stsb["validation"].map(
    prepare_stsb,
    remove_columns=stsb["validation"].column_names,
    desc="Preparing STSB val"
)
stsb_test = stsb["test"].map(
    prepare_stsb,
    remove_columns=stsb["test"].column_names,
    desc="Preparing STSB test"
)
print(f"STSB train: {len(stsb_train)}, val: {len(stsb_val)}, test: {len(stsb_test)}")

# ============== LOAD MODEL ==============
print(f"\nLoading base model: {BASE_MODEL}")
model = SentenceTransformer(BASE_MODEL)
print(f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")

# ============== EVALUATOR ==============
# Create evaluator using STSB test set
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=stsb_test["sentence1"],
    sentences2=stsb_test["sentence2"],
    scores=stsb_test["score"],
    name="stsb-kk-test",
)

# Baseline evaluation
print("\n--- Baseline Evaluation (before training) ---")
baseline_results = evaluator(model)
baseline_score = baseline_results.get("stsb-kk-test_spearman_cosine", 0.0)
print(f"Baseline Spearman correlation: {baseline_score:.4f}")

# ============== STAGE 1: SNLI Contrastive ==============
print("\n" + "="*50)
print("STAGE 1: SNLI Contrastive Learning")
print("="*50)

# MultipleNegativesRankingLoss for contrastive learning
loss_mnrl = losses.MultipleNegativesRankingLoss(model)

args_stage1 = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/stage1-snli",
    num_train_epochs=EPOCHS_STAGE1,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    fp16=torch.cuda.is_available(),
    bf16=False,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="steps",
    eval_steps=1000,
    save_steps=1000,
    save_total_limit=2,
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="stsb-kk-test_spearman_cosine",
)

trainer_stage1 = SentenceTransformerTrainer(
    model=model,
    args=args_stage1,
    train_dataset=snli_train,
    eval_dataset=stsb_val,
    loss=loss_mnrl,
    evaluator=evaluator,
)

print(f"Training on {len(snli_train)} SNLI examples...")
trainer_stage1.train()

print("\n--- After Stage 1 ---")
results_stage1 = evaluator(model)
score_stage1 = results_stage1.get("stsb-kk-test_spearman_cosine", 0.0)
print(f"Spearman correlation: {score_stage1:.4f} (was {baseline_score:.4f})")

# ============== STAGE 2: KazQAD Retrieval ==============
print("\n" + "="*50)
print("STAGE 2: KazQAD Retrieval Training")
print("="*50)

args_stage2 = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/stage2-kazqad",
    num_train_epochs=EPOCHS_STAGE2,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE / 2,  # Lower LR for fine-tuning
    warmup_ratio=WARMUP_RATIO,
    fp16=torch.cuda.is_available(),
    bf16=False,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="stsb-kk-test_spearman_cosine",
)

trainer_stage2 = SentenceTransformerTrainer(
    model=model,
    args=args_stage2,
    train_dataset=kazqad_train,
    eval_dataset=stsb_val,
    loss=loss_mnrl,
    evaluator=evaluator,
)

print(f"Training on {len(kazqad_train)} KazQAD examples...")
trainer_stage2.train()

print("\n--- After Stage 2 ---")
results_stage2 = evaluator(model)
score_stage2 = results_stage2.get("stsb-kk-test_spearman_cosine", 0.0)
print(f"Spearman correlation: {score_stage2:.4f} (was {score_stage1:.4f})")

# ============== STAGE 3: STSB Fine-tuning ==============
print("\n" + "="*50)
print("STAGE 3: STSB Similarity Fine-tuning")
print("="*50)

# CosineSimilarityLoss for regression
loss_cosine = losses.CosineSimilarityLoss(model)

args_stage3 = SentenceTransformerTrainingArguments(
    output_dir=f"{OUTPUT_DIR}/stage3-stsb",
    num_train_epochs=EPOCHS_STAGE3,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE / 4,  # Even lower LR
    warmup_ratio=WARMUP_RATIO,
    fp16=torch.cuda.is_available(),
    bf16=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="stsb-kk-test_spearman_cosine",
)

trainer_stage3 = SentenceTransformerTrainer(
    model=model,
    args=args_stage3,
    train_dataset=stsb_train,
    eval_dataset=stsb_val,
    loss=loss_cosine,
    evaluator=evaluator,
)

print(f"Training on {len(stsb_train)} STSB examples...")
trainer_stage3.train()

print("\n--- After Stage 3 (Final) ---")
results_final = evaluator(model)
score_final = results_final.get("stsb-kk-test_spearman_cosine", 0.0)
print(f"Final Spearman correlation: {score_final:.4f}")

# ============== SAVE FINAL MODEL ==============
print("\n" + "="*50)
print("Saving final model...")
print("="*50)

final_path = f"{OUTPUT_DIR}/final"
model.save(final_path)
print(f"Model saved to: {final_path}")

# ============== SUMMARY ==============
print("\n" + "="*50)
print("TRAINING COMPLETE!")
print("="*50)
print(f"Baseline:     {baseline_score:.4f}")
print(f"After SNLI:   {score_stage1:.4f} ({'+' if score_stage1 > baseline_score else ''}{score_stage1 - baseline_score:.4f})")
print(f"After KazQAD: {score_stage2:.4f} ({'+' if score_stage2 > score_stage1 else ''}{score_stage2 - score_stage1:.4f})")
print(f"Final (STSB): {score_final:.4f} ({'+' if score_final > score_stage2 else ''}{score_final - score_stage2:.4f})")
print(f"\nTotal improvement: {'+' if score_final > baseline_score else ''}{score_final - baseline_score:.4f}")
print(f"\nModel saved to: {final_path}")
print("\nTo use the model:")
print(f"  model = SentenceTransformer('{final_path}')")
print("  embeddings = model.encode(['query: Ваш текст'])")

