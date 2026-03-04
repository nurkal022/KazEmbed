# KazEmbed: Fine-tuned Text Embeddings for Kazakh Language

Fine-tuning [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) for Kazakh language retrieval and semantic similarity tasks.

## Results

Evaluation on KazQAD test set (100 queries, BM25-style hard negatives):

| Model | Hits@1 (Hard) | Hits@5 (Hard) | MRR (Hard) | Hits@1 (Random) |
|-------|:---:|:---:|:---:|:---:|
| **kazakh-e5 (Ours)** | **72.0%** | **92.0%** | **0.808** | 90.0% |
| multilingual-e5-base | 75.0% | 96.0% | 0.839 | 97.0% |
| paraphrase-multilingual-mpnet | 52.0% | 82.0% | 0.643 | 76.0% |

## Training Versions

The project explores several training strategies:

| Version | Script | Strategy |
|---------|--------|----------|
| v1 | `train.py` | Multi-stage: SNLI → KazQAD → STSB |
| v2 | `train_v2.py` | KazQAD → STSB (skip SNLI) |
| v3 | `train_v3_all_data.py` | All data combined training |
| v4 | — | Continued from v3 |
| v5 | `train_v5_retrieval_only.py` | Retrieval-focused training |
| v6 | `train_v6_hard_negatives.py` | TF-IDF hard negatives + TripletLoss |

## Datasets

| Dataset | Task | Source |
|---------|------|--------|
| [SNLI-Kazakh](https://huggingface.co/datasets/sultanbi/snli-kazakh) | NLI | sultanbi |
| [KazQAD](https://huggingface.co/datasets/issai/kazqad) | QA Retrieval | ISSAI |
| [STSB-Kazakh](https://huggingface.co/datasets/sultanbi/stsb-kazakh) | Semantic Similarity | sultanbi |
| [KazQAD-Retrieval](https://huggingface.co/datasets/issai/kazqad-retrieval) | Retrieval Corpus | ISSAI |
| [Powerful-Kazakh-Dialogue](https://huggingface.co) | Dialogue | — |

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Prepare datasets

Place datasets into `datasetEMBEDING/datasets/` using `datasets.load_dataset()` and `save_to_disk()`, or use the provided `datasetEMBEDING/app.py` script.

## Training

```bash
# Latest version with hard negatives
python train_v6_hard_negatives.py
```

## Evaluation

```bash
python benchmark_proper.py
```

## Upload to HuggingFace

```bash
huggingface-cli login
python upload_to_hub.py
```

## Project Structure

```
├── train.py                    # V1: Multi-stage training
├── train_v2.py                 # V2: KazQAD → STSB
├── train_v3_all_data.py        # V3: All data combined
├── train_v5_retrieval_only.py  # V5: Retrieval-focused
├── train_v6_hard_negatives.py  # V6: Hard negatives mining
├── benchmark.py                # Basic benchmark
├── benchmark_proper.py         # Proper benchmark (BM25-style)
├── ablation_study.py           # Ablation experiments
├── visualize_embeddings.py     # t-SNE visualization
├── upload_to_hub.py            # Upload model to HuggingFace
├── requirements.txt            # Dependencies
├── report/                     # Paper draft and figures
│   ├── PAPER_DRAFT.md
│   └── figures/
└── datasetEMBEDING/            # Datasets (not in git)
```

## Citation

If you use this model or code, please cite:

```bibtex
@misc{kazembed2024,
  title={KazEmbed: Fine-tuned Text Embeddings for Kazakh Language Retrieval},
  year={2024}
}
```

## License

MIT
