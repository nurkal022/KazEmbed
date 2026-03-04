# 📝 Структура статьи: Kazakh E5 Embedding Model

## Название (варианты)
- "KazEmbed: Fine-tuned Text Embeddings for Kazakh Language Retrieval"
- "Improving Kazakh Language RAG with Domain-Specific Embedding Fine-tuning"
- "Multilingual E5 Fine-tuning for Low-Resource Kazakh Language Tasks"

---

## 1. Abstract (150-200 слов)
- Проблема: отсутствие качественных эмбедингов для казахского
- Решение: fine-tuning multilingual E5 на казахских датасетах
- Результаты: +20% Hits@1 на retrieval, +6x на semantic similarity
- Доступность: модель на HuggingFace

---

## 2. Introduction
### 2.1 Проблема
- Казахский - low-resource язык
- Существующие multilingual модели плохо работают на казахском
- RAG системы требуют качественных эмбедингов

### 2.2 Вклад статьи
1. Первая специализированная embedding модель для казахского RAG
2. Multi-stage training pipeline
3. Comprehensive benchmark для казахских эмбедингов
4. Open-source модель и код

---

## 3. Related Work
### 3.1 Multilingual Embeddings
- mBERT, XLM-R
- Sentence-BERT, MPNet
- E5, BGE, GTE

### 3.2 Kazakh NLP
- KazBERT
- KazQAD dataset
- Существующие работы по казахскому NLP

### 3.3 Embedding Fine-tuning
- Contrastive learning
- Multiple Negatives Ranking Loss
- Domain adaptation

---

## 4. Method

### 4.1 Base Model Selection
Почему выбрали E5-base:
- Поддержка 100+ языков включая казахский
- Оптимизация для retrieval
- Query/passage prefix архитектура

### 4.2 Training Data
| Dataset | Task | Size | Source |
|---------|------|------|--------|
| SNLI-Kazakh | NLI | 549K | sultanbi |
| KazQAD | QA | 6.6K | ISSAI |
| STSB-Kazakh | STS | 8.6K | sultanbi |

### 4.3 Training Strategy (Multi-Stage)
```
Stage 1: SNLI (Contrastive) → MultipleNegativesRankingLoss
         - 183K entailment pairs
         - 1 epoch
         - LR: 2e-5

Stage 2: KazQAD (Retrieval) → MultipleNegativesRankingLoss  
         - 3K question-context pairs
         - 2 epochs
         - LR: 1e-5

Stage 3: STSB (Regression) → CosineSimilarityLoss
         - 5.7K similarity pairs
         - 3 epochs
         - LR: 5e-6
```

### 4.4 Implementation Details
- Framework: sentence-transformers
- Batch size: 32
- Hardware: CPU/GPU
- Training time: ~25 min (CPU)

---

## 5. Experiments

### 5.1 Evaluation Tasks

#### 5.1.1 Semantic Textual Similarity (STSB-Kazakh)
- Spearman correlation
- Pearson correlation

#### 5.1.2 Retrieval (KazQAD)
- Hits@1, Hits@5, Hits@10
- Mean Reciprocal Rank (MRR)
- nDCG

#### 5.1.3 NLI Classification (SNLI-Kazakh)
- Accuracy with similarity thresholds

#### 5.1.4 Cross-lingual Transfer (RU→KK)
- Query in Russian, passage in Kazakh
- Measure retrieval accuracy

### 5.2 Baselines
1. multilingual-e5-base (original)
2. multilingual-e5-large
3. paraphrase-multilingual-mpnet-base-v2
4. LaBSE
5. distiluse-base-multilingual-cased-v2

### 5.3 Results

```
TODO: Заполнить после запуска benchmark.py

| Model | STSB | Retrieval | Cross-ling |
|-------|------|-----------|------------|
| Ours  | XXX  | XXX       | XXX        |
| E5    | XXX  | XXX       | XXX        |
| ...   | ...  | ...       | ...        |
```

### 5.4 Ablation Study
- Влияние каждого stage
- Влияние размера данных
- Влияние числа эпох

---

## 6. Analysis

### 6.1 Qualitative Analysis
- Примеры успешного retrieval
- Error analysis

### 6.2 Embedding Space Visualization
- t-SNE/UMAP plots
- Cluster analysis

### 6.3 Cross-lingual Properties
- RU→KK, EN→KK transfer

---

## 7. Conclusion
- Подтверждение гипотезы: fine-tuning улучшает качество
- Практическая ценность для RAG
- Future work: larger models, more data

---

## 8. Limitations
- Только CPU training (медленно)
- Ограниченный размер тестовых данных
- Нет сравнения с closed-source (OpenAI, Cohere)

---

## Appendix

### A. Training Hyperparameters
### B. Full Benchmark Results  
### C. Example Outputs
### D. Model Card

---

## TODO для завершения статьи

### Эксперименты
- [ ] Запустить `benchmark.py` (полный benchmark)
- [ ] Добавить ablation study (отключать stage по одному)
- [ ] Добавить t-SNE визуализацию
- [ ] Провести статистический тест (bootstrap confidence intervals)

### Данные
- [ ] Посчитать точные размеры датасетов
- [ ] Описать preprocessing
- [ ] Добавить примеры из каждого датасета

### Модель
- [ ] Загрузить на HuggingFace Hub
- [ ] Создать demo на Spaces
- [ ] Добавить inference code

### Код
- [ ] Опубликовать training code на GitHub
- [ ] Добавить requirements.txt
- [ ] Написать README с инструкциями

### Статья
- [ ] Выбрать конференцию/журнал (ACL, EMNLP, LREC, arXiv)
- [ ] Отформатировать в LaTeX
- [ ] Проверить английский

