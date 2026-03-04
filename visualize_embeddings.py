"""
Visualize embedding space with t-SNE/UMAP
Generates figures for the paper
"""

import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# Load model and data
print("Loading model...")
model = SentenceTransformer('./kazakh-e5-embedding/final')

print("Loading data...")
kazqad = load_from_disk("./datasetEMBEDING/datasets/kazqad")
stsb = load_from_disk("./datasetEMBEDING/datasets/stsb-kazakh")

# Collect samples
samples = []
labels = []
colors = []

# Questions (blue)
for i in range(50):
    q = kazqad['test'][i]['question']
    samples.append('query: ' + q)
    labels.append('Question')
    colors.append('blue')

# Contexts (green)
for i in range(50):
    c = kazqad['test'][i]['context']
    samples.append('passage: ' + c)
    labels.append('Context')
    colors.append('green')

# Similar sentence pairs (red/orange)
for i in range(25):
    s1 = stsb['test'][i]['sentence1_kk']
    s2 = stsb['test'][i]['sentence2_kk']
    samples.append('query: ' + s1)
    labels.append('STS-1')
    colors.append('red')
    samples.append('passage: ' + s2)
    labels.append('STS-2')
    colors.append('orange')

print(f"Encoding {len(samples)} samples...")
embeddings = model.encode(samples, show_progress_bar=True)

print("Running t-SNE...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embeddings_2d = tsne.fit_transform(embeddings)

# Plot
plt.figure(figsize=(12, 8))

# Create scatter plots for each category
categories = ['Question', 'Context', 'STS-1', 'STS-2']
color_map = {'Question': 'blue', 'Context': 'green', 'STS-1': 'red', 'STS-2': 'orange'}

for cat in categories:
    mask = [l == cat for l in labels]
    pts = embeddings_2d[mask]
    plt.scatter(pts[:, 0], pts[:, 1], c=color_map[cat], label=cat, alpha=0.7, s=50)

# Draw lines between question-context pairs
for i in range(50):
    q_idx = i
    c_idx = 50 + i
    plt.plot([embeddings_2d[q_idx, 0], embeddings_2d[c_idx, 0]], 
             [embeddings_2d[q_idx, 1], embeddings_2d[c_idx, 1]], 
             'gray', alpha=0.2, linewidth=0.5)

plt.title('Kazakh E5 Embedding Space (t-SNE)', fontsize=14)
plt.xlabel('Dimension 1')
plt.ylabel('Dimension 2')
plt.legend()
plt.tight_layout()
plt.savefig('embedding_visualization.png', dpi=300, bbox_inches='tight')
plt.savefig('embedding_visualization.pdf', bbox_inches='tight')
print("Saved: embedding_visualization.png, embedding_visualization.pdf")

# === Comparison visualization ===
print("\nGenerating comparison plot...")

models_to_compare = {
    'Kazakh-E5 (Ours)': './kazakh-e5-embedding/final',
    'E5-base (Original)': 'intfloat/multilingual-e5-base',
}

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, (name, path) in enumerate(models_to_compare.items()):
    print(f"  Processing {name}...")
    m = SentenceTransformer(path)
    
    # Same samples
    test_samples = samples[:100]  # Questions + Contexts only
    test_labels = labels[:100]
    
    embs = m.encode(test_samples, show_progress_bar=False)
    tsne = TSNE(n_components=2, random_state=42, perplexity=20)
    embs_2d = tsne.fit_transform(embs)
    
    ax = axes[idx]
    for cat in ['Question', 'Context']:
        mask = [l == cat for l in test_labels]
        pts = embs_2d[mask]
        c = 'blue' if cat == 'Question' else 'green'
        ax.scatter(pts[:, 0], pts[:, 1], c=c, label=cat, alpha=0.7, s=50)
    
    # Lines between pairs
    for i in range(50):
        ax.plot([embs_2d[i, 0], embs_2d[50+i, 0]], 
                [embs_2d[i, 1], embs_2d[50+i, 1]], 
                'gray', alpha=0.2, linewidth=0.5)
    
    ax.set_title(name, fontsize=12)
    ax.legend()
    del m

plt.suptitle('Comparison: Question-Context Clustering', fontsize=14)
plt.tight_layout()
plt.savefig('embedding_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('embedding_comparison.pdf', bbox_inches='tight')
print("Saved: embedding_comparison.png, embedding_comparison.pdf")

print("\n✅ Visualization complete!")

