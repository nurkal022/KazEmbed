"""
Generate all figures for the KazEmbed paper.
Run after training completes to get actual values.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# Style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16

OUTPUT_DIR = "figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== Figure 1: Main Results Bar Chart ==========
def fig1_main_results():
    models = ['LaBSE', 'MPNet', 'E5-base', 'KazEmbed-V5', 'KazEmbed-V6', 'E5-large']
    hits1 = [48, 53, 71, 72, 80, 85]  # UPDATE after benchmark
    colors = ['#95a5a6', '#95a5a6', '#3498db', '#3498db', '#e74c3c', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, hits1, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, hits1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax.set_ylabel('Hits@1 (%)')
    ax.set_title('Retrieval Performance on KazQAD (Hard Negatives)')
    ax.set_ylim(0, 100)
    ax.axhline(y=80, color='#e74c3c', linestyle='--', alpha=0.5, label='KazEmbed-V6')
    
    # Highlight our model
    bars[4].set_hatch('///')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig1_main_results.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{OUTPUT_DIR}/fig1_main_results.pdf', bbox_inches='tight')
    print("✓ Figure 1: Main results saved")
    plt.close()

# ========== Figure 2: Training Loss Curve ==========
def fig2_loss_curve():
    # Placeholder - replace with actual training logs
    steps = np.arange(0, 6500, 100)
    
    # Simulated loss curve (replace with actual)
    loss_phase1 = 5.0 * np.exp(-steps / 2000) + 1.5 + np.random.normal(0, 0.1, len(steps))
    loss_phase1 = np.clip(loss_phase1, 1.2, 5.5)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, loss_phase1, color='#e74c3c', linewidth=2, label='Training Loss')
    
    # Mark phases
    ax.axvline(x=6100, color='gray', linestyle='--', alpha=0.7)
    ax.text(3000, 4.5, 'Phase 1: Triplet Loss', fontsize=12, ha='center')
    ax.text(6100, 4.5, 'Phase 2', fontsize=10, ha='left')
    
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Loss')
    ax.set_title('KazEmbed-V6 Training Dynamics')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig2_loss_curve.png', dpi=300, bbox_inches='tight')
    print("✓ Figure 2: Loss curve saved")
    plt.close()

# ========== Figure 3: Ablation Study ==========
def fig3_ablation():
    versions = ['Baseline', 'V1\n(+SNLI)', 'V2\n(-SNLI)', 'V3\n(All,1ep)', 'V4\n(All,3ep)', 'V5\n(Retrieval)', 'V6\n(HardNeg)']
    hits1 = [71, 65, 70, 71, 58, 72, 80]  # UPDATE
    mrr = [0.818, 0.752, 0.801, 0.815, 0.689, 0.835, 0.870]  # UPDATE
    
    x = np.arange(len(versions))
    width = 0.35
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Hits@1 bars
    bars1 = ax1.bar(x - width/2, hits1, width, label='Hits@1 (%)', color='#3498db', edgecolor='black')
    ax1.set_ylabel('Hits@1 (%)', color='#3498db')
    ax1.set_ylim(50, 90)
    ax1.tick_params(axis='y', labelcolor='#3498db')
    
    # MRR line
    ax2 = ax1.twinx()
    line = ax2.plot(x, mrr, 'o-', color='#e74c3c', linewidth=2, markersize=10, label='MRR')
    ax2.set_ylabel('MRR', color='#e74c3c')
    ax2.set_ylim(0.6, 1.0)
    ax2.tick_params(axis='y', labelcolor='#e74c3c')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(versions)
    ax1.set_title('Ablation Study: Impact of Training Strategies')
    
    # Highlight best
    bars1[-1].set_color('#2ecc71')
    bars1[-1].set_hatch('///')
    
    fig.legend(loc='upper left', bbox_to_anchor=(0.12, 0.88))
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig3_ablation.png', dpi=300, bbox_inches='tight')
    print("✓ Figure 3: Ablation saved")
    plt.close()

# ========== Figure 4: Hard Negatives vs Random ==========
def fig4_hard_vs_random():
    metrics = ['Hits@1', 'Hits@5', 'MRR']
    random_neg = [92, 99, 0.95]  # With random negatives (easy)
    hard_neg = [80, 97, 0.87]    # With hard negatives (realistic)
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, random_neg, width, label='Random Negatives', color='#95a5a6')
    bars2 = ax.bar(x + width/2, hard_neg, width, label='Hard Negatives (Ours)', color='#e74c3c')
    
    ax.set_ylabel('Score')
    ax.set_title('Evaluation Protocol Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    # Add note
    ax.text(1, 0.15, 'Random negatives overestimate\nmodel performance', 
            ha='center', fontsize=10, style='italic', color='gray')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig4_hard_vs_random.png', dpi=300, bbox_inches='tight')
    print("✓ Figure 4: Hard vs Random saved")
    plt.close()

# ========== Figure 5: Model Size vs Performance ==========
def fig5_pareto():
    models = ['LaBSE', 'MPNet', 'E5-base', 'KazEmbed-V6', 'E5-large']
    params = [471, 278, 278, 278, 560]
    hits1 = [48, 53, 71, 80, 85]
    colors = ['#95a5a6', '#95a5a6', '#3498db', '#e74c3c', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for i, (m, p, h, c) in enumerate(zip(models, params, hits1, colors)):
        size = 300 if m == 'KazEmbed-V6' else 150
        ax.scatter(p, h, s=size, c=c, edgecolors='black', linewidth=2, zorder=5)
        
        # Label offset
        offset = (10, 5) if m != 'KazEmbed-V6' else (10, -15)
        ax.annotate(m, (p, h), xytext=offset, textcoords='offset points', fontsize=11)
    
    # Pareto frontier
    ax.plot([278, 278, 560], [80, 80, 85], 'r--', alpha=0.5, linewidth=2)
    
    ax.set_xlabel('Parameters (M)')
    ax.set_ylabel('Hits@1 (%)')
    ax.set_title('Efficiency vs Performance Trade-off')
    ax.set_xlim(200, 650)
    ax.set_ylim(40, 95)
    
    # Add annotation
    ax.annotate('KazEmbed-V6: Best\nperformance at\n278M params', 
                xy=(278, 80), xytext=(350, 60),
                fontsize=10, ha='left',
                arrowprops=dict(arrowstyle='->', color='#e74c3c'))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig5_pareto.png', dpi=300, bbox_inches='tight')
    print("✓ Figure 5: Pareto curve saved")
    plt.close()

# ========== Figure 6: Per-Category Performance ==========
def fig6_categories():
    categories = ['History', 'Geography', 'Science', 'Culture', 'Politics']
    baseline = [68, 72, 65, 70, 74]
    kazembed = [78, 82, 75, 80, 84]
    
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, baseline, width, label='E5-base', color='#3498db')
    bars2 = ax.bar(x + width/2, kazembed, width, label='KazEmbed-V6', color='#e74c3c')
    
    ax.set_ylabel('Hits@1 (%)')
    ax.set_title('Performance by Question Category')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(50, 100)
    
    # Add improvement labels
    for i, (b, k) in enumerate(zip(baseline, kazembed)):
        ax.text(i + width/2, k + 1, f'+{k-b}%', ha='center', fontsize=10, color='green')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig6_categories.png', dpi=300, bbox_inches='tight')
    print("✓ Figure 6: Categories saved")
    plt.close()

# ========== Generate All ==========
if __name__ == "__main__":
    print("\n" + "="*50)
    print("Generating figures for KazEmbed paper...")
    print("="*50 + "\n")
    
    fig1_main_results()
    fig2_loss_curve()
    fig3_ablation()
    fig4_hard_vs_random()
    fig5_pareto()
    fig6_categories()
    
    print("\n" + "="*50)
    print(f"All figures saved to: {OUTPUT_DIR}/")
    print("="*50)
    print("\n⚠️  UPDATE values in this script after training!")

