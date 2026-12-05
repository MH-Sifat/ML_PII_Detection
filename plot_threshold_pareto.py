# plot_threshold_pareto.py
"""
Generate Pareto plot: F1 vs Mean Latency from threshold sweep.
"""
import pandas as pd
import matplotlib.pyplot as plt
import json

df = pd.read_csv("threshold_sweep_results.csv")

fig, ax = plt.subplots(figsize=(10, 7))

# Scatter all configurations, colored by BERT call fraction
scatter = ax.scatter(
    df['mean_latency_ms'], df['f1'] * 100,
    c=df['bert_call_fraction'] * 100, cmap='viridis',
    s=140, edgecolor='black', linewidth=0.8, alpha=0.85, zorder=3
)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('BERT call fraction (%)', fontsize=11)

# Highlight optimal point
with open("optimal_thresholds.json") as f:
    opt = json.load(f)
ax.scatter(opt['mean_latency_ms'], opt['f1'] * 100,
           s=400, marker='*', c='red', edgecolor='black',
           linewidth=2, zorder=5, label='Optimal (max F1 < 5ms)')
ax.annotate(
    f"lower={opt['lower']:.2f}, upper={opt['upper']:.2f}\n"
    f"F1={opt['f1']*100:.2f}%, lat={opt['mean_latency_ms']:.2f}ms",
    (opt['mean_latency_ms'], opt['f1'] * 100),
    textcoords="offset points", xytext=(20, -35),
    fontsize=10, fontweight='bold',
    bbox=dict(boxstyle="round,pad=0.4", facecolor='lightyellow', edgecolor='red')
)

ax.set_xlabel("Mean Inference Latency (ms)", fontsize=13, fontweight='bold')
ax.set_ylabel("F1 Score (%)", fontsize=13, fontweight='bold')
ax.set_title("Calibrated Threshold Sweep: Accuracy vs. Latency Pareto Frontier\n"
             "(Validation set, n=10,000)",
             fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend(fontsize=11, loc='lower right')

plt.tight_layout()
plt.savefig("threshold_pareto.png", dpi=200, bbox_inches='tight')
print(" Saved: threshold_pareto.png")
plt.show()