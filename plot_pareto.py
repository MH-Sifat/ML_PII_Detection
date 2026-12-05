# plot_pareto.py
"""
Pareto curve: F1 vs Mean Latency for all pipeline configurations.
"""
import pandas as pd
import matplotlib.pyplot as plt

data = [
    {"Config": "Regex only", "F1": 0.0, "Latency": 0.05},
    {"Config": "Regex + LR", "F1": 23.53, "Latency": 0.50},
    {"Config": "Baseline cascade (v1)", "F1": 23.53, "Latency": 1.61},
    {"Config": "CAAC (trigger only)", "F1": 47.52, "Latency": 9.53},
    {"Config": "CAAC (trigger + calibrated)", "F1": 79.14, "Latency": 8.96},
    {"Config": "CAAC (trigger + uncalibrated)", "F1": 86.11, "Latency": 10.19},
]
df = pd.DataFrame(data).sort_values("Latency")

fig, ax = plt.subplots(figsize=(10, 6.5))
colors = ["#95A5A6", "#F39C12", "#E74C3C", "#3498DB", "#2ECC71", "#8E44AD"]

for i, row in enumerate(df.itertuples()):
    ax.scatter(row.Latency, row.F1, s=250, c=colors[i], zorder=3,
               edgecolor="black", linewidth=1.5, label=row.Config)
    ax.annotate(row.Config, (row.Latency, row.F1),
                textcoords="offset points", xytext=(10, 8),
                fontsize=9.5, fontweight="bold")

ax.plot(df["Latency"], df["F1"], "--", color="gray", alpha=0.5, zorder=1)
ax.set_xlabel("Mean Inference Latency (ms)", fontsize=13, fontweight="bold")
ax.set_ylabel("F1 Score (%)", fontsize=13, fontweight="bold")
ax.set_title("Pareto Frontier: Accuracy vs. Latency\n"
             "(Truly-Hard Implicit-PII Benchmark, n=148)",
             fontsize=13, fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
ax.set_ylim(0, 100)
ax.set_xlim(-0.5, 12)

plt.tight_layout()
plt.savefig("pareto_final.png", dpi=200, bbox_inches="tight")
print(" Saved: pareto_final.png")
plt.show()