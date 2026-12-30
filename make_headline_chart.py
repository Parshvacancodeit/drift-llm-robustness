"""Draws results/headline.png from results/preds: accuracy on original vs most casual wording, per model size."""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SIZES = ["0.5b", "1.5b", "3b", "7b", "14b", "32b", "72b"]
INK, MUTED, GRID, ORIG, CASUAL = "#0b0b0b", "#52514e", "#e1e0d9", "#898781", "#2a78d6"

rows = []
for s in SIZES:
    d = pd.read_json(f"results/preds/qwen2.5-{s}__zero.jsonl.gz", lines=True)
    rows.append((s, 100 * d[d.level == "L0"].correct.mean(), 100 * d[d.level == "L3"].correct.mean()))

plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(9, 4.9), dpi=200)
for i, (s, a, b) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([b, a], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
    ax.scatter(a, y, s=95, color=ORIG, zorder=3, edgecolor="white", linewidth=1.5)
    ax.scatter(b, y, s=95, color=CASUAL, zorder=3, edgecolor="white", linewidth=1.5)
    ax.text(a + 1.2, y, f"{a:.0f}", va="center", color=MUTED, fontsize=10.5)
    ax.text(b - 1.2, y, f"{b:.0f}", va="center", ha="right", color=INK, fontsize=10.5, fontweight="bold")
    ax.text(104.5, y, f"-{a - b:.1f}", va="center", ha="right", color=INK, fontsize=10.5)
ax.axvline(50, color=MUTED, lw=1, ls=(0, (2, 3)))
ax.text(50.6, -0.72, "guessing", color=MUTED, fontsize=9.5)
ax.text(104.5, 6.62, "points lost", ha="right", color=MUTED, fontsize=9.5)
a, b = rows[-1][1], rows[-1][2]
ax.text(rows[0][1], 6.36, "original wording", ha="center", color=MUTED, fontsize=9.5)
ax.text(rows[0][2], 6.36, "casual wording", ha="center", color=MUTED, fontsize=9.5)
ax.set_yticks(range(len(rows)), [f"Qwen2.5 {s.upper()}" for s, *_ in rows][::-1], color=INK, fontsize=10.5)
ax.set_xticks([50, 60, 70, 80, 90, 100], ["50%", "60%", "70%", "80%", "90%", "100%"], color=MUTED, fontsize=9.5)
ax.set_xlim(48, 105); ax.set_ylim(-0.95, 7)
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.suptitle("Every model size gets worse when people write casually", x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.02, 0.9, "Share of 360 implied yes/no answers read correctly, same meaning in both versions", color=MUTED, fontsize=10.5)
fig.subplots_adjust(left=0.15, right=0.98, top=0.86, bottom=0.08)
fig.savefig("results/headline.png", facecolor="white")
