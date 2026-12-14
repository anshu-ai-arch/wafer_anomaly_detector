"""Figures for the evaluation report, drawn from the saved result files (runs locally)."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT = R.parent / "reports" / "figures"
BLUE, ORANGE, AQUA, TEXT, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
acc = lambda folder, arm: json.load(open(R / folder / "results.json"))["arms"][f"{arm}_test"]["accuracy"]


def style(ax, title):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def label_efficiency():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)
    sem = {1: "sem_shots/shots1", 2: "sem_shots/shots2", 5: "sem_agent", 10: "sem_shots/shots10"}
    wm = {1: "wm_shots/shots1", 2: "wm_shots/shots2", 5: "wm_agent_r4", 10: "wm_shots/shots10"}
    for ax, folders, title, lim in ((axes[0], sem, "SEM images (Carinthia-S, 4 classes)", (0.7, 1.0)), (axes[1], wm, "Wafer maps (WM-811K, 9 classes)", (0.25, 0.75))):
        ks = sorted(folders)
        for arm, name, col, up in (("V4", "Agent (VLM + cards + examples)", BLUE, True), ("D", "DINOv2 nearest example (no VLM)", ORANGE, False)):
            ys = [acc(folders[k], arm) for k in ks]
            ax.plot(range(len(ks)), ys, color=col, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=name)
            for i in (0, len(ks) - 1):
                ax.annotate(f"{ys[i]:.0%}", (i, ys[i]), xytext=(0, 8 if up else -14), textcoords="offset points", ha="center", color=MUTED, fontsize=8)
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_ylim(*lim); ax.set_xlim(-0.5, len(ks) - 0.3)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.set_xlabel("example images per class given to the labeler")
        style(ax, title)
    axes[0].set_ylabel("test accuracy")
    fig.suptitle("Test accuracy by number of example images per class", x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "label_efficiency.png", dpi=170); plt.close(fig)


def context_formats():
    r = json.load(open(R / "context_formats" / "results.json"))["arms"]
    items = [("C0", "Class names only"), ("C2", "Document text"), ("C3", "Defect Cards (hand-written)"), ("C3L", "Defect Cards (written by the VLM)"),
             ("C1", "Document pages as pictures"), ("C4", "Cards + example images"), ("C4a", "Cards + examples with box and arrow"),
             ("C4c", "Cards + examples cropped to defect"), ("C5", "Cards + examples + reject examples")]
    vals = [r[f"{k}_test"]["accuracy"] for k, _ in items]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.barh(range(len(items)), vals, color=BLUE, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.1%}", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for _, n in items], color=TEXT); ax.invert_yaxis()
    ax.set_xlim(0.7, 0.97); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.set_xlabel("test accuracy (axis starts at 70%)")
    fig.suptitle("SEM test accuracy by form of the definition context (371 images, no shortlist)", x=0.01, ha="left", color=TEXT, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(OUT / "context_formats.png", dpi=170); plt.close(fig)


def ladder():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    steps = [("Names only,\nraw picture", 0.138), ("+ Defect Cards,\nraw picture", 0.144), ("Names only,\ncleaned picture", acc("wm_agent_r4", "V0")),
             ("+ Defect Cards", acc("wm_agent_r4", "V1")), ("+ 5 examples\nper class", acc("wm_agent_r4", "V2")),
             ("+ hybrid with\nDINOv2", json.load(open(R / "wm_agent_r4" / "confidence.json"))["H(V2+D)"]["accuracy"])]
    ax.bar(range(len(steps)), [v for _, v in steps], color=BLUE, width=0.6)
    for i, (_, v) in enumerate(steps):
        ax.text(i, v + 0.012, f"{v:.1%}", ha="center", color=TEXT, fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)
    base = acc("wm_agent_r4", "D")
    ax.axhline(base, color=ORANGE, linewidth=2, zorder=1); ax.text(-0.45, base + 0.02, f"DINOv2 nearest example, same 5 examples: {base:.1%}", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(steps))); ax.set_xticklabels([n for n, _ in steps], color=TEXT, fontsize=8.5)
    ax.set_ylim(0, 0.8); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.set_ylabel("test accuracy")
    style(ax, "Wafer maps: test accuracy as context is added (WM-811K, 1,614 images)")
    fig.tight_layout(); fig.savefig(OUT / "wafer_ladder.png", dpi=170); plt.close(fig)


label_efficiency(); context_formats(); ladder()
print("figures written to", OUT)
