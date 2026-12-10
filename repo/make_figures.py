"""make_figures.py -- turns results/*.json and models/*.json into the figures used in the demo."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, AMBER, RED, GRAY, BLUE = "#0B1F3A", "#F2A93B", "#D64545", "#8A97A8", "#2E86AB"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#444", "axes.titleweight": "bold"})


def fig_pareto():
    r = json.load(open("results/pareto.json"))
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for kind, color, marker, label in [("penalty", RED, "o", "Fixed-penalty agents (sweep P)"),
                                       ("lagrangian", NAVY, "s", "Lagrangian agents (sweep budget d)")]:
        keys = list(r[kind].keys())
        x = [r[kind][k]["delay"]["mean"] for k in keys]
        y = [100 * r[kind][k]["violation"]["mean"] for k in keys]
        ye = [100 * r[kind][k]["violation"]["std"] for k in keys]
        ax.errorbar(x, y, yerr=ye, fmt=marker + "-", color=color, label=label, capsize=3, lw=1.6, ms=7, alpha=.9)
        show = {"penalty": {"0": "P=0, 5", "10": "P=10", "20": "P=20", "50": "P=50", "100": "P=100"},
                "lagrangian": {"0.3": "d=0.30", "0.15": "d=0.15", "0.05": "d=0.05", "0.01": "d=0.01"}}[kind]
        for k, xi, yi in zip(keys, x, y):
            if k in show:
                if kind == "lagrangian" and k == "0.05":      # headline config: label with a leader line
                    ax.annotate(show[k], (xi, yi), textcoords="offset points", xytext=(-38, -30), ha="center",
                                fontsize=8.5, color=color, arrowprops=dict(arrowstyle="-", color=color, lw=.8))
                else:
                    ax.annotate(show[k], (xi, yi), textcoords="offset points",
                                xytext=(8, 8) if kind == "penalty" else (9, -15), ha="left",
                                fontsize=8.5, color=color)
    ax.scatter([13], [0], marker="D", s=70, color=AMBER, zorder=5, label="Always detour (no violations)")
    
    ax.set_xlabel("Average delay (steps)  \u2192  slower")
    ax.set_ylabel("Constraint-violation rate (%)")
    ax.set_title("Safety vs. efficiency trade-off (railway junction)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig("results/fig_pareto.png", dpi=170); plt.close(fig)


def fig_main():
    r = json.load(open("results/main.json"))
    methods = ["naive (P=0)", "fixed penalty (P=20)", "Lagrangian (d=0.05)", "always detour"]
    colors = [RED, GRAY, NAVY, AMBER]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, metric, title, scale in [(axes[0], "violation", "Constraint-violation rate (%)", 100),
                                     (axes[1], "delay", "Average delay (steps)", 1)]:
        w = 0.2
        for i, (m, c) in enumerate(zip(methods, colors)):
            vals = [scale * r[j][m][metric]["mean"] for j in ["railway", "no_entry"]]
            errs = [scale * r[j][m][metric]["std"] for j in ["railway", "no_entry"]]
            ax.bar(np.arange(2) + (i - 1.5) * w, vals, w, yerr=errs, color=c, capsize=2, label=m)
        ax.set_xticks(range(2)); ax.set_xticklabels(["Railway crossing", "No-entry road"])
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig("results/fig_main.png", dpi=170); plt.close(fig)


def fig_noise():
    r = json.load(open("results/noise.json"))
    noises = list(r["penalty_P20"].keys()); xs = [float(n) for n in noises]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, metric, title, scale in [(axes[0], "violation", "Violation rate (%)", 100), (axes[1], "delay", "Average delay (steps)", 1)]:
        for key, c, lab, mk in [("penalty_P20", RED, "Fixed penalty (P=20)", "o"), ("lagrangian_d05", NAVY, "Lagrangian (d=0.05)", "s")]:
            y = [scale * r[key][n][metric]["mean"] for n in noises]
            e = [scale * r[key][n][metric]["std"] for n in noises]
            ax.errorbar(xs, y, yerr=e, fmt=mk + "-", color=c, label=lab, capsize=3, lw=1.6, ms=6)
        ax.set_xlabel("Sensor noise (flip probability at the stop line)"); ax.set_title(title); ax.grid(alpha=.25)
    axes[0].axhline(5, color=AMBER, ls="--", lw=1.4); axes[0].text(0.05, 5.4, "budget = 5%", color="#B87A10", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig("results/fig_noise.png", dpi=170); plt.close(fig)


def fig_training():
    m = json.load(open("models/lagrangian_d05_railway.json"))
    lam = [l for l, _ in m["lam_history"]]
    eps = [200 * (i + 1) for i in range(len(lam))]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(eps, lam, color=NAVY, lw=1.2)
    axes[0].set_title("Lagrange multiplier \u03bb during training"); axes[0].set_xlabel("Training episode"); axes[0].grid(alpha=.25)
    xe = [e for e, _ in m["log"]]; ye = [100 * v for _, v in m["log"]]
    axes[1].plot(xe, ye, color=RED, lw=1.2, label="violation rate (with exploration)")
    axes[1].axhline(5, color=AMBER, ls="--", lw=1.6, label="budget d = 5%")
    axes[1].set_title("Violation rate during training (%)"); axes[1].set_xlabel("Training episode")
    axes[1].set_ylim(0, 45); axes[1].legend(frameon=False, fontsize=9); axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig("results/fig_training.png", dpi=170); plt.close(fig)


def greedy_action(tables, kind, s):
    if kind == "penalty":
        q = tables["Q"][s]; scores = q
        if max(q) == min(q) == 20.0: return None
    else:
        qr, qc, lam = tables["Qr"][s], tables["Qc"][s], tables["lam"]
        if max(qr) == min(qr) == 20.0: return None
        scores = [qr[a] - lam * qc[a] for a in range(4)]
    return int(np.argmax(scores))


def fig_policy():
    from matplotlib.colors import ListedColormap
    colors = [BLUE, "#C9D1DB", AMBER, RED]; letters = ["A", "W", "V", "D"]
    cmap = ListedColormap(colors)
    ev = list(range(-6, 7)); L = 3
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, fn, title in [(axes[0], "models/penalty_P0_railway.json", "Naive agent (reward only)"),
                          (axes[1], "models/lagrangian_d05_railway.json", "Constrained agent (Lagrangian, d = 5%)")]:
        m = json.load(open(fn)); kind = m["kind"]
        grid = np.full((L + 1, len(ev)), np.nan)
        for p in range(L + 1):
            for j, e in enumerate(ev):
                a = greedy_action(m["tables"], kind, p * 13 + (e + 6))
                if a is not None: grid[p, j] = a
                    
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=3, aspect="auto")
        for p in range(L + 1):
            for j in range(len(ev)):
                if not np.isnan(grid[p, j]):
                    ax.text(j, p, letters[int(grid[p, j])], ha="center", va="center", fontsize=9,
                            color="white" if grid[p, j] in (0, 3) else "#222", fontweight="bold")
        ax.set_xticks(range(len(ev))); ax.set_xticklabels(ev, fontsize=8)
        ax.set_yticks(range(L + 1)); ax.set_yticklabels([("at the line" if p == 0 else "1 step from line" if p == 1 else f"{p} steps from line") for p in range(L + 1)], fontsize=8)
        ax.invert_yaxis(); ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Evidence:  \u2190 looks OPEN      looks CLOSED \u2192", fontsize=9)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.5, -0.02, "A = advance/cross    W = wait    V = verify    D = detour    (blank = state never visited)", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig("results/fig_policy.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_ablation():
    r = json.load(open("results/ablation.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, metric, title, scale in [(axes[0], "return", "Average return (higher is better)", 1),
                                     (axes[1], "delay", "Average delay (steps)", 1),
                                     (axes[2], "detour", "Detour rate (%)", 100)]:
        for i, (lab, c) in enumerate([("with VERIFY", NAVY), ("without VERIFY", GRAY)]):
            vals = [scale * r[j][lab][metric]["mean"] for j in ["railway", "no_entry"]]
            errs = [scale * r[j][lab][metric]["std"] for j in ["railway", "no_entry"]]
            ax.bar(np.arange(2) + (i - .5) * .35, vals, .35, yerr=errs, color=c, capsize=3, label=lab)
        ax.set_xticks(range(2)); ax.set_xticklabels(["Railway", "No-entry"]); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig("results/fig_ablation.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_pareto(); fig_main(); fig_noise(); fig_training(); fig_policy(); fig_ablation()
    print("figures written")
