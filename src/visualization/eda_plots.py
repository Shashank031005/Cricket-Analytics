import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = {"inn1": "#1f77b4", "inn2": "#ff7f0e", "good": "#2ca02c", "bad": "#d62728", "neutral": "#7f7f7f"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path.name


def bar(rows, x, y, title, xl, yl, path, color=C["inn1"], rot=0):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df[x].astype(str), df[y], color=color)
    ax.set(title=title, xlabel=xl, ylabel=yl)
    ax.tick_params(axis="x", rotation=rot)
    return _save(fig, path)


def lines(df, x, ys, labels, title, xl, yl, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for y, lab in zip(ys, labels):
        ax.plot(df[x], df[y], marker="o", ms=3, label=lab)
    ax.set(title=title, xlabel=xl, ylabel=yl)
    ax.legend()
    return _save(fig, path)


def score_hist(h, title, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, color in (("1", C["inn1"]), ("2", C["inn2"])):
        if k in h:
            e = np.array(h[k]["edges"])
            ax.bar(e[:-1], h[k]["counts"], width=np.diff(e), align="edge", alpha=0.55, color=color, label=f"Innings {k}")
    ax.set(title=title, xlabel="Innings total (runs)", ylabel="Innings")
    ax.legend()
    return _save(fig, path)


def over_plot(rows, title, path):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, color in ((1, C["inn1"]), (2, C["inn2"])):
        g = df[df.innings == k]
        ax.plot(g.over, g.runs, color=color, marker="o", ms=3, label=f"Innings {k}")
    ax.set(title=title, xlabel="Over", ylabel="Mean runs per over")
    ax.legend()
    return _save(fig, path)


def phase_plot(rows, title, path):
    df = pd.DataFrame(rows)
    df = df[df.phase != "other"]
    piv = df.pivot(index="phase", columns="innings", values="run_rate").reindex(["powerplay", "middle", "death"])
    fig, ax = plt.subplots(figsize=(7, 4))
    piv.plot.bar(ax=ax, color=[C["inn1"], C["inn2"]], rot=0)
    ax.set(title=title, xlabel="Phase", ylabel="Run rate (runs per over)")
    ax.legend(["Innings 1", "Innings 2"])
    return _save(fig, path)


def chase_plot(rows, title, path):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df.tbin, df.rate * 100, marker="o", color=C["good"])
    ax.axhline(50, color=C["neutral"], ls="--", lw=1)
    for r in df.itertuples():
        ax.annotate(int(r.n), (r.tbin, r.rate * 100), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set(title=title, xlabel="Target (lower bound of bin, runs)", ylabel="Chase success (%)", ylim=(0, 100))
    return _save(fig, path)
