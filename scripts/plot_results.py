"""Render the main README figure from the checked evaluation records."""

from statistics import mean, stdev

import matplotlib.pyplot as plt
from verify_results import MODELS, ROOT, SEEDS, verify


def main():
    results = verify()
    descriptions = (
        "BM25",
        "Frozen reranker",
        "Weighted pooling",
        "Stop-gradient",
        "Joint training",
    )
    ink, muted, teal = "#132943", "#4C637C", "#00786E"
    figure = plt.figure(figsize=(10, 3.65), facecolor="white")
    axis = figure.add_axes([0.31, 0.15, 0.46, 0.65])
    axis.set(xlim=(55, 73), ylim=(-0.5, 4.5), yticks=[], xticks=[56, 60, 64, 68, 72])
    axis.tick_params(axis="x", colors=muted, labelsize=10, length=0, pad=6)
    axis.spines[:].set_visible(False)
    axis.grid(axis="x", color="#DFE7F0", linewidth=0.8)
    figure.text(
        0.032, 0.891, "Verdict prediction on ViFactCheck", weight="bold", size=16, color=ink
    )
    figure.text(
        0.966, 0.897, "PhoBERT-base   /   3 training seeds", ha="right", size=11, color=muted
    )
    transform = axis.get_yaxis_transform()
    for x, heading in ((-0.60, "CONFIGURATION"), (0, "TEST MACRO-F1 (%)"), (1.10, "MEAN ± SD")):
        axis.text(x, 4.7, heading, transform=transform, weight="bold", size=9, color=muted)
    for i, (name, description) in enumerate(zip(MODELS, descriptions)):
        y = 4 - i
        values = [100 * results["phobert", seed, name][0] for seed in SEEDS]
        avg, sd = mean(values), stdev(values)
        best = name == "M2"
        color = teal if best else ink
        if best:
            axis.axhspan(
                -0.46, 0.46, xmin=-0.625, xmax=1.45, color="#E1F5F0", clip_on=False, zorder=-3
            )
        axis.text(
            -0.60, y, name, transform=transform, va="center", color=color, weight="bold", size=12
        )
        axis.text(-0.47, y, description, transform=transform, va="center", color=color, size=11)
        axis.errorbar(
            avg,
            y,
            xerr=sd,
            fmt="o",
            markersize=10,
            capsize=5,
            capthick=2,
            color=teal if best else "#376399",
            elinewidth=2.5,
            markeredgecolor="white",
        )
        axis.text(
            1.10,
            y,
            f"{avg:.2f} ± {sd:.2f}",
            transform=transform,
            va="center",
            color=color,
            weight="bold" if best else "normal",
            size=12,
        )
    target = ROOT.parent / "docs/figures/results.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
