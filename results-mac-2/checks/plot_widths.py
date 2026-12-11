"""Render width-sweep.png with the Mac's separate Matplotlib installation."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (0.5, 0.7, 0.85, 1.0, 1.2, 1.4)
STYLES = {14: ("#166B9B", "o", "-"), 16: ("#AD4E15", "s", "--")}


def main():
    sets = {degree: {} for degree in STYLES}
    with (ROOT / "results.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            degree, setup = int(row["degree"]), row["setup"]
            if float(row["ψ"]) != 0.9 or degree not in sets:
                continue
            if setup != "default" and not setup.startswith("eps"):
                continue
            width = 1.0 if setup == "default" else float(setup[3:])
            if width in WIDTHS:
                sets[degree][width] = (float(row["gap %"]), row["converged (yes/no)"] == "yes")
    if not any(sets.values()):
        raise SystemExit("No completed sweep rows at ψ = 0.9")

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.set_title("Quintic peak sensitivity to enrichment width at ψ = 0.9", loc="left",
                 fontsize=15, fontweight="semibold", pad=14)
    ax.set_xlabel("Enrichment width factor", fontsize=11)
    ax.set_ylabel("Fitted peak gap to prediction (%)", fontsize=11)
    ax.set_xticks(WIDTHS, [f"{w:g}" for w in WIDTHS])
    ax.set_xlim(0.46, 1.44)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(axis="y", color="#dce0e4", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9fa8b0")
    ax.tick_params(color="#9fa8b0", labelsize=10)
    ax.axhline(0, color="#535b63", linewidth=1.05, zorder=2)
    ax.annotate("Exact-period prediction", xy=(0.99, 0), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color="#505860", bbox=dict(facecolor="white", edgecolor="none", pad=0.4))

    handles = []
    open_markers = False
    for degree, records in sets.items():
        if not records:
            continue
        color, marker, style = STYLES[degree]
        # A missing width breaks the line between neighboring sampled widths.
        ys = [records[w][0] if w in records else float("nan") for w in WIDTHS]
        ax.plot(WIDTHS, ys, color=color, linestyle=style, linewidth=1.55, zorder=3)
        handles.append(Line2D([], [], color=color, linestyle=style, marker=marker,
                              linewidth=1.55, markersize=6.7, label=f"Degree {degree}"))
        for w, (gap, converged) in records.items():
            ax.plot(w, gap, marker=marker, markersize=7.0, markeredgewidth=1.65,
                    markeredgecolor=color, markerfacecolor=color if converged else "white",
                    linestyle="none", zorder=4)
            open_markers |= not converged
    if open_markers:
        handles.append(Line2D([], [], color="#40484f", marker="o", markerfacecolor="white",
                              markeredgewidth=1.65, linestyle="none", markersize=7,
                              label="Loss criterion unmet"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5)
    ax.margins(y=0.15)
    with NamedTemporaryFile(dir=ROOT, prefix=".width-sweep.", suffix=".png", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        fig.savefig(path, dpi=180, facecolor="white")
        path.replace(ROOT / "width-sweep.png")
    finally:
        path.unlink(missing_ok=True)
        plt.close(fig)
    print(", ".join(f"{len(s)} degree-{k} records" for k, s in sets.items()))


if __name__ == "__main__":
    main()
