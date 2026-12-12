# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.8,<4"]
# ///
"""Render the chunk-size sweep with uv run scripts/plot_prefill_pareto.py."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter


@dataclass(frozen=True)
class Result:
    chunk: str
    gap: float
    ttft: float
    throughput: float


def read_sweep(path: Path) -> dict[int, list[Result]]:
    _, _, sweep = path.read_text(encoding="utf-8").partition("\n### Chunk-size sweep\n")
    results = {}
    for line in sweep.split("\n#", 1)[0].splitlines():
        if not line.startswith("|"):
            continue
        prompt, chunk, gap, ttft, throughput = (
            cell.strip() for cell in line.strip("|").split("|")
        )
        prompt_digits = prompt.replace(",", "")
        if prompt_digits.isdigit():
            result = Result(chunk, float(gap), float(ttft), float(throughput))
            results.setdefault(int(prompt_digits), []).append(result)

    if not results:
        raise ValueError(f"No chunk-size sweep data in {path}")
    return results


def pareto_frontier(points: list[Result]) -> list[Result]:
    """Keep points with the lowest TTFT seen as the active-stream gap increases."""
    frontier = []
    for point in sorted(points, key=lambda row: (row.gap, row.ttft)):
        if not frontier or point.ttft < frontier[-1].ttft:
            frontier.append(point)
    return frontier


def main() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    sweep = read_sweep(results_dir / "results.md")
    all_points = [point for points in sweep.values() for point in points]
    throughput = [point.throughput for point in all_points]
    scale = Normalize(vmin=min(throughput), vmax=max(throughput))

    figure, axes = plt.subplots(
        1, len(sweep), sharex=True, sharey=True, squeeze=False, figsize=(11.6, 5.6)
    )
    figure.subplots_adjust(left=0.09, right=0.88, bottom=0.20, top=0.79, wspace=0.13)
    figure.text(0.09, 0.93, "Chunked prefill Pareto frontier", fontsize=21, weight="bold")
    figure.text(
        0.09, 0.878, "Llama 3.2 1B  ·  FP16  ·  RTX 4060 Laptop GPU",
        fontsize=11, color="#475569",
    )

    for axis, (prompt, points) in zip(axes[0], sorted(sweep.items()), strict=True):
        frontier = pareto_frontier(points)
        axis.plot(
            [point.gap for point in frontier], [point.ttft for point in frontier],
            color="#64748b", linewidth=1.5, zorder=2,
        )
        markers = axis.scatter(
            [point.gap for point in points], [point.ttft for point in points],
            c=[point.throughput for point in points], cmap="viridis", norm=scale,
            s=68, edgecolors=["#172033" if point in frontier else "#cbd5e1" for point in points],
            linewidths=1.2, zorder=3,
        )
        for point in points:
            whole = point.chunk == "Whole"
            axis.annotate(
                point.chunk, (point.gap, point.ttft), xytext=(0, 9) if whole else (7, 6),
                textcoords="offset points", ha="center" if whole else "left",
                fontsize=9, color="#172033",
            )

        axis.set_title(f"{prompt:,}-token prompt", loc="left", fontsize=13, weight="bold", pad=12)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(
            min(point.gap for point in all_points) * 0.82, max(point.gap for point in all_points) * 1.24
        )
        axis.set_ylim(
            min(point.ttft for point in all_points) * 0.80, max(point.ttft for point in all_points) * 1.26
        )
        axis.xaxis.set_major_locator(FixedLocator([30, 50, 100, 200, 500]))
        axis.yaxis.set_major_locator(FixedLocator([150, 250, 500, 1000, 2000]))
        for dimension in (axis.xaxis, axis.yaxis):
            dimension.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            dimension.set_minor_formatter(NullFormatter())
        axis.tick_params(which="minor", length=0)
        axis.set_axisbelow(True)
        axis.grid(which="major", color="#e2e8f0", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("New request time to first token (ms)", labelpad=9)
    figure.supxlabel("Longest pause in active stream (ms)", x=0.485, y=0.108, fontsize=11)
    bar = figure.colorbar(markers, cax=figure.add_axes([0.91, 0.20, 0.016, 0.59]))
    bar.set_label("Output tokens per second", labelpad=8)
    figure.text(
        0.09, 0.045, "Labels show chunk size in tokens. The line marks the latency frontier. Lower is better on both log axes.",
        fontsize=9.5, color="#475569",
    )
    figure.savefig(results_dir / "prefill-pareto.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
