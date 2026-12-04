"""Build the brief figures from the committed offline run in docs/results/offline_results.json.

Figures: a pipeline diagram, detection by planted issue type, and the cost of each
framework's agent loop (LLM calls and per-table latency).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
RES = HERE.parent / "results"
EDGE, FILL, GREY = "#1f4e9e", "#eef3fb", "#374151"
DPI = 300
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

ORDER = ["rules_baseline", "pydantic_ai", "crewai", "autogen"]
LABELS = {"rules_baseline": "Rules baseline", "pydantic_ai": "PydanticAI",
          "crewai": "CrewAI", "autogen": "AutoGen"}
COLORS = {"rules_baseline": "#6b7280", "pydantic_ai": "#1f4e9e", "crewai": "#d97706",
          "autogen": "#059669"}


def box(ax, x, y, w, h, title, body, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL, ec=EDGE, lw=1.1))
    ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="top", fontsize=9,
            weight="bold", color="black")
    ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=fs, color=GREY,
            linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0))


def architecture():
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    box(ax, 0.05, 2.2, 2.0, 1.6, "Synthetic tables",
        "15 encounter tables\n1,200 rows, 2 batches\nplanted issues with\nknown column + type")
    box(ax, 2.45, 2.2, 2.0, 1.6, "Toolbox",
        "8 deterministic\npandas checks\nJSON results\nsame for every auditor")
    box(ax, 4.85, 2.2, 2.55, 1.6, "Four auditors",
        "rules baseline (no model)\nPydanticAI agent\nCrewAI profiler + reviewer\n"
        "AutoGen analyst + critic")
    box(ax, 7.8, 2.2, 2.15, 1.6, "AuditReport",
        "Pydantic schema\ncolumn, issue type,\nseverity, evidence,\nsuggested fix")
    box(ax, 4.85, 0.05, 5.1, 1.45, "Evaluate against planted truth",
        "precision, recall, F1 on (column, issue type)\n"
        "bootstrap CI over tables, schema-valid rate\nlatency, LLM calls, tool calls")
    box(ax, 0.05, 0.05, 4.4, 1.45, "Delivery",
        "Jenkinsfile: ruff, pytest, offline gate,\nDocker build, Ansible deploy\n"
        "Ansible role: env file, container, /health\nGitHub Actions runs and checks both")
    arrow(ax, 2.05, 3.0, 2.45, 3.0)
    arrow(ax, 4.45, 3.0, 4.85, 3.0)
    arrow(ax, 7.4, 3.0, 7.8, 3.0)
    arrow(ax, 8.85, 2.2, 8.85, 1.5)
    arrow(ax, 1.05, 2.2, 6.0, 1.5)
    ax.text(3.2, 1.98, "ground truth", fontsize=7.4, color=GREY, style="italic", rotation=-6)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "architecture.png", dpi=DPI)
    plt.close(fig)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def detection_by_type(result):
    """Found / planted per issue type. All four auditors are identical in the offline run."""
    runs = result["runs"]["rules_baseline"]
    counts: dict[str, list[int]] = {}
    for r in runs:
        found = {tuple(t) for t in r["predicted"]}
        for col, typ in (tuple(t) for t in r["truth"]):
            c = counts.setdefault(typ, [0, 0])
            c[1] += 1
            c[0] += (col, typ) in found
    for fw in ORDER[1:]:
        same = all(sorted(map(tuple, a["predicted"])) == sorted(map(tuple, b["predicted"]))
                   for a, b in zip(runs, result["runs"][fw], strict=True))
        assert same, f"{fw} differs from the rules baseline"
    types = sorted(counts, key=lambda t: (counts[t][0] / counts[t][1], t))
    rec = [counts[t][0] / counts[t][1] for t in types]
    fig, ax = plt.subplots(figsize=(5.4, 1.85))
    y = np.arange(len(types))
    ax.barh(y, rec, color=["#9ca3af" if v < 1 else EDGE for v in rec], height=0.6)
    for yi, t in zip(y, types, strict=True):
        ax.text(1.02, yi, f"{counts[t][0]} of {counts[t][1]}", va="center", fontsize=8)
    ax.set_yticks(y, [t.replace("_", " ") for t in types], fontsize=8)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Recall (found / planted), identical for all four auditors", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)
    _style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "detection_by_type.png", dpi=DPI)
    plt.close(fig)


def loop_cost(result):
    m = result["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.15), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(ORDER))
    calls = [m[f]["llm_calls_mean"] for f in ORDER]
    axes[0].bar(x, calls, color=[COLORS[f] for f in ORDER], width=0.6)
    for xi, v in zip(x, calls, strict=True):
        axes[0].text(xi, v + 0.5, f"{v:.1f}".rstrip("0").rstrip("."), ha="center", fontsize=8)
    axes[0].set_ylabel("LLM calls per table (mean)", fontsize=8.5)
    axes[0].set_ylim(0, 26)
    axes[0].grid(axis="y", alpha=0.3)
    rng = np.random.default_rng(0)
    for xi, f in zip(x, ORDER, strict=True):
        lat = [r["latency_s"] for r in result["runs"][f]]
        jitter = rng.uniform(-0.15, 0.15, len(lat))
        axes[1].scatter(xi + jitter, lat, s=9, color=COLORS[f], alpha=0.8, lw=0)
        med = m[f]["latency_s_median"]
        axes[1].plot([xi - 0.28, xi + 0.28], [med, med], color="black", lw=1.2)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Seconds per table (log scale)", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3, which="both")
    for ax in axes:
        ax.set_xticks(x, [LABELS[f] for f in ORDER], fontsize=7.6, rotation=20, ha="right")
        _style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "loop_cost.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    data = json.loads((RES / "offline_results.json").read_text(encoding="utf-8"))
    architecture()
    detection_by_type(data)
    loop_cost(data)
