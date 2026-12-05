"""Rules versus agents, per tier and per model: the headline comparison.

``run_comparison`` scores the rules baseline once per tier (it makes no model calls)
and each agent framework once per (tier, model). Finished runs are appended to
per-model JSON-lines files and every model response to a per-model response cache,
both under ``cache_dir``, so the comparison can be built up across several
invocations (and several days of free-tier quota) and rebuilt later for free.

Outputs, written to ``out_dir``:

* ``comparison.json``: suite description, per-tier metrics for the baseline and for
  each (model, framework), and completion status.
* ``comparison_runs.csv``: one row per audit, the input to the R figures.
* ``comparison.md``: the tables quoted in the README.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .evaluate import FRAMEWORKS, PRICES_PER_MTOK, TIERS, evaluate

AGENTS = [f for f in FRAMEWORKS if f != "rules_baseline"]
RUN_FIELDS = ["tier", "model", "framework", "dataset", "severity", "run", "valid", "error_kind",
              "tp", "fp", "fn", "llm_calls", "input_tokens", "output_tokens", "model_seconds",
              "latency_s", "cost_usd", "tool_calls", "found_types"]


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model).strip("_")


def run_comparison(models: list[str], tiers: list[str] | None = None,
                   frameworks: list[str] | None = None, runs: int = 1, replicates: int = 1,
                   n_clean: int = 1, n_rows: int = 1200, seed: int = 7,
                   datasets: list[str] | None = None, cache_dir: str | Path = "docs/results/cache",
                   out_dir: str | Path = "docs/results", replay_only: bool = False,
                   n_boot: int = 2000, verbose: bool = False,
                   write: bool = True) -> dict[str, Any]:
    tiers = tiers or TIERS
    agents = [f for f in (frameworks or AGENTS) if f != "rules_baseline"]
    cache = Path(cache_dir)
    suite_kw = dict(seed=seed, replicates=replicates, n_clean=n_clean, n_rows=n_rows,
                    n_boot=n_boot, verbose=verbose)
    out: dict[str, Any] = {
        "suite": {**{k: v for k, v in suite_kw.items() if k not in ("n_boot", "verbose")},
                  "runs_per_table": runs},
        "models": models, "frameworks": agents,
        "prices_usd_per_mtok": {m: PRICES_PER_MTOK.get(m) for m in models},
        "tiers": {},
    }
    rows: list[dict[str, Any]] = []
    for tier in tiers:
        sel = None
        if datasets:
            sel = [d for d in datasets if d.startswith("sem_") == (tier == "semantic")]
        base = evaluate(mode="offline", frameworks=["rules_baseline"], tier=tier,
                        datasets=sel, **suite_kw)
        entry: dict[str, Any] = {
            "datasets": base["suite"]["datasets"], "n_planted": base["suite"]["n_planted"],
            "rules_baseline": base["metrics"]["rules_baseline"], "models": {},
        }
        for r in base["runs"]["rules_baseline"]:
            rows.append({**r, "model": "none"})
        for model in models:
            res = evaluate(mode="groq", frameworks=agents, model=model, tier=tier, runs=runs,
                           datasets=sel, cache=cache / f"runs_{slug(model)}.jsonl",
                           llm_cache=cache / f"llm_{slug(model)}.jsonl",
                           replay_only=replay_only, **suite_kw)
            entry["models"][model] = {
                "metrics": res["metrics"], "partial": res["partial"],
                "complete_datasets": res["complete_datasets"],
                "stopped_reason": res["stopped_reason"],
            }
            for recs in res["runs"].values():
                rows.extend({**r, "model": model} for r in recs)
        out["tiers"][tier] = entry
    out["complete"] = all(not m["partial"] for t in out["tiers"].values()
                          for m in t["models"].values())
    if write:
        write_comparison(out, rows, out_dir)
    out["_rows"] = rows
    return out


def write_comparison(result: dict[str, Any], rows: list[dict[str, Any]],
                     out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, indent=2) + "\n")
    with (out / "comparison_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RUN_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "found_types": ";".join(r.get("found_types") or [])})
    (out / "comparison.md").write_text(to_markdown(result))


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def to_markdown(result: dict[str, Any]) -> str:
    lines = ["# Rules versus agents, by tier", ""]
    s = result["suite"]
    lines.append(f"Suite per tier: {s['replicates']} table(s) per severity plus {s['n_clean']} "
                 f"clean, {s['n_rows']} rows each, seed {s['seed']}, {s['runs_per_table']} "
                 f"run(s) per table and agent.")
    if not result.get("complete"):
        lines += ["", "**Partial: some (model, tier) runs have not finished.**"]
    head = ("| Auditor | Model | Precision | Recall | F1 (95% CI) | Schema failures | "
            "Clean-table false alarms | LLM calls | Tokens in / out | Model s | Cost per "
            "table (USD) |")
    for tier, t in result["tiers"].items():
        lines += ["", f"## {tier.capitalize()} tier ({len(t['datasets'])} tables, "
                      f"{t['n_planted']} planted issues)", "", head, "|---" * 11 + "|"]
        entries = [("rules_baseline", "none", t["rules_baseline"])]
        for model, m in t["models"].items():
            entries += [(fw, model, mm) for fw, mm in m["metrics"].items()]
        for fw, model, m in entries:
            ci = m["ci95"]["f1"]
            toks = ("0 / 0" if fw == "rules_baseline" else
                    f"{_f(m['input_tokens_mean'], 0)} / {_f(m['output_tokens_mean'], 0)}")
            cost = "0" if fw == "rules_baseline" else _f(m["cost_usd_mean"], 4)
            lines.append(
                f"| {fw} | {model} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} ({ci[0]:.3f} to {ci[1]:.3f}) | {m['schema_failure_rate']:.2f} | "
                f"{m['clean_false_alarms_mean']} | {_f(m['llm_calls_mean'], 1)} | {toks} | "
                f"{_f(m['model_seconds_median'], 1)} | {cost} |")
        types = sorted({k for _, _, m in entries for k in m["recall_by_issue_type"]})
        lines += ["", "Recall by issue type", "",
                  "| Auditor | Model | " + " | ".join(types) + " |",
                  "|---" * (len(types) + 2) + "|"]
        for fw, model, m in entries:
            lines.append(f"| {fw} | {model} | " + " | ".join(
                _f(m["recall_by_issue_type"].get(k), 2) for k in types) + " |")
    return "\n".join(lines) + "\n"
