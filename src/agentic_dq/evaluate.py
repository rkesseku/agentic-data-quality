"""Score every auditor against the planted ground truth.

An issue counts as found when the report contains the same ``(column,
issue_type)`` pair as a planted issue. Precision, recall and F1 are micro
averages over the whole suite, with percentile bootstrap intervals that
resample tables. A run that raises or returns output that does not validate
as an :class:`AuditReport` counts as schema-invalid and contributes no
predictions (so its planted issues become misses).

Two tiers are scored separately. The structural tier (``datasets.py``) plants
issues that fixed thresholds expose. The semantic tier (``semantic.py``) plants
issues that only cross-field reasoning or clinical knowledge reveals.

In groq mode every model request goes through :class:`~agentic_dq.llm_proxy.GroqProxy`,
which caches responses, rate-limits, and counts calls, tokens and upstream seconds per
audit in the same way for all three frameworks.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .agents import AUDITORS, run_auditor
from .datasets import Dataset, benchmark_suite
from .llm_proxy import QUOTA_MESSAGE, TOO_LARGE_MESSAGE

FRAMEWORKS = ["rules_baseline", "pydantic_ai", "crewai", "autogen"]
TIERS = ["structural", "semantic"]

# One dataset per severity plus a clean control. Small enough for a free-tier Groq key,
# which allows about 200,000 tokens a day (a single agent run uses roughly 30,000).
PILOT_DATASETS = ["low_00", "medium_00", "high_00", "clean_00"]

# Groq on-demand list prices in USD per million tokens (input, output), as published in
# GroqCloud's model documentation in December 2026. Used only for the cost estimate; the
# free-tier runs themselves cost nothing. Cached-input discounts are ignored.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}

_QUOTA_MARKERS = (QUOTA_MESSAGE, "Rate limit reached", "RateLimitError", "rate_limit_exceeded")


class QuotaExhausted(RuntimeError):
    """The provider refused for quota reasons. Not a model failure, so it is never scored."""


@dataclass
class RunRecord:
    framework: str
    dataset: str
    severity: str
    valid: bool
    error: str | None
    latency_s: float
    llm_calls: int | None
    input_tokens: int | None
    output_tokens: int | None
    tool_calls: int
    predicted: list[list[str]]
    truth: list[list[str]]
    tp: int = 0
    fp: int = 0
    fn: int = 0
    found_types: list[str] = field(default_factory=list)
    tier: str = "structural"
    run: int = 0
    model_seconds: float | None = None
    cost_usd: float | None = None
    cache_hits: int = 0
    error_kind: str | None = None


def error_kind(err: str | None) -> str | None:
    if not err:
        return None
    if TOO_LARGE_MESSAGE in err:
        return "context_too_large"
    if any(m in err for m in _QUOTA_MARKERS):
        return "quota"
    if "tool_use_failed" in err or "Tool call validation failed" in err:
        return "invalid_tool_call"
    if "EmptyLLMResponse" in err or "returned no content" in err:
        return "empty_response"
    if "ValidationError" in err or "JSON" in err or "json" in err:
        return "invalid_output"
    return "other"


def cost_usd(model: str | None, tin: int | None, tout: int | None) -> float | None:
    price = PRICES_PER_MTOK.get(model or "")
    if price is None or tin is None or tout is None:
        return None
    return round((tin * price[0] + tout * price[1]) / 1e6, 6)


def suite_for(tier: str, seed: int = 7, replicates: int = 4, n_clean: int = 3,
              n_rows: int = 1200) -> list[Dataset]:
    if tier == "structural":
        return benchmark_suite(seed=seed, replicates=replicates, n_clean=n_clean, n_rows=n_rows)
    if tier == "semantic":
        from .semantic import semantic_suite

        return semantic_suite(seed=seed, replicates=replicates, n_clean=n_clean, n_rows=n_rows)
    raise ValueError(f"tier must be one of {TIERS}")


def run_one(framework: str, ds: Dataset, mode: str, model: str | None, tier: str = "structural",
            run_index: int = 0, proxy: Any = None) -> RunRecord:
    truth = sorted(ds.truth_keys())
    if proxy is not None:
        proxy.replicate = run_index
        proxy.begin_run()
    t0 = time.perf_counter()
    try:
        run = run_auditor(framework, ds.df, mode=mode, model=model)
        pred = sorted(run.report.keys())
        valid, err = True, None
        calls, tin, tout, tools = run.llm_calls, run.input_tokens, run.output_tokens, run.tool_calls
    except Exception as exc:  # any failure counts as an invalid report
        pred, valid, err = [], False, f"{type(exc).__name__}: {exc}"[:500]
        calls = tin = tout = None
        tools = 0
    latency = time.perf_counter() - t0
    kind = error_kind(err)
    if kind == "quota":
        raise QuotaExhausted(f"{framework} on {ds.name}: {err}")
    seconds, hits = None, 0
    if proxy is not None:
        # Measured at the proxy from Groq's usage field, identically for every framework.
        st = proxy.end_run()
        calls, tin, tout = st.calls, st.prompt_tokens, st.completion_tokens
        seconds, hits = round(st.model_seconds, 3), st.cache_hits
        if not valid and st.errors and error_kind(st.errors[-1]) == "context_too_large":
            kind = "context_too_large"
    rec = RunRecord(framework, ds.name, ds.severity, valid, err, round(latency, 3), calls, tin,
                    tout, tools, [list(p) for p in pred], [list(t) for t in truth], tier=tier,
                    run=run_index, model_seconds=seconds, cost_usd=cost_usd(model, tin, tout),
                    cache_hits=hits, error_kind=kind)
    return score_record(rec)


def score_record(rec: RunRecord) -> RunRecord:
    pred = {tuple(p) for p in rec.predicted}
    truth = {tuple(t) for t in rec.truth}
    rec.tp = len(pred & truth)
    rec.fp = len(pred - truth)
    rec.fn = len(truth - pred)
    rec.found_types = sorted(t[1] for t in pred & truth)
    return rec


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap_prf(records: list[RunRecord], n_boot: int = 2000, seed: int = 0,
                  level: float = 0.95) -> dict[str, list[float]]:
    """Percentile CIs for micro P/R/F1, resampling tables with replacement.

    When a table was audited more than once (several runs), its runs are pooled so the
    resampling unit stays the table.
    """
    pooled: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for r in records:
        pooled[r.dataset] = pooled[r.dataset] + np.array([r.tp, r.fp, r.fn], dtype=float)
    arr = np.array(list(pooled.values()))
    rng = np.random.default_rng(seed)
    stats = np.empty((n_boot, 3))
    for b in range(n_boot):
        tp, fp, fn = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
        stats[b] = prf(int(tp), int(fp), int(fn))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = np.quantile(stats, [lo, hi], axis=0)
    return {k: [round(float(q[0, i]), 4), round(float(q[1, i]), 4)]
            for i, k in enumerate(["precision", "recall", "f1"])}



def summarize(records: list[RunRecord], n_boot: int = 2000) -> dict[str, Any]:
    tp = sum(r.tp for r in records)
    fp = sum(r.fp for r in records)
    fn = sum(r.fn for r in records)
    p, r, f = prf(tp, fp, fn)
    clean = [x for x in records if x.severity == "none"]
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_sev: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for x in records:
        found = {tuple(t) for t in x.predicted}
        for col, typ in (tuple(t) for t in x.truth):
            by_type[typ][1] += 1
            by_sev[x.severity][1] += 1
            if (col, typ) in found:
                by_type[typ][0] += 1
                by_sev[x.severity][0] += 1
    lat = [x.latency_s for x in records]
    calls = [x.llm_calls for x in records if x.llm_calls is not None]
    tin = [x.input_tokens for x in records if x.input_tokens is not None]
    tout = [x.output_tokens for x in records if x.output_tokens is not None]
    toks = [x.input_tokens + x.output_tokens for x in records
            if x.input_tokens is not None and x.output_tokens is not None]
    secs = [x.model_seconds for x in records if x.model_seconds is not None]
    costs = [x.cost_usd for x in records if x.cost_usd is not None]
    return {
        "n_datasets": len({x.dataset for x in records}),
        "n_runs": len(records),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
        "ci95": bootstrap_prf(records, n_boot),
        "schema_valid_rate": round(sum(x.valid for x in records) / len(records), 4),
        "schema_failure_rate": round(1 - sum(x.valid for x in records) / len(records), 4),
        "error_kinds": dict(Counter(k for x in records if (k := error_kind(x.error)))),
        "clean_false_alarms_mean": (round(float(np.mean([x.fp for x in clean])), 3)
                                    if clean else None),
        "clean_datasets_with_any_alarm": sum(x.fp > 0 for x in clean),
        "n_clean": len(clean),
        "recall_by_issue_type": {k: round(v[0] / v[1], 4) for k, v in sorted(by_type.items())},
        "recall_by_severity": {k: round(v[0] / v[1], 4) for k, v in sorted(by_sev.items())},
        "latency_s_median": round(float(np.median(lat)), 3),
        "latency_s_mean": round(float(np.mean(lat)), 3),
        "model_seconds_median": round(float(np.median(secs)), 3) if secs else None,
        "model_seconds_mean": round(float(np.mean(secs)), 3) if secs else None,
        "llm_calls_mean": round(float(np.mean(calls)), 2) if calls else None,
        "input_tokens_mean": round(float(np.mean(tin)), 1) if tin else None,
        "output_tokens_mean": round(float(np.mean(tout)), 1) if tout else None,
        "tokens_mean": round(float(np.mean(toks)), 1) if toks else None,
        "cost_usd_mean": round(float(np.mean(costs)), 6) if costs else None,
        "tool_calls_mean": round(float(np.mean([x.tool_calls for x in records])), 2),
        "errors": [x.error for x in records if x.error][:5],
    }


def _load_cache(path: Path | None, model: str | None) -> dict[tuple[str, str, int], RunRecord]:
    """Finished runs from earlier invocations, keyed by (framework, dataset, run)."""
    done: dict[tuple[str, str, int], RunRecord] = {}
    if path is None or not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.pop("model", None) != model:
            continue
        rec = RunRecord(**row)
        done[(rec.framework, rec.dataset, rec.run)] = rec
    return done


def evaluate(mode: str = "offline", frameworks: list[str] | None = None,
             model: str | None = None, seed: int = 7, replicates: int = 4, n_clean: int = 3,
             n_rows: int = 1200, n_boot: int = 2000, limit: int | None = None,
             verbose: bool = False, datasets: list[str] | None = None,
             cache: str | Path | None = None, tier: str = "structural", runs: int = 1,
             llm_cache: str | Path | None = None, replay_only: bool = False) -> dict[str, Any]:
    """Run and score every framework on one tier of the suite.

    ``cache`` is a JSON-lines file of finished runs (scored records); runs found there are
    skipped. ``llm_cache`` is the proxy's response cache; with ``replay_only`` a request that
    is not in it fails instead of reaching Groq. A quota refusal stops the run (``partial``
    is set in the result) instead of being scored as a model failure. ``runs`` audits each
    table that many times; each run has its own response-cache namespace.
    """
    frameworks = frameworks or FRAMEWORKS
    unknown = [f for f in frameworks if f not in AUDITORS]
    if unknown:
        raise ValueError(f"unknown framework(s): {unknown}")
    proxy = None
    if mode != "offline":
        from .agents import base
        from .llm_proxy import GroqProxy

        model = base.groq_model_name(model)
        if not replay_only:
            base.groq_key()
        proxy = GroqProxy(cache_path=llm_cache, replay_only=replay_only).start()
        base.set_proxy(proxy)
    suite = suite_for(tier, seed=seed, replicates=replicates, n_clean=n_clean, n_rows=n_rows)
    if datasets:
        names = {d.name for d in suite}
        suite = [d for d in suite if d.name in datasets]
        if not suite:
            raise ValueError(f"none of {sorted(datasets)} in the {tier} suite {sorted(names)}")
    if limit:
        suite = suite[:limit]
    cache_path = Path(cache) if cache else None
    done = _load_cache(cache_path, model)
    records: dict[str, list[RunRecord]] = {fw: [] for fw in frameworks}
    stopped: str | None = None
    try:
        # Run-major, then dataset-major, so a run cut short by quota covers every framework
        # evenly.
        for k in range(runs):
            for ds in suite:
                for fw in frameworks:
                    # The baseline makes no model calls and is deterministic: one run.
                    if fw == "rules_baseline" and k > 0:
                        continue
                    if (fw, ds.name, k) in done:
                        records[fw].append(done[(fw, ds.name, k)])
                        continue
                    if stopped:
                        continue
                    fw_mode = "offline" if fw == "rules_baseline" else mode
                    try:
                        rec = run_one(fw, ds, fw_mode, model, tier, k,
                                      proxy if fw_mode != "offline" else None)
                    except QuotaExhausted as exc:
                        stopped = str(exc)[:300]
                        if verbose:
                            print(f"stopping, quota reached: {stopped}", flush=True)
                        continue
                    if verbose:
                        print(f"{fw:15s} {ds.name:14s} run={k} valid={rec.valid} tp={rec.tp} "
                              f"fp={rec.fp} fn={rec.fn} calls={rec.llm_calls} "
                              f"tok={(rec.input_tokens or 0) + (rec.output_tokens or 0)} "
                              f"{rec.latency_s:.1f}s {rec.error_kind or ''}", flush=True)
                    records[fw].append(rec)
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**asdict(rec), "model": model}) + "\n")
    finally:
        if proxy is not None:
            from .agents import base

            base.set_proxy(None)
            proxy.stop()
    expected = {fw: (1 if fw == "rules_baseline" else runs) for fw in frameworks}
    complete = [d.name for d in suite
                if all(sum(r.dataset == d.name for r in records[fw]) >= expected[fw]
                       for fw in frameworks)]
    return {
        "mode": mode,
        "tier": tier,
        "model": model if mode != "offline" else "scripted (offline)",
        "runs_per_table": runs,
        "suite": {"seed": seed, "replicates": replicates, "n_clean": n_clean, "n_rows": n_rows,
                  "datasets": [d.name for d in suite],
                  "n_planted": sum(len(d.planted) for d in suite)},
        "partial": stopped is not None or len(complete) < len(suite),
        "complete_datasets": complete,
        "stopped_reason": stopped,
        "metrics": {fw: summarize(recs, n_boot) for fw, recs in records.items() if recs},
        "runs": {fw: [asdict(r) for r in recs] for fw, recs in records.items()},
    }


# ---------------------------------------------------------------- outputs
def to_markdown(result: dict[str, Any]) -> str:
    lines = [f"# Evaluation ({result['mode']} mode)", "",
             f"Model: {result['model']}. Suite: {len(result['suite']['datasets'])} datasets, "
             f"{result['suite']['n_planted']} planted issues, seed {result['suite']['seed']}.", ""]
    if result.get("partial"):
        lines += [f"Partial run: {len(result.get('complete_datasets', []))} of "
                  f"{len(result['suite']['datasets'])} datasets finished for every framework.", ""]
    if not result["metrics"]:
        lines.append("No runs finished yet.")
        return "\n".join(lines) + "\n"
    lines += [
             "| Framework | Precision | Recall | F1 (95% CI) | Schema-valid | Clean false alarms "
             "(mean) | Median latency (s) | LLM calls (mean) | Tokens (mean) | Tool calls (mean) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for fw, m in result["metrics"].items():
        ci = m["ci95"]["f1"]
        calls = "n/a" if m["llm_calls_mean"] is None else m["llm_calls_mean"]
        lines.append(
            f"| {fw} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
            f"({ci[0]:.3f} to {ci[1]:.3f}) | {m['schema_valid_rate']:.2f} | "
            f"{m['clean_false_alarms_mean']} | {m['latency_s_median']} | {calls} | "
            f"{'n/a' if m['tokens_mean'] is None else int(m['tokens_mean'])} | "
            f"{m['tool_calls_mean']} |")
    lines += ["", "Recall by issue type", "",
              "| Framework | " + " | ".join(next(iter(result["metrics"].values()))
                                            ["recall_by_issue_type"]) + " |"]
    types = list(next(iter(result["metrics"].values()))["recall_by_issue_type"])
    lines.append("|---" * (len(types) + 1) + "|")
    for fw, m in result["metrics"].items():
        lines.append(f"| {fw} | " + " | ".join(f"{m['recall_by_issue_type'].get(t, 0):.2f}"
                                               for t in types) + " |")
    sevs = list(next(iter(result["metrics"].values()))["recall_by_severity"])
    lines += ["", "Recall by severity", "", "| Framework | " + " | ".join(sevs) + " |",
              "|---" * (len(sevs) + 1) + "|"]
    for fw, m in result["metrics"].items():
        lines.append(f"| {fw} | " + " | ".join(f"{m['recall_by_severity'].get(s, 0):.2f}"
                                               for s in sevs) + " |")
    return "\n".join(lines) + "\n"


def plot_f1(result: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result["metrics"])
    f1 = [result["metrics"][n]["f1"] for n in names]
    lo = [f - result["metrics"][n]["ci95"]["f1"][0] for n, f in zip(names, f1, strict=True)]
    hi = [result["metrics"][n]["ci95"]["f1"][1] - f for n, f in zip(names, f1, strict=True)]
    fig, ax = plt.subplots(figsize=(6.4, 0.6 * len(names) + 1.2), dpi=150)
    y = np.arange(len(names))[::-1]
    ax.barh(y, f1, height=0.5, color="#257de0", xerr=[lo, hi],
            error_kw={"ecolor": "#666666", "elinewidth": 1.2, "capsize": 3})
    for yi, f in zip(y, f1, strict=True):
        ax.text(0.02, yi, f"{f:.3f}", va="center", ha="left", color="white", fontsize=9)
    ax.set_yticks(y, names, color="#191919")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Issue-detection F1 (95% bootstrap CI over datasets)", color="#666666")
    ax.set_title(f"Detection F1, {result['mode']} mode", loc="left", color="#191919",
                 fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_outputs(result: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mode = result["mode"]
    paths = {"json": out / f"{mode}_results.json", "md": out / f"{mode}_summary.md",
             "png": out / f"{mode}_f1.png"}
    paths["json"].write_text(json.dumps(result, indent=2))
    paths["md"].write_text(to_markdown(result))
    plot_f1(result, paths["png"])
    return paths


# ---------------------------------------------------------------- gate
def check_gate(result: dict[str, Any], baseline_path: str | Path) -> list[str]:
    """Return gate violations (empty list means pass)."""
    spec = json.loads(Path(baseline_path).read_text())
    tol = float(spec.get("f1_tolerance", 0.0))
    problems = []
    for fw, m in result["metrics"].items():
        if m["schema_valid_rate"] < spec.get("min_schema_valid_rate", 1.0):
            problems.append(f"{fw}: schema-valid rate {m['schema_valid_rate']} < "
                            f"{spec.get('min_schema_valid_rate', 1.0)}")
    base = result["metrics"].get("rules_baseline")
    if base is not None and base["f1"] < spec["rules_baseline_f1"] - tol:
        problems.append(f"rules_baseline: F1 {base['f1']} regressed below stored "
                        f"{spec['rules_baseline_f1']} (tolerance {tol})")
    return problems


def write_gate_baseline(result: dict[str, Any], path: str | Path,
                        tolerance: float = 0.0) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "rules_baseline_f1": result["metrics"]["rules_baseline"]["f1"],
        "f1_tolerance": tolerance,
        "min_schema_valid_rate": 1.0,
        "suite": {k: v for k, v in result["suite"].items() if k != "datasets"},
    }, indent=2) + "\n")
