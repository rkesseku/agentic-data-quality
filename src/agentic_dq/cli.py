"""``adq`` command line: generate, audit, evaluate, serve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

FRAMEWORKS = ["rules_baseline", "pydantic_ai", "crewai", "autogen"]


def cmd_generate(a: argparse.Namespace) -> int:
    from .datasets import benchmark_suite, write_suite

    suite = benchmark_suite(seed=a.seed, replicates=a.replicates, n_clean=a.n_clean,
                            n_rows=a.rows)
    out = write_suite(suite, a.out)
    print(f"wrote {len(suite)} datasets and ground_truth.json to {out}")
    return 0


def cmd_audit(a: argparse.Namespace) -> int:
    import pandas as pd

    from .agents import run_auditor

    df = pd.read_csv(a.csv)
    run = run_auditor(a.framework, df, mode=a.mode, model=a.model)
    print(run.report.model_dump_json(indent=2))
    print(f"# llm_calls={run.llm_calls} tool_calls={run.tool_calls}", file=sys.stderr)
    return 0


def _dataset_list(a: argparse.Namespace) -> list[str] | None:
    from .evaluate import PILOT_DATASETS

    if a.pilot:
        return PILOT_DATASETS
    return a.datasets.split(",") if a.datasets else None


def cmd_evaluate(a: argparse.Namespace) -> int:
    from .evaluate import check_gate, evaluate, write_gate_baseline, write_outputs

    frameworks = a.frameworks.split(",") if a.frameworks else None
    result = evaluate(mode=a.mode, frameworks=frameworks, model=a.model, seed=a.seed,
                      replicates=a.replicates, n_clean=a.n_clean, n_rows=a.rows,
                      n_boot=a.n_boot, limit=a.limit, verbose=a.verbose,
                      datasets=_dataset_list(a), cache=a.cache, tier=a.tier, runs=a.runs,
                      llm_cache=a.llm_cache, replay_only=a.replay_only)
    paths = write_outputs(result, a.out)
    print(Path(paths["md"]).read_text())
    if result.get("partial"):
        print(f"PARTIAL: {len(result['complete_datasets'])} of {len(result['suite']['datasets'])} "
              "datasets done for every framework. Run the same command again later to continue.")
        if result.get("stopped_reason"):
            print(f"stopped: {result['stopped_reason']}")
    if a.update_gate:
        write_gate_baseline(result, a.update_gate)
        print(f"gate baseline written to {a.update_gate}")
    if a.gate:
        problems = check_gate(result, a.gate)
        if problems:
            print("GATE FAILED:\n  " + "\n  ".join(problems))
            return 1
        print("gate passed")
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    from .compare import run_comparison

    result = run_comparison(
        models=a.models.split(","), tiers=a.tiers.split(","),
        frameworks=a.frameworks.split(",") if a.frameworks else None, runs=a.runs,
        replicates=a.replicates, n_clean=a.n_clean, n_rows=a.rows, seed=a.seed,
        datasets=a.datasets.split(",") if a.datasets else None, cache_dir=a.cache_dir,
        out_dir=a.out, replay_only=a.replay_only, n_boot=a.n_boot, verbose=a.verbose,
        write=not a.no_write)
    if not a.no_write:
        print((Path(a.out) / "comparison.md").read_text())
    if not result["complete"]:
        print("PARTIAL: rerun the same command later to continue from the caches.")
    else:
        print("COMPLETE")
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("agentic_dq.api:app", host=a.host, port=a.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adq", description="Agentic data-quality auditing")
    sub = p.add_subparsers(dest="cmd", required=True)

    def suite_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--replicates", type=int, default=4)
        sp.add_argument("--n-clean", type=int, default=3)
        sp.add_argument("--rows", type=int, default=1200)

    g = sub.add_parser("generate", help="write the synthetic suite as CSV + ground truth")
    g.add_argument("--out", default="data/suite")
    suite_args(g)
    g.set_defaults(func=cmd_generate)

    au = sub.add_parser("audit", help="audit one CSV")
    au.add_argument("--csv", required=True)
    au.add_argument("--framework", default="rules_baseline", choices=FRAMEWORKS)
    au.add_argument("--mode", default="offline", choices=["offline", "groq"])
    au.add_argument("--model", default=None, help="Groq model name (default from ADQ_MODEL)")
    au.set_defaults(func=cmd_audit)

    ev = sub.add_parser("evaluate", help="score all frameworks against ground truth")
    ev.add_argument("--mode", default="offline", choices=["offline", "groq"])
    ev.add_argument("--frameworks", default=None, help="comma list, default all four")
    ev.add_argument("--model", default=None)
    ev.add_argument("--out", default="docs/results")
    ev.add_argument("--n-boot", type=int, default=2000)
    ev.add_argument("--limit", type=int, default=None, help="only the first N datasets")
    ev.add_argument("--gate", default=None, help="gate spec JSON; exit 1 on violation")
    ev.add_argument("--update-gate", default=None, help="write a new gate spec JSON")
    ev.add_argument("--datasets", default=None, help="comma list of dataset names")
    ev.add_argument("--pilot", action="store_true",
                    help="small free-tier suite: low_00, medium_00, high_00, clean_00")
    ev.add_argument("--cache", default=None,
                    help="JSON-lines file of finished runs; reruns skip them (resumable)")
    ev.add_argument("--tier", default="structural", choices=["structural", "semantic"])
    ev.add_argument("--runs", type=int, default=1, help="audits per table and agent")
    ev.add_argument("--llm-cache", default=None,
                    help="JSON-lines response cache for the Groq proxy (reruns are free)")
    ev.add_argument("--replay-only", action="store_true",
                    help="serve model calls only from --llm-cache; never call Groq")
    ev.add_argument("--verbose", action="store_true")
    suite_args(ev)
    ev.set_defaults(func=cmd_evaluate)

    cp = sub.add_parser("compare", help="rules vs agents per tier and model (real models)")
    cp.add_argument("--models", default="openai/gpt-oss-120b,openai/gpt-oss-20b")
    cp.add_argument("--tiers", default="structural,semantic")
    cp.add_argument("--frameworks", default=None, help="comma list of agents, default all three")
    cp.add_argument("--runs", type=int, default=1)
    cp.add_argument("--datasets", default=None, help="comma list of table names (both tiers)")
    cp.add_argument("--cache-dir", default="docs/results/cache")
    cp.add_argument("--out", default="docs/results")
    cp.add_argument("--replay-only", action="store_true")
    cp.add_argument("--no-write", action="store_true", help="run and cache, write nothing")
    cp.add_argument("--n-boot", type=int, default=2000)
    cp.add_argument("--verbose", action="store_true")
    cp.add_argument("--seed", type=int, default=7)
    cp.add_argument("--replicates", type=int, default=1, help="tables per severity per tier")
    cp.add_argument("--n-clean", type=int, default=1)
    cp.add_argument("--rows", type=int, default=1200)
    cp.set_defaults(func=cmd_compare)

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
