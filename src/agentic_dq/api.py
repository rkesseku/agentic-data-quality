"""FastAPI service: upload a CSV, pick a framework, get an AuditReport back."""

from __future__ import annotations

import io
import os

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from . import __version__
from .agents import AUDITORS, run_auditor
from .schema import AuditReport

MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="agentic-data-quality", version=__version__)


def _default_framework() -> str:
    return os.getenv("ADQ_DEFAULT_FRAMEWORK", "rules_baseline")


def _default_mode() -> str:
    return os.getenv("ADQ_MODE", "offline")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "mode": _default_mode(),
            "default_framework": _default_framework()}


@app.get("/frameworks")
def frameworks() -> dict[str, list[str]]:
    return {"frameworks": list(AUDITORS)}


@app.post("/audit", response_model=AuditReport)
def audit(file: UploadFile = File(...),
          framework: str | None = Query(None, description="rules_baseline, pydantic_ai, "
                                        "crewai or autogen"),
          mode: str | None = Query(None, description="offline or groq")) -> AuditReport:
    # A sync endpoint runs in FastAPI's thread pool, which lets the AutoGen adapter start
    # its own event loop with asyncio.run.
    fw = framework or _default_framework()
    md = mode or _default_mode()
    if fw not in AUDITORS:
        raise HTTPException(400, f"unknown framework {fw!r}")
    if md not in ("offline", "groq"):
        raise HTTPException(400, "mode must be offline or groq")
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"could not parse CSV: {exc}") from exc
    if df.empty:
        raise HTTPException(400, "CSV has no rows")
    try:
        return run_auditor(fw, df, mode=md).report
    except RuntimeError as exc:  # for example a missing GROQ_API_KEY
        raise HTTPException(503, str(exc)) from exc
