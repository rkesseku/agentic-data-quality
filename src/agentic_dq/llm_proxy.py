"""A local caching and rate-limiting proxy in front of Groq's OpenAI-compatible API.

All three frameworks send their chat-completion requests here instead of to Groq
(PydanticAI through the Groq SDK, AutoGen through the OpenAI SDK, CrewAI through
LiteLLM). Doing this in one place gives every framework exactly the same treatment:

* **Response cache.** The key is a hash of the request path, the full JSON body and
  a replicate number. A cached response is replayed byte for byte, so rerunning an
  evaluation costs nothing and reproduces the same conversation, tokens and model
  latency. With ``replay_only`` a cache miss is an error, which is how the offline
  tests replay real model runs without network or key.
* **Rate limiting.** A sliding one-minute token window keeps requests under the
  free-tier tokens-per-minute cap, and 429 replies are retried after the delay Groq
  asks for. A daily-quota refusal is passed back as a non-retryable error that the
  evaluator recognises, so the run stops and can resume later from the cache.
* **Accounting.** Calls, prompt and completion tokens and upstream seconds are
  counted per audit from Groq's own ``usage`` field, so token figures are measured
  the same way for every framework.

The real API key lives only in this proxy. Framework clients get a dummy key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

GROQ_UPSTREAM = "https://api.groq.com"
DUMMY_KEY = "adq-proxy-no-key-needed"
QUOTA_MESSAGE = "Rate limit reached (daily quota)"
TOO_LARGE_MESSAGE = "context_too_large"


@dataclass
class RunStats:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


def request_key(path: str, body: Any, replicate: int) -> str:
    blob = json.dumps({"path": path, "body": body, "replicate": replicate}, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Append-only JSON-lines store of successful responses, keyed by request hash."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.entries[row["key"]] = row

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def put(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.entries[row["key"]] = row
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def _retry_after(headers: Any, text: str) -> float:
    h = headers.get("retry-after")
    if h:
        try:
            return float(h)
        except ValueError:
            pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    if m:
        return 60 * float(m.group(1) or 0) + float(m.group(2))
    return 5.0


class GroqProxy:
    def __init__(self, cache_path: str | Path | None = None, replay_only: bool = False,
                 replicate: int = 0, tpm: int = 8000, upstream: str = GROQ_UPSTREAM,
                 api_key: str | None = None, max_retries: int = 30) -> None:
        # ADQ_PROXY_TPM lets a run take only a share of the per-minute limit when other
        # jobs use the same key.
        tpm = int(os.getenv("ADQ_PROXY_TPM", tpm))
        self.cache = ResponseCache(cache_path)
        self.replay_only = replay_only
        self.replicate = replicate
        self.tpm = tpm
        self.upstream = upstream.rstrip("/")
        self._api_key = api_key
        self.max_retries = max_retries
        self.run = RunStats()
        self.total = RunStats()
        self._window: deque[tuple[float, int]] = deque()
        self._upstream_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.quota_hit: str | None = None
        self._server: ThreadingHTTPServer | None = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> GroqProxy:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep stdout clean
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("content-length", 0))
                raw = self.rfile.read(n)
                status, payload = proxy.handle(self.path, raw)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def url(self) -> str:
        assert self._server, "proxy not started"
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def openai_base_url(self) -> str:
        return self.url + "/openai/v1"

    def begin_run(self) -> None:
        with self._stats_lock:
            self.run = RunStats()

    def end_run(self) -> RunStats:
        with self._stats_lock:
            return self.run

    # ------------------------------------------------------------ core
    def _account(self, usage: dict[str, Any], seconds: float, hit: bool) -> None:
        with self._stats_lock:
            for s in (self.run, self.total):
                s.calls += 1
                s.cache_hits += int(hit)
                s.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                s.completion_tokens += int(usage.get("completion_tokens") or 0)
                s.model_seconds += seconds

    def _error(self, status: int, message: str) -> tuple[int, dict[str, Any]]:
        with self._stats_lock:
            self.run.errors.append(message[:300])
        return status, {"error": {"message": message, "type": "adq_proxy"}}

    def _wait_for_budget(self, estimate: int) -> None:
        while True:
            now = time.monotonic()
            while self._window and now - self._window[0][0] > 60:
                self._window.popleft()
            used = sum(t for _, t in self._window)
            if used + estimate <= 0.9 * self.tpm or not self._window:
                return
            time.sleep(max(0.5, 60 - (now - self._window[0][0]) + 0.1))

    def handle(self, path: str, raw: bytes) -> tuple[int, dict[str, Any]]:
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return self._error(400, "proxy: request body is not JSON")
        key = request_key(path, body, self.replicate)
        hit = self.cache.get(key)
        if hit is not None:
            self._account(hit["response"].get("usage") or {}, hit["seconds"], True)
            return 200, hit["response"]
        if self.replay_only:
            return self._error(503, f"proxy: cache miss in replay-only mode ({key[:12]})")
        if self.quota_hit:
            return self._error(400, self.quota_hit)
        import httpx

        key_value = self._api_key or os.getenv("GROQ_API_KEY")
        if not key_value:
            return self._error(400, "proxy: GROQ_API_KEY not set")
        estimate = len(raw) // 3 + 600
        last = "no attempt"
        with self._upstream_lock:
            for _attempt in range(self.max_retries):
                self._wait_for_budget(estimate)
                t0 = time.perf_counter()
                try:
                    r = httpx.post(self.upstream + path, content=raw, timeout=180,
                                   headers={"authorization": f"Bearer {key_value}",
                                            "content-type": "application/json"})
                except httpx.HTTPError as exc:
                    time.sleep(5)
                    last = f"proxy: network error {type(exc).__name__}"
                    continue
                seconds = time.perf_counter() - t0
                text = r.text
                if r.status_code == 200:
                    resp = r.json()
                    usage = resp.get("usage") or {}
                    self._window.append((time.monotonic(), int(usage.get("total_tokens") or 0)))
                    self.cache.put({"key": key, "model": body.get("model"),
                                    "seconds": round(seconds, 4), "ts": int(time.time()),
                                    "response": resp})
                    self._account(usage, seconds, False)
                    return 200, resp
                text = re.sub(r" in organization `[^`]*`", "", text)
                if r.status_code == 413 or "Request too large" in text:
                    return self._error(400, f"{TOO_LARGE_MESSAGE}: {text[:300]}")
                if r.status_code == 429:
                    if re.search(r"per day|\(TPD\)|\(RPD\)", text):
                        self.quota_hit = f"{QUOTA_MESSAGE}: {text[:500]}"
                        return self._error(400, self.quota_hit)
                    wait = min(_retry_after(r.headers, text) + 0.5, 90)
                    if os.getenv("ADQ_PROXY_DEBUG"):
                        print(f"[proxy] 429, waiting {wait:.1f}s: {text[:200]}", flush=True)
                    time.sleep(wait)
                    last = "429 per-minute limit"
                    continue
                if r.status_code >= 500:
                    time.sleep(5)
                    last = f"upstream {r.status_code}"
                    continue
                # Other 4xx (for example a malformed tool call) belong to the model run.
                return self._error(400, f"upstream {r.status_code}: {text[:400]}")
        return self._error(400, f"{QUOTA_MESSAGE}: proxy gave up after retries ({last})")
