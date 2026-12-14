"""The caching, rate-limiting Groq proxy, tested against a fake upstream (no network)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from agentic_dq.llm_proxy import QUOTA_MESSAGE, TOO_LARGE_MESSAGE, GroqProxy

OK = {"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
      "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107}}


class FakeGroq:
    """Replies from a script of (status, body, headers) and records every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                fake.requests.append(json.loads(self.rfile.read(
                    int(self.headers["content-length"]))))
                status, body, headers = fake.script.pop(0) if fake.script else (200, OK, {})
                data = json.dumps(body).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake():
    servers = []

    def make(script=()):
        f = FakeGroq(script)
        servers.append(f)
        return f

    yield make
    for s in servers:
        s.close()


def post(proxy, content="hello"):
    return httpx.post(proxy.openai_base_url + "/chat/completions", timeout=30,
                      json={"model": "m", "messages": [{"role": "user", "content": content}]})


def test_cache_hit_replays_without_upstream(fake, tmp_path):
    up = fake()
    cache = tmp_path / "llm.jsonl"
    p = GroqProxy(cache_path=cache, upstream=up.url, api_key="k").start()
    p.begin_run()
    assert post(p).json() == OK
    assert post(p).json() == OK
    st = p.end_run()
    assert len(up.requests) == 1
    assert (st.calls, st.cache_hits, st.prompt_tokens, st.completion_tokens) == (2, 1, 200, 14)
    p.stop()
    # A new proxy in replay-only mode serves the same request from disk and refuses others.
    q = GroqProxy(cache_path=cache, replay_only=True).start()
    assert post(q).json() == OK
    assert post(q, "something else").status_code == 503
    q.stop()


def test_replicates_have_separate_cache_entries(fake, tmp_path):
    up = fake()
    p = GroqProxy(cache_path=tmp_path / "c.jsonl", upstream=up.url, api_key="k").start()
    post(p)
    p.replicate = 1
    post(p)
    assert len(up.requests) == 2
    p.stop()


def test_per_minute_429_is_retried(fake):
    up = fake([(429, {"error": {"message": "Rate limit reached on tokens per minute (TPM)"}},
                {"retry-after": "0.01"})])
    p = GroqProxy(upstream=up.url, api_key="k").start()
    r = post(p)
    assert r.status_code == 200 and len(up.requests) == 2
    p.stop()


def test_daily_quota_is_not_retried_and_is_flagged(fake):
    msg = "Rate limit reached for model m on tokens per day (TPD): Limit 200000"
    up = fake([(429, {"error": {"message": msg}}, {"retry-after": "900"})])
    p = GroqProxy(upstream=up.url, api_key="k").start()
    r = post(p)
    assert r.status_code == 400 and QUOTA_MESSAGE in r.text
    assert post(p, "next").status_code == 400          # remembered, no new upstream call
    assert len(up.requests) == 1
    p.stop()


def test_request_too_large_is_a_model_run_failure(fake):
    up = fake([(413, {"error": {"message": "Request too large for model m: Limit 8000, "
                                           "Requested 9100", "code": "rate_limit_exceeded"}},
                {})])
    p = GroqProxy(upstream=up.url, api_key="k").start()
    r = post(p)
    assert r.status_code == 400 and TOO_LARGE_MESSAGE in r.text
    p.stop()


def test_error_kinds():
    from agentic_dq.evaluate import error_kind

    assert error_kind(f"ModelHTTPError: {TOO_LARGE_MESSAGE}: ... rate_limit_exceeded") == \
        "context_too_large"
    assert error_kind(f"APIError: {QUOTA_MESSAGE}: tokens per day") == "quota"
    assert error_kind("ValidationError: 1 validation error for AuditReport") == "invalid_output"
    assert error_kind("BadRequestError: tool_use_failed: attempted to call tool") == \
        "invalid_tool_call"
    assert error_kind("EmptyLLMResponseError: The provider returned no content") == \
        "empty_response"
    assert error_kind(None) is None
