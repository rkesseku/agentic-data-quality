from fastapi.testclient import TestClient

from agentic_dq.api import app

client = TestClient(app)


def csv_bytes(ds):
    return ds.df.to_csv(index=False, date_format="%Y-%m-%d").encode()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_audit_baseline(high_dataset):
    r = client.post("/audit", files={"file": ("d.csv", csv_bytes(high_dataset), "text/csv")})
    assert r.status_code == 200
    keys = {(i["column"], i["issue_type"]) for i in r.json()["issues"]}
    assert high_dataset.truth_keys() <= keys


def test_audit_agent_offline(high_dataset):
    r = client.post("/audit?framework=pydantic_ai&mode=offline",
                    files={"file": ("d.csv", csv_bytes(high_dataset), "text/csv")})
    assert r.status_code == 200
    assert r.json()["issues"]


def test_bad_inputs(high_dataset):
    files = {"file": ("d.csv", csv_bytes(high_dataset), "text/csv")}
    assert client.post("/audit?framework=nope", files=files).status_code == 400
    assert client.post("/audit?mode=cloud", files=files).status_code == 400
    empty = {"file": ("e.csv", b"a,b\n", "text/csv")}
    assert client.post("/audit", files=empty).status_code == 400
