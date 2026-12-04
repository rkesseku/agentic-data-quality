import json

from agentic_dq.cli import main


def test_generate_and_audit(tmp_path, capsys):
    out = tmp_path / "suite"
    assert main(["generate", "--out", str(out), "--replicates", "1", "--n-clean", "1",
                 "--rows", "400"]) == 0
    truth = json.loads((out / "ground_truth.json").read_text())
    assert len(truth) == 4
    capsys.readouterr()
    assert main(["audit", "--csv", str(out / "high_00.csv")]) == 0
    report = json.loads(capsys.readouterr().out)
    found = {(i["column"], i["issue_type"]) for i in report["issues"]}
    planted = {(p["column"], p["issue_type"]) for p in truth["high_00"]["planted"]}
    assert planted <= found


def test_evaluate_gate_exit_codes(tmp_path):
    gate = tmp_path / "gate.json"
    args = ["evaluate", "--frameworks", "rules_baseline", "--replicates", "1", "--n-clean", "1",
            "--rows", "400", "--n-boot", "20", "--out", str(tmp_path)]
    assert main(args + ["--update-gate", str(gate)]) == 0
    assert main(args + ["--gate", str(gate)]) == 0
    spec = json.loads(gate.read_text())
    spec["rules_baseline_f1"] = 2.0
    gate.write_text(json.dumps(spec))
    assert main(args + ["--gate", str(gate)]) == 1
