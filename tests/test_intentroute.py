import json

import pytest

from intentroute.cli import main
from intentroute.data import DataError, Example, load_csv, synthetic, write_csv
from intentroute.model import IntentModel, Prediction
from intentroute.policy import IntentThreshold, Policy, decide, tune_thresholds
from intentroute.report import evaluate


def pred(intent, conf, runner="x", margin=0.5):
    return Prediction(intent, conf, runner, margin, {})


def test_synthetic_is_deterministic_and_balanced():
    a, b = synthetic(10, seed=5), synthetic(10, seed=5)
    assert a == b
    counts = {}
    for r in a:
        counts[r.intent] = counts.get(r.intent, 0) + 1
    assert len(counts) == 7 and set(counts.values()) == {10}


def test_load_csv_rejects_missing_columns_and_empty_rows(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("message,label\nhi,x\n")
    with pytest.raises(DataError, match="expected columns"):
        load_csv(bad)
    empty = tmp_path / "empty.csv"
    empty.write_text("text,intent\nhello,\n")
    with pytest.raises(DataError, match=":2:"):
        load_csv(empty)


def test_tune_picks_lowest_cut_meeting_target():
    # routed to A, sorted by confidence: 0.9 ok, 0.8 ok, 0.7 ok, 0.6 wrong, 0.5 ok
    preds = [pred("A", c) for c in (0.9, 0.8, 0.7, 0.6, 0.5)]
    gold = ["A", "A", "A", "B", "A"]
    th = tune_thresholds(preds, gold, ["A", "B"], target=0.8, min_support=2)
    # at 0.5 precision is 4/5 = 0.8 which meets target, so the cut goes that low
    assert th["A"].threshold == 0.5 and th["A"].val_precision == 0.8
    strict = tune_thresholds(preds, gold, ["A", "B"], target=1.0, min_support=2)
    assert strict["A"].threshold == 0.7 and strict["A"].val_coverage == 0.75


def test_tune_respects_min_support_and_unreachable_target():
    preds = [pred("A", 0.99), pred("A", 0.98), pred("A", 0.5)]
    gold = ["A", "A", "B"]
    th = tune_thresholds(preds, gold, ["A", "B"], target=1.0, min_support=3)
    assert th["A"].threshold is None  # only 2 clean examples, below min support
    assert th["B"].threshold is None and th["B"].support == 1
    with pytest.raises(ValueError):
        tune_thresholds(preds, gold, ["A"], target=0)


def test_tied_confidences_are_never_split():
    preds = [pred("A", 0.9), pred("A", 0.7), pred("A", 0.7)]
    gold = ["A", "A", "B"]
    th = tune_thresholds(preds, gold, ["A"], target=1.0, min_support=1)
    assert th["A"].threshold == 0.9  # cannot cut between the two 0.7s


def test_decide_rule_order():
    pol = Policy(0.95, 0.2, always_human=["legal"], escalation_keywords=["chargeback"],
                 thresholds={"refund": IntentThreshold(0.6, 0.97, 0.9, 20),
                             "legal": IntentThreshold(0.5, 1.0, 1.0, 20),
                             "bug": IntentThreshold(None, None, 0.0, 20)})
    assert decide("raising a chargeback", pred("refund", 0.99), pol).queue == "priority-human"
    assert decide("my refund", pred("legal", 0.99), pol).reason == "sensitive intent"
    assert "never meets" in decide("crash", pred("bug", 0.99), pol).reason
    assert decide("refund", pred("refund", 0.55), pol).reason.startswith("low confidence")
    assert decide("refund", pred("refund", 0.9, "cancel", 0.1), pol).reason.startswith("ambiguous")
    ok = decide("refund", pred("refund", 0.9), pol)
    assert ok.action == "auto" and ok.queue == "refund"


def test_keywords_match_whole_words_only():
    pol = Policy(0.9, 0.0, escalation_keywords=["court"],
                 thresholds={"order_status": IntentThreshold(0.1, 1.0, 1.0, 5)})
    assert decide("deliver to the food court", pred("order_status", 0.9), pol).action == "handoff"
    assert decide("courtesy call about my order", pred("order_status", 0.9), pol).action == "auto"


def test_model_learns_and_round_trips(tmp_path, model):
    p = model.predict(["where is my order #12345", "app crashes on checkout"])
    assert [x.intent for x in p] == ["order_status", "product_bug"]
    assert all(0 < x.confidence <= 1 and x.margin >= 0 for x in p)
    path = tmp_path / "m.joblib"
    model.save(path)
    again = IntentModel.load(path)
    assert again.predict(["forgot my password"])[0].intent == "password_reset"
    with pytest.raises(ValueError):
        IntentModel.train([Example("a", "x"), Example("b", "x")])


def test_policy_meets_target_and_never_automates_sensitive(model, policy):
    test = synthetic(20, seed=13)
    rep = evaluate(model, policy, test)
    assert rep["auto_precision"] >= policy.target_precision
    assert rep["sensitive_leaks"] == []
    assert rep["automation_rate"] > 0.5
    assert rep["per_intent"]["legal_complaint"]["auto"] == 0


def test_policy_json_round_trip(tmp_path, policy):
    path = tmp_path / "p.json"
    policy.save(path)
    loaded = Policy.load(path)
    assert loaded.to_json() == policy.to_json()
    (tmp_path / "x.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError):
        Policy.load(tmp_path / "x.json")


def test_cli_end_to_end_and_gate(tmp_path, capsys):
    write_csv(tmp_path / "train.csv", synthetic(25, seed=21))
    write_csv(tmp_path / "val.csv", synthetic(12, seed=22))
    write_csv(tmp_path / "test.csv", synthetic(12, seed=23))
    m, p = str(tmp_path / "m.joblib"), str(tmp_path / "p.json")
    assert main(["train", str(tmp_path / "train.csv"), "--out", m]) == 0
    assert main(["tune", m, str(tmp_path / "val.csv"), "--out", p,
                 "--always-human", "legal_complaint"]) == 0
    md = tmp_path / "r.md"
    assert main(["report", m, p, str(tmp_path / "test.csv"), "--md", str(md),
                 "--max-sensitive-leaks", "0"]) == 0
    assert "Precision of automated routes" in md.read_text()
    # an impossible gate must fail with exit 1
    assert main(["report", m, p, str(tmp_path / "test.csv"), "--json", str(tmp_path / "r.json"),
                 "--min-auto-precision", "1.01"]) == 1
    capsys.readouterr()
    assert main(["route", m, p, "forgot my password"]) == 0
    line = json.loads(capsys.readouterr().out.strip())
    assert line["intent"] == "password_reset"
    assert main(["report", m, p, str(tmp_path / "missing.csv")]) == 2
