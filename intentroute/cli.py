"""Command line: train, tune, route, report."""
from __future__ import annotations

import argparse
import json
import sys

from .data import DataError, load_csv
from .model import IntentModel
from .policy import Policy, build_policy, route
from .report import evaluate, to_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="intentroute", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a model from a text,intent CSV")
    t.add_argument("csv")
    t.add_argument("--out", required=True)
    t.add_argument("--c", type=float, default=4.0)

    u = sub.add_parser("tune", help="tune per-intent thresholds on a validation CSV")
    u.add_argument("model")
    u.add_argument("csv")
    u.add_argument("--out", required=True)
    u.add_argument("--target-precision", type=float, default=0.95)
    u.add_argument("--min-margin", type=float, default=0.15)
    u.add_argument("--min-support", type=int, default=5)
    u.add_argument("--always-human", default="", help="comma-separated intents never automated")

    r = sub.add_parser("route", help="route messages (args, or one per line on stdin)")
    r.add_argument("model")
    r.add_argument("policy")
    r.add_argument("text", nargs="*")

    e = sub.add_parser("report", help="evaluate model + policy on a labelled test CSV")
    e.add_argument("model")
    e.add_argument("policy")
    e.add_argument("csv")
    e.add_argument("--md")
    e.add_argument("--json")
    e.add_argument("--min-auto-precision", type=float)
    e.add_argument("--max-sensitive-leaks", type=int)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "train":
            IntentModel.train(load_csv(a.csv), c=a.c).save(a.out)
            print(f"model written to {a.out}")
        elif a.cmd == "tune":
            human = [x.strip() for x in a.always_human.split(",") if x.strip()]
            pol = build_policy(IntentModel.load(a.model), load_csv(a.csv), a.target_precision,
                               a.min_margin, human, min_support=a.min_support)
            pol.save(a.out)
            for k, v in sorted(pol.thresholds.items()):
                th = "never (always hand off)" if v.threshold is None else f"{v.threshold:.2f}"
                print(f"{k:22s} threshold {th:24s} val coverage {v.val_coverage:.0%}")
        elif a.cmd == "route":
            texts = a.text or [ln.strip() for ln in sys.stdin if ln.strip()]
            for d in route(IntentModel.load(a.model), Policy.load(a.policy), texts):
                print(json.dumps(vars(d), ensure_ascii=False))
        elif a.cmd == "report":
            pol = Policy.load(a.policy)
            rep = evaluate(IntentModel.load(a.model), pol, load_csv(a.csv))
            md = to_markdown(rep, pol)
            if a.md:
                open(a.md, "w", encoding="utf-8").write(md)
            if a.json:
                open(a.json, "w", encoding="utf-8").write(json.dumps(rep, indent=2) + "\n")
            if not a.md and not a.json:
                print(md)
            failed = []
            if a.min_auto_precision is not None and (rep["auto_precision"] or 0) < a.min_auto_precision:
                failed.append(f"auto precision {rep['auto_precision']} < {a.min_auto_precision}")
            if a.max_sensitive_leaks is not None and len(rep["sensitive_leaks"]) > a.max_sensitive_leaks:
                failed.append(f"{len(rep['sensitive_leaks'])} sensitive messages auto-routed")
            if failed:
                print("GATE FAILED: " + "; ".join(failed), file=sys.stderr)
                return 1
    except (DataError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
