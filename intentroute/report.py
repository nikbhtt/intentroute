"""Evaluate a model + policy on labelled messages."""
from __future__ import annotations

from collections import Counter

from .data import Example
from .model import IntentModel
from .policy import Policy, route


def _reason_group(reason: str) -> str:
    for prefix in ("low confidence", "escalation keyword", "ambiguous"):
        if reason.startswith(prefix):
            return prefix
    return reason


def evaluate(model: IntentModel, policy: Policy, rows: list[Example]) -> dict:
    decisions = route(model, policy, [r.text for r in rows])
    per: dict[str, dict] = {}
    reasons: Counter[str] = Counter()
    misroutes = []
    sensitive_leaks = []
    for r, d in zip(rows, decisions):
        g = per.setdefault(r.intent, {"support": 0, "auto": 0, "auto_correct": 0})
        g["support"] += 1
        if d.action == "auto":
            p = per.setdefault(d.intent, {"support": 0, "auto": 0, "auto_correct": 0})
            p["auto"] += 1
            if d.intent == r.intent:
                p["auto_correct"] += 1
            else:
                misroutes.append({"text": r.text, "gold": r.intent, "routed_to": d.intent,
                                  "confidence": d.confidence})
            if r.intent in policy.always_human:
                sensitive_leaks.append({"text": r.text, "gold": r.intent, "routed_to": d.intent})
        else:
            reasons[_reason_group(d.reason)] += 1
    for k, g in per.items():
        g["precision"] = round(g["auto_correct"] / g["auto"], 4) if g["auto"] else None
        g["coverage"] = round(g["auto_correct"] / g["support"], 4) if g["support"] else 0.0
    n_auto = sum(1 for d in decisions if d.action == "auto")
    n_ok = n_auto - len(misroutes)
    return {
        "messages": len(rows),
        "automated": n_auto,
        "automation_rate": round(n_auto / len(rows), 4) if rows else 0.0,
        "auto_precision": round(n_ok / n_auto, 4) if n_auto else None,
        "handoff_reasons": dict(sorted(reasons.items())),
        "per_intent": dict(sorted(per.items())),
        "misroutes": misroutes,
        "sensitive_leaks": sensitive_leaks,
    }


def to_markdown(rep: dict, policy: Policy) -> str:
    ap = rep["auto_precision"]
    lines = [
        "# intentroute report",
        "",
        f"- Messages: {rep['messages']}",
        f"- Automated: {rep['automated']} ({rep['automation_rate']:.0%})",
        f"- Precision of automated routes: {'n/a' if ap is None else f'{ap:.1%}'} "
        f"(target {policy.target_precision:.0%})",
        f"- Sensitive messages auto-routed: {len(rep['sensitive_leaks'])}",
        "",
        "| Intent | Support | Auto-routed | Precision | Coverage | Threshold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, g in rep["per_intent"].items():
        th = policy.thresholds.get(k)
        ths = "always human" if k in policy.always_human else (
            "never" if th is None or th.threshold is None else f"{th.threshold:.2f}")
        prec = "n/a" if g["precision"] is None else f"{g['precision']:.0%}"
        lines.append(f"| {k} | {g['support']} | {g['auto']} | {prec} | {g['coverage']:.0%} | {ths} |")
    lines += ["", "## Handoff reasons", ""]
    lines += [f"- {k}: {v}" for k, v in rep["handoff_reasons"].items()] or ["- none"]
    if rep["misroutes"]:
        lines += ["", "## Misroutes", "", "| Message | Gold | Routed to | Confidence |", "|---|---|---|---:|"]
        for m in rep["misroutes"]:
            lines.append(f"| {m['text']} | {m['gold']} | {m['routed_to']} | {m['confidence']:.2f} |")
    return "\n".join(lines) + "\n"
