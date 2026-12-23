# intentroute

[![CI](https://github.com/nikbhtt/intentroute/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/intentroute/actions/workflows/ci.yml)

Route support messages to automated flows **only when the model is confident enough**, and hand everything else to a human, with a stated reason.

Most intent classifiers in support tools use one global confidence cut-off (say 0.7). That cut is too strict for easy intents and too loose for hard ones. intentroute tunes a **separate threshold per intent** on a validation set, so each automated route meets a precision target you pick (for example 95%). Intents that can't reach the target are never automated.

## What it does

- **Classifier:** TF-IDF on word 1–2-grams plus character 3–5-grams, fed to multinomial logistic regression. The character n-grams make it robust to typos like "pasword" or "refnud".
- **Per-intent threshold tuning:** for each intent it finds the lowest confidence cut whose auto-routed validation messages meet the precision target.
  - A cut must keep at least `--min-support` messages, so a threshold is never set from two lucky examples.
  - A cut never splits tied scores.
- **Handoff rules,** checked in this order:
  1. An escalation keyword sends the message to the `priority-human` queue. Defaults: lawyer, court, chargeback, fraud, police, legal notice. Matching is whole-word, so "courtesy" doesn't trigger it. It is deliberately conservative: "food court" still goes to a human.
  2. Sensitive intents (`--always-human`) are never automated.
  3. Intents that never met the target are handed off.
  4. Confidence below the intent's threshold is handed off.
  5. Ambiguous messages, where the top two intents are closer than `--min-margin`, are handed off.
- **Report:**
  - automation rate and the precision of automated routes;
  - per-intent precision and coverage;
  - handoff reasons and a list of every misroute;
  - a count of sensitive messages that were wrongly automated.
- **CI gate:** `--min-auto-precision` and `--max-sensitive-leaks` make the command exit with code 1 when a retrained model gets worse.

## Quick start

```bash
pip install -e .
cd examples
python make_data.py                    # synthetic train/val/test CSVs (text,intent)
intentroute train train.csv --out model.joblib
intentroute tune model.joblib val.csv --out policy.json --target-precision 0.95 \
    --always-human legal_complaint
intentroute report model.joblib policy.json test.csv --md report.md \
    --min-auto-precision 0.95 --max-sensitive-leaks 0
intentroute route model.joblib policy.json "where is order #99812" "my lawyer will call"
```

`route` prints one JSON decision per message:

```json
{"text": "where is order #99812", "intent": "order_status", "confidence": 0.9399, "action": "auto", "reason": "confident", "queue": "order_status"}
{"text": "my lawyer will call", "intent": "legal_complaint", "confidence": 0.7829, "action": "handoff", "reason": "escalation keyword 'lawyer'", "queue": "priority-human"}
```

## Example result

[examples/report.md](examples/report.md) is the report on the bundled test set. On that set, 83% of the 183 messages were automated and 99.3% of the automated routes were correct. No legal complaint was automated. The one misroute was "cannot log in to cancel my subscription", which went to cancellation instead of password reset.

**Read those numbers with care.** The bundled data is synthetic and template-based, so the scores are far higher than you would get on real tickets. The data exists so the pipeline runs end to end with no customer data. Train and tune on your own labelled messages, and keep the validation and test sets separate.

## Using your own data

Use a CSV with the columns `text,intent`. You need at least two intents. In practice, aim for 30 or more examples per intent in training and 15 or more in validation. Tune on validation data and report on a test set the model hasn't seen.

The validation set decides the thresholds, so it should look like real traffic: typos, mixed intents, short messages.

`policy.json` is plain JSON. You can review it, edit the keyword list, or pin thresholds by hand.

## Notes

- Model files are saved with joblib (pickle). Only load model files you produced yourself.
- Works with scikit-learn 1.3 and later. On 1.10 and later it passes `alpha = 1/C` instead of the deprecated `C`.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

The tests cover:
- the threshold maths (lowest cut that meets the target, minimum support, tied scores);
- handoff rule order and whole-word keyword matching;
- model and policy round trips;
- that the precision target holds and no sensitive message is automated;
- the CLI end to end, including the failing gate.

MIT licensed.
