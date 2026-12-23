# intentroute report

- Messages: 183
- Automated: 151 (83%)
- Precision of automated routes: 99.3% (target 95%)
- Sensitive messages auto-routed: 0

| Intent | Support | Auto-routed | Precision | Coverage | Threshold |
|---|---:|---:|---:|---:|---:|
| address_change | 27 | 26 | 100% | 96% | 0.62 |
| cancel_subscription | 26 | 26 | 96% | 96% | 0.71 |
| legal_complaint | 26 | 0 | n/a | 0% | always human |
| order_status | 25 | 23 | 100% | 92% | 0.60 |
| password_reset | 26 | 24 | 100% | 92% | 0.74 |
| product_bug | 26 | 25 | 100% | 96% | 0.67 |
| refund_request | 27 | 27 | 100% | 100% | 0.45 |

## Handoff reasons

- escalation keyword: 21
- low confidence: 6
- sensitive intent: 5

## Misroutes

| Message | Gold | Routed to | Confidence |
|---|---|---|---:|
| cannot log in to cancel my subscription | password_reset | cancel_subscription | 0.88 |
