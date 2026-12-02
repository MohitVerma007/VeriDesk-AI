# Three-minute demo script

## 0:00–0:40 — Policy answer and source

Ask: “How many days to return an item?” Show the grounded response and its `returns_policy.md` source chip. Mention that the answer is based on the indexed knowledge base.

## 0:40–1:20 — Order tool

Ask: “What is the status of order ORD-1001?” Show the order lookup badge and the returned status. Point out that order facts come from the validated tool result.

## 1:20–1:50 — Out-of-scope fallback

Ask: “What is the weather in Delhi today?” Show the safe fallback and human handoff state. Explain that the agent does not invent an answer outside the store information.

## 1:50–2:25 — Trace a failure

Use the `trace_id` returned by the out-of-scope fallback above. Its trace records retrieval/decision/output for the safe fallback. Retrieve it from a terminal:

```sh
curl "https://<backend>/traces/<trace_id>"
```

Show the ordered retrieval, provider/tool, grounding, decision, and output steps. Do not reveal raw secrets on screen.

## 2:25–3:00 — Recall@K evaluation

Open `eval/results/latest.md` and show the Recall@3, Recall@5, and Recall@10 table plus behavior pass rates. State whether the run used real Gemini/Cloudflare providers or `--fake`; do not present fake-mode values as a live-provider result.
