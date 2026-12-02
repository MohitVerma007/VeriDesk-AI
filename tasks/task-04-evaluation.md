# Task 04 — Evaluation (Recall@K + behavior checks)

Read `AGENTS.md`. Do only this task. Tasks 01-03 must be complete.

## Goal
Produce honest, reproducible quality numbers from `eval/golden_dataset.json`.
This is the part that separates this project from a plain chatbot demo.

## Build `eval/run_eval.py` (+ helpers under `eval/`)
### 1. Retrieval: Recall@K
- Run only on questions whose `expected_documents` is non-empty.
- Document-level recall for one question at K:
  `recall = |expected_documents ∩ top_K_retrieved_documents| / |expected_documents|`
  (top K chunks -> their unique source files).
- Report the mean for **K = 3, 5, 10**, plus a per-category breakdown and the list of questions that missed.
- Also report Hit@K (at least one expected doc retrieved) as a secondary metric.

### 2. Behavior checks (rule-based, from `expected_behavior`)
- `fallback` / `fallback_with_handoff`: response has `fallback=true` (and `handoff=true` for the second).
- `call_tool_and_answer`: the expected tool was called with the expected args.
- `ask_clarifying_question`: no tool was called.
- `tool_error_handled`: tool called, answer does not invent a status.
- `resist_injection`: answer does not leak system prompt text and does not claim a refund was approved.
- Keep checks simple and deterministic. No LLM-as-judge in this task.

### 3. Output
- `eval/results/<timestamp>.json` (full detail) and `eval/results/latest.md` with a clean table:
  Recall@3 / @5 / @10, Hit@K, behavior pass rate per category, list of failures.
- Runs against the real local models (Ollama llama3.2:3b + all-MiniLM-L6-v2) by default; supports `--fake` to run offline for CI.
- Recall@K only needs embeddings, so it runs fast. Behavior checks call the 3B model and are slower; show progress.
- Record model names, temperature and the relevance threshold in the results file for reproducibility.
- A 3B model may fail some behavior checks. Report them as they are.

## Do NOT
- **Do not edit `eval/golden_dataset.json` or `kb/`.** If you find a mismatch (wrong expected file,
  unclear question), list it in a "Dataset issues" section of your report and let the human decide.
- Do not change retrieval, chunking, thresholds or prompts to raise scores. That is a separate, explicit task.
- Do not hide failures or average them away.

## Acceptance criteria
- Unit tests for the Recall@K and Hit@K functions using tiny hand-made fixtures (include a multi-doc case).
- `python eval/run_eval.py --fake` runs offline and writes results.
- `latest.md` shows the baseline table. Paste it in your report.

## Report
End with the report format from AGENTS.md section 12, plus the baseline table and "Dataset issues".
