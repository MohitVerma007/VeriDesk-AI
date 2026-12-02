# Task 07 — Minimal React UI (time-box: 45-60 minutes)

Read `AGENTS.md`. Do only this task. Backend (Tasks 01-06) must be complete and passing.

## Goal
A small, clean chat UI that makes the agent's behavior visible in a demo.

## Build (`frontend/`, React + Vite + TypeScript)
- Single chat screen: message list, input box, send button, loading state, error state.
- For each assistant message show:
  - **Source chips** (file names) when `sources` is not empty.
  - **Tool call badges** (name + ok/failed) when `tool_calls` is not empty.
  - A **"Fallback"** badge when `fallback=true` and a **"Handoff to human"** notice when `handoff=true`.
  - An expandable **"Trace"** panel that fetches `GET /traces/{trace_id}` and shows the steps.
- Keeps `history` and sends it with each request.
- API base URL from `VITE_API_URL`. Enable CORS on the backend for the dev origin only.
- Simple, readable CSS. Works on a laptop screen and a phone width.

## Do NOT
- No auth, routing, state-management libraries, UI kits, or animations.
- Do not change backend behavior except adding CORS config.
- Do not spend time on pixel polish.

## Acceptance criteria
- `npm run build` succeeds with no TypeScript errors.
- Manual demo checklist in README passes: (1) policy question with sources, (2) order lookup with tool badge,
  (3) out-of-scope question showing fallback/handoff, (4) trace panel opens.
- One or two component tests are optional; a clean build is required.

## Report
End with the report format from AGENTS.md section 12.
