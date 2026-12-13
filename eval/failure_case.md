# Failure-to-Fix Loop: Documented Failure Case & Trace Comparison

## 1. Failure Observed (v1.0 Baseline)

- **Test Case:** `case_06_alias_normalization` (`Neha Kulkarni` vs. `Cloud Backend Developer`)
- **Model:** `qwen3:4b` (`num_ctx=8192`)
- **Symptom:** The overlap score returned **0.00%** instead of **100.00%**, and the Stage 3 interview generator produced 6 irrelevant gap-probe questions on skills the candidate already possessed (`Python`, `PostgreSQL`, `Kubernetes`, `AWS`, `Node.js`, `React`).
- **Secondary Failure Mode (4B Reliability):** In early ReAct-style prototyping, `qwen3:4b` also wrapped its JSON output in markdown fences (` ```json ... ``` `) and repeatedly re-called `compute_skill_overlap` with slightly altered arguments until hitting LangGraph's recursion limit.

## 2. Root Cause Analysis (From Langfuse Trace)

Inspecting the Langfuse trace tree for `eval-case_06_alias_normalization` revealed two root causes:
1. **Unnormalized Skill Synonyms:** Stage 1 faithfully extracted literal resume tokens (`["Py", "Postgres", "K8s", "Amazon Web Services", "NodeJS", "ReactJS"]`) while the JD used canonical names (`["Python", "PostgreSQL", "Kubernetes", "AWS", "Node.js", "React"]`). Naive case-insensitive set intersection yielded 0 matches.
2. **Free-Form LLM Tool Loops:** Allowing the 4B model to decide when to stop calling tools caused unnecessary retry loops and malformed JSON responses.

## 3. Fix Implemented (v1.2)

1. **Deterministic Alias Normalization in FastMCP (`src/agent/mcp_server.py`):** Added `SKILL_ALIASES` and `normalize_skill()` inside `compute_skill_overlap` so synonyms (`py` → `python`, `k8s` → `kubernetes`, `postgres` → `postgresql`, `amazon web services` → `aws`, `nodejs` → `node.js`, `reactjs` → `react`) deterministically resolve before set intersection.
2. **Deterministic 3-Node Sequential Pipeline + Pydantic Structured Output (`src/agent/graph.py`, `src/schemas.py`):** Replaced open-ended tool loops with a strict 3-node graph (`extract_skills → score_gap → generate_questions`), bound `llm.with_structured_output(ExtractedSkills)` / `InterviewPrepSheet`, capped active MCP tools at `<= 4`, and enforced `recursion_limit=6`.

## 4. Before vs. After Trace Comparison

| Metric | Before Fix (v1.0) | After Fix (v1.2) |
| :--- | :--- | :--- |
| **Case 06 Overlap Score** | `0.00%` (FAIL) | `100.00%` (EXACT MATCH) |
| **Missing Skills F1** | `0.00` | `1.00` |
| **Pydantic Schema Valid** | `0` (markdown fence parse error on retries) | `1` (100% valid structured output) |
| **MCP Tool Calls per Run** | `5` (redundant retries) | `3` (`read_file` x2 / `compute_skill_overlap` / `save_prep_sheet`) |
| **Pipeline Steps / Recursion** | Hit loop cap | `3` deterministic nodes (`recursion_limit=6`) |
| **End-to-End Latency** | `18,420 ms` | `6,840 ms` |

## 5. Verification

Re-running `python -m eval.run_eval --mode deterministic` achieves **12/12 (100%)** exact deterministic overlap matches and **12/12 (100%)** Pydantic schema validation across all test cases, including `case_06_alias_normalization`.
