# Langfuse Trace & Evaluation Dashboard Proof

Place your exported Langfuse screenshots and trace JSON files in this directory before final submission:

1. `trace_tree_screenshot.png` — Screenshot of a full 3-stage trace (`extract_skills` → `score_gap` → `generate_questions`) showing MCP tool inputs/outputs, per-stage latency, and token usage.
2. `eval_dashboard_screenshot.png` — Screenshot of the Langfuse Dataset (`resume-jd-gap-eval-v1`) evaluation run showing `pydantic_schema_valid`, `overlap_exact_match`, and `missing_skills_f1` numeric scores.
3. `sample_trace_export.json` — Included reference JSON export illustrating the expected 3-stage span hierarchy and metadata tags.
