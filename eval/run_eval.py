"""Automated evaluation runner for Resume vs. JD Skill Gap & Interview Prep Agent.

Supports two modes:
- `--mode full`: Executes the complete 3-node LangGraph + Ollama 4B + MCP pipeline over
  `eval/dataset.json`, validates Pydantic structured outputs, checks exact deterministic
  overlap scores, and logs numeric scores to Langfuse Datasets.
- `--mode deterministic`: Runs offline deterministic verification of `compute_skill_overlap`
  and Pydantic schema validation across all 12 cases (zero Ollama dependency, ideal for CI).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from src.agent.graph import run_pipeline
from src.agent.mcp_server import compute_skill_overlap_core
from src.config import get_langfuse_client, settings
from src.schemas import ExtractedSkills, GapAnalysisResult, InterviewPrepSheet

console = Console()
DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
DATASET_NAME = "resume-jd-gap-eval-v1"


def _set_f1(predicted: list[str], expected: list[str]) -> float:
    pred_set = {s.strip().lower() for s in predicted}
    exp_set = {s.strip().lower() for s in expected}
    if not pred_set and not exp_set:
        return 1.0
    if not pred_set or not exp_set:
        return 0.0
    tp = len(pred_set & exp_set)
    precision = tp / len(pred_set)
    recall = tp / len(exp_set)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _sync_langfuse_dataset(cases: list[dict[str, Any]]) -> Any | None:
    client = get_langfuse_client()
    if client is None:
        return None
    try:
        client.create_dataset(
            name=DATASET_NAME,
            description="12 curated Resume vs. JD skill gap test cases with exact deterministic overlap ground truth.",
        )
    except Exception:
        pass

    for case in cases:
        try:
            client.create_dataset_item(
                dataset_name=DATASET_NAME,
                id=case["id"],
                input={"resume_text": case["resume_text"], "jd_text": case["jd_text"]},
                expected_output={
                    "overlap_score": case["expected_overlap_score"],
                    "gap_severity": case["expected_gap_severity"],
                    "missing_skills": case["expected_missing_skills"],
                },
            )
        except Exception:
            pass
    return client


def run_deterministic_eval(cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for case in cases:
        t0 = time.perf_counter()
        extracted = ExtractedSkills(
            candidate_name=case["candidate_name"],
            role_title=case["role_title"],
            resume_skills=case["expected_resume_skills"],
            jd_required_skills=case["expected_jd_skills"],
        )
        gap_raw = compute_skill_overlap_core(
            resume_skills=extracted.resume_skills,
            jd_skills=extracted.jd_required_skills,
        )
        gap = GapAnalysisResult.model_validate(gap_raw)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        exact_overlap = gap.overlap_score == case["expected_overlap_score"]
        severity_match = gap.gap_severity == case["expected_gap_severity"]
        missing_f1 = _set_f1(gap.missing_skills, case["expected_missing_skills"])

        results.append(
            {
                "id": case["id"],
                "schema_valid": 1.0,
                "overlap_exact_match": 1.0 if exact_overlap else 0.0,
                "severity_match": 1.0 if severity_match else 0.0,
                "missing_skills_f1": missing_f1,
                "predicted_overlap": gap.overlap_score,
                "expected_overlap": case["expected_overlap_score"],
                "latency_ms": latency_ms,
            }
        )
    return _summarize_results(results, mode="deterministic")


async def run_full_eval(cases: list[dict[str, Any]], use_mcp: bool) -> dict[str, Any]:
    lf_client = _sync_langfuse_dataset(cases)
    results = []

    for case in cases:
        t0 = time.perf_counter()
        schema_valid = 0.0
        overlap_exact = 0.0
        missing_f1 = 0.0
        predicted_overlap = -1.0

        try:
            state = await run_pipeline(
                resume_text=case["resume_text"],
                jd_text=case["jd_text"],
                use_mcp=use_mcp,
                session_id=f"eval-{case['id']}",
                tags=["eval", DATASET_NAME],
            )
            ExtractedSkills.model_validate(state["extracted_skills"])
            gap = GapAnalysisResult.model_validate(state["gap_analysis"])
            InterviewPrepSheet.model_validate(state["interview_prep"])
            schema_valid = 1.0

            predicted_overlap = gap.overlap_score
            overlap_exact = 1.0 if abs(gap.overlap_score - case["expected_overlap_score"]) < 0.01 else 0.0
            missing_f1 = _set_f1(gap.missing_skills, case["expected_missing_skills"])
        except Exception as exc:
            console.print(f"[red]Case {case['id']} failed: {exc}[/red]")

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        if lf_client is not None:
            try:
                trace = lf_client.trace(
                    name=f"eval_{case['id']}",
                    session_id=f"eval-{case['id']}",
                    tags=["eval", DATASET_NAME, f"model:{settings.ollama_model}"],
                )
                lf_client.score(trace_id=trace.id, name="pydantic_schema_valid", value=schema_valid)
                lf_client.score(trace_id=trace.id, name="overlap_exact_match", value=overlap_exact)
                lf_client.score(trace_id=trace.id, name="missing_skills_f1", value=missing_f1)
                lf_client.score(trace_id=trace.id, name="latency_ms", value=latency_ms)
            except Exception:
                pass

        results.append(
            {
                "id": case["id"],
                "schema_valid": schema_valid,
                "overlap_exact_match": overlap_exact,
                "missing_skills_f1": missing_f1,
                "predicted_overlap": predicted_overlap,
                "expected_overlap": case["expected_overlap_score"],
                "latency_ms": latency_ms,
            }
        )

    if lf_client is not None:
        lf_client.flush()

    return _summarize_results(results, mode="full")


def _summarize_results(results: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(results)
    summary = {
        "mode": mode,
        "total_cases": n,
        "schema_valid_rate": round(sum(r["schema_valid"] for r in results) / n * 100, 2),
        "overlap_exact_match_rate": round(sum(r["overlap_exact_match"] for r in results) / n * 100, 2),
        "avg_missing_skills_f1": round(sum(r["missing_skills_f1"] for r in results) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 2),
        "cases": results,
    }

    table = Table(title=f"Evaluation Summary ({mode} mode | {n} cases)")
    table.add_column("Case ID", style="cyan")
    table.add_column("Schema OK", justify="center")
    table.add_column("Pred %", justify="right")
    table.add_column("Exp %", justify="right")
    table.add_column("Exact Match", justify="center")
    table.add_column("Missing F1", justify="right")
    table.add_column("Latency (ms)", justify="right")

    for r in results:
        table.add_row(
            r["id"],
            "PASS" if r["schema_valid"] == 1.0 else "FAIL",
            f"{r['predicted_overlap']:.2f}",
            f"{r['expected_overlap']:.2f}",
            "PASS" if r["overlap_exact_match"] == 1.0 else "FAIL",
            f"{r['missing_skills_f1']:.2f}",
            f"{r['latency_ms']:.2f}",
        )
    console.print(table)
    console.print(
        f"[bold]Totals:[/bold] Schema Valid: {summary['schema_valid_rate']}% | "
        f"Exact Overlap Match: {summary['overlap_exact_match_rate']}% | "
        f"Avg Missing-Skills F1: {summary['avg_missing_skills_f1']} | "
        f"Avg Latency: {summary['avg_latency_ms']} ms"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated evaluation on eval/dataset.json")
    parser.add_argument(
        "--mode",
        choices=["deterministic", "full"],
        default="full",
        help="Use 'deterministic' for offline tool/schema check or 'full' for end-to-end Ollama+MCP eval.",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="In full mode, invoke local Python tool functions instead of spawning stdio MCP subprocesses.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="",
        help="Optional path to write evaluation summary JSON.",
    )
    args = parser.parse_args()

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.mode == "deterministic":
        summary = run_deterministic_eval(cases)
    else:
        summary = asyncio.run(run_full_eval(cases, use_mcp=not args.no_mcp))

    if args.save:
        Path(args.save).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        console.print(f"[green]Evaluation report saved to {args.save}[/green]")


if __name__ == "__main__":
    main()
