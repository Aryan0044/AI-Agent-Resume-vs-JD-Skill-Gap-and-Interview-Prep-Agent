"""CLI demo interface for the Resume vs. JD Skill Gap & Interview Prep Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent.graph import run_pipeline
from src.config import settings
from src.prompts import sync_prompts_to_langfuse

console = Console()


def _list_sample_files() -> None:
    resumes = sorted((settings.data_dir / "resumes").glob("*.txt"))
    jds = sorted((settings.data_dir / "jds").glob("*.txt"))

    table = Table(title="Available Sample Resumes & Job Descriptions")
    table.add_column("Type", style="cyan")
    table.add_column("Path", style="green")

    for r in resumes:
        table.add_row("Resume", str(r.relative_to(settings.data_dir.parent)))
    for j in jds:
        table.add_row("JD", str(j.relative_to(settings.data_dir.parent)))
    console.print(table)


def _render_result(result: dict) -> None:
    extracted = result.get("extracted_skills", {})
    gap = result.get("gap_analysis", {})
    prep = result.get("interview_prep", {})
    metrics = result.get("stage_metrics", {})

    header = (
        f"[bold]Candidate:[/bold] {extracted.get('candidate_name', 'N/A')}\n"
        f"[bold]Target Role:[/bold] {extracted.get('role_title', 'N/A')}\n"
        f"[bold]Deterministic Skill Coverage:[/bold] [bold cyan]{gap.get('overlap_score', 0.0):.2f}%[/bold cyan] "
        f"({gap.get('total_matched_skills', 0)}/{gap.get('total_jd_skills', 0)} required skills) | "
        f"Gap Severity: [bold yellow]{gap.get('gap_severity', 'N/A')}[/bold yellow]\n"
        f"[bold]Langfuse Session ID:[/bold] {result.get('session_id', 'N/A')}\n"
        f"[bold]Saved Prep Sheet:[/bold] {result.get('prep_sheet_path', 'N/A')}"
    )
    console.print(Panel(header, title="Skill Gap & Interview Prep Report", border_style="blue"))

    skill_table = Table(title="Skill Breakdown")
    skill_table.add_column("Category", style="bold")
    skill_table.add_column("Skills")
    skill_table.add_row("Matched", ", ".join(gap.get("matched_skills", [])) or "None")
    skill_table.add_row("Missing (Gaps)", ", ".join(gap.get("missing_skills", [])) or "None")
    skill_table.add_row("Extra", ", ".join(gap.get("extra_skills", [])) or "None")
    console.print(skill_table)

    q_table = Table(title="Targeted Interview Questions")
    q_table.add_column("#", style="cyan", width=3)
    q_table.add_column("Skill", style="magenta")
    q_table.add_column("Category", style="yellow")
    q_table.add_column("Question")
    for idx, q in enumerate(prep.get("questions", []), start=1):
        q_table.add_row(str(idx), q.get("skill", ""), q.get("category", ""), q.get("question", ""))
    console.print(q_table)

    m_table = Table(title="Per-Stage Pipeline Latency (ms)")
    m_table.add_column("Stage", style="cyan")
    m_table.add_column("Latency (ms)", justify="right")
    for stage, m in metrics.items():
        m_table.add_row(stage, f"{m.get('latency_ms', 0.0):.2f}")
    console.print(m_table)


async def _run_single(resume_path: str, jd_path: str, use_mcp: bool) -> None:
    console.print(
        f"[bold green]Running 3-node Sequential Pipeline[/bold green] "
        f"(model={settings.ollama_model}, num_ctx={settings.ollama_num_ctx}, "
        f"recursion_limit={settings.recursion_limit}, mcp={use_mcp})..."
    )
    result = await run_pipeline(
        resume_path=resume_path,
        jd_path=jd_path,
        use_mcp=use_mcp,
        tags=["cli-demo"],
    )
    _render_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume vs. JD Skill Gap & Interview Prep Agent (Ollama 4B + LangGraph + MCP + Langfuse)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="data/resumes/aarav_backend.txt",
        help="Path to candidate resume text file.",
    )
    parser.add_argument(
        "--jd",
        type=str,
        default="data/jds/senior_backend_engineer.txt",
        help="Path to target Job Description text file.",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Bypass stdio MCP subprocesses and invoke local Python tool functions directly.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all sample resumes and JDs in data/.",
    )
    parser.add_argument(
        "--sync-prompts",
        action="store_true",
        help="Push versioned local prompts to Langfuse Prompt Management.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to save full pipeline output JSON.",
    )
    args = parser.parse_args()

    if args.list:
        _list_sample_files()
        return

    if args.sync_prompts:
        res = sync_prompts_to_langfuse()
        console.print_json(json.dumps(res))
        return

    result = asyncio.run(
        run_pipeline(
            resume_path=args.resume,
            jd_path=args.jd,
            use_mcp=not args.no_mcp,
            tags=["cli-demo"],
        )
    )
    _render_result(result)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        console.print(f"[green]Saved JSON report to {args.json_out}[/green]")


if __name__ == "__main__":
    main()
