"""Local FastMCP server exposing 2 narrowly typed deterministic tools:
1. compute_skill_overlap
2. save_prep_sheet

Combined with 2 read-only tools from @modelcontextprotocol/server-filesystem
(`read_file`, `list_directory`), the agent stays strictly within the <= 4 tool cap.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Canonical skill alias dictionary for deterministic normalization
SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "node": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "vuejs": "vue.js",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "kube": "kubernetes",
    "tf": "tensorflow",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "ci/cd": "ci/cd",
    "cicd": "ci/cd",
    "github actions": "github actions",
    "rest": "rest apis",
    "restful apis": "rest apis",
    "rest api": "rest apis",
    "fastapi": "fastapi",
    "fast api": "fastapi",
    "langgraph": "langgraph",
    "langchain": "langchain",
    "pytorch": "pytorch",
    "sql": "sql",
    "nosql": "nosql",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "airflow": "apache airflow",
    "kafka": "apache kafka",
    "docker": "docker",
    "terraform": "terraform",
    "linux": "linux",
    "git": "git",
    "graphql": "graphql",
    "redis": "redis",
    "pandas": "pandas",
    "numpy": "numpy",
    "tableau": "tableau",
    "powerbi": "power bi",
    "power bi": "power bi",
    "selenium": "selenium",
    "playwright": "playwright",
    "pytest": "pytest",
    "prometheus": "prometheus",
    "grafana": "grafana",
    "siem": "siem",
    "owasp": "owasp",
    "ollama": "ollama",
    "mcp": "mcp",
}


def normalize_skill(skill: str) -> str:
    """Normalize a skill string to its canonical lowercase token."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    return SKILL_ALIASES.get(cleaned, cleaned)


def compute_skill_overlap_core(
    resume_skills: list[str],
    jd_skills: list[str],
) -> dict[str, Any]:
    """Pure deterministic skill overlap calculation (also unit-testable offline)."""
    resume_map: dict[str, str] = {}
    for s in resume_skills:
        norm = normalize_skill(s)
        if norm and norm not in resume_map:
            resume_map[norm] = norm

    jd_map: dict[str, str] = {}
    for s in jd_skills:
        norm = normalize_skill(s)
        if norm and norm not in jd_map:
            jd_map[norm] = norm

    resume_set = set(resume_map.keys())
    jd_set = set(jd_map.keys())

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)
    extra = sorted(resume_set - jd_set)

    total_jd = len(jd_set)
    overlap_score = round((len(matched) / total_jd) * 100.0, 2) if total_jd > 0 else 0.0

    if overlap_score >= 75.0:
        gap_severity = "LOW"
    elif overlap_score >= 45.0:
        gap_severity = "MEDIUM"
    else:
        gap_severity = "HIGH"

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "overlap_score": overlap_score,
        "gap_severity": gap_severity,
        "total_jd_skills": total_jd,
        "total_matched_skills": len(matched),
    }


def save_prep_sheet_core(
    candidate_name: str,
    role_title: str,
    overlap_score: float,
    matched_skills: list[str],
    missing_skills: list[str],
    questions_json: str,
    study_priorities: list[str] | None = None,
    summary: str = "",
    output_dir: str = "data/prep_sheets",
) -> dict[str, Any]:
    """Persist a formatted Markdown interview prep sheet to disk."""
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    safe_candidate = re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate_name.strip()).strip("_") or "candidate"
    safe_role = re.sub(r"[^a-zA-Z0-9_-]+", "_", role_title.strip()).strip("_") or "role"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    file_path = out_path / f"{safe_candidate}_{safe_role}_{timestamp}_prep.md"

    try:
        questions = json.loads(questions_json) if isinstance(questions_json, str) else questions_json
    except json.JSONDecodeError:
        questions = []

    lines: list[str] = [
        f"# Interview Prep Sheet: {candidate_name} — {role_title}",
        "",
        f"**Deterministic Skill Coverage:** {overlap_score:.2f}%  ",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]
    if summary:
        lines.extend(["## Readiness Summary", "", summary, ""])

    lines.extend(
        [
            "## Skill Coverage Breakdown",
            "",
            f"- **Matched Skills ({len(matched_skills)}):** {', '.join(matched_skills) if matched_skills else 'None'}",
            f"- **Missing Skills / Gaps ({len(missing_skills)}):** {', '.join(missing_skills) if missing_skills else 'None'}",
            "",
        ]
    )

    if study_priorities:
        lines.extend(["## Priority Study Topics", ""])
        for idx, topic in enumerate(study_priorities, start=1):
            lines.append(f"{idx}. {topic}")
        lines.append("")

    lines.extend(["## Targeted Interview Questions", ""])
    for idx, q in enumerate(questions, start=1):
        skill = q.get("skill", "General")
        category = q.get("category", "gap_probe")
        difficulty = q.get("difficulty", "Mid")
        question_text = q.get("question", "")
        rubric = q.get("what_to_listen_for", "")
        lines.extend(
            [
                f"### Q{idx}. [{category} | {difficulty}] — {skill}",
                f"**Question:** {question_text}",
                f"**What to listen for:** {rubric}",
                "",
            ]
        )

    file_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "status": "saved",
        "file_path": str(file_path),
        "question_count": len(questions),
    }


def _build_mcp_server():
    from fastmcp import FastMCP

    mcp = FastMCP("resume-jd-gap-tools")

    @mcp.tool()
    def compute_skill_overlap(
        resume_skills: list[str],
        jd_skills: list[str],
    ) -> dict[str, Any]:
        """Deterministically compute exact skill overlap percentage, matched skills, and missing skill gaps."""
        return compute_skill_overlap_core(resume_skills=resume_skills, jd_skills=jd_skills)

    @mcp.tool()
    def save_prep_sheet(
        candidate_name: str,
        role_title: str,
        overlap_score: float,
        matched_skills: list[str],
        missing_skills: list[str],
        questions_json: str,
        study_priorities: list[str] | None = None,
        summary: str = "",
        output_dir: str = "data/prep_sheets",
    ) -> dict[str, Any]:
        """Save the generated interview prep sheet as a formatted Markdown file and return its path."""
        return save_prep_sheet_core(
            candidate_name=candidate_name,
            role_title=role_title,
            overlap_score=overlap_score,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            questions_json=questions_json,
            study_priorities=study_priorities,
            summary=summary,
            output_dir=output_dir,
        )

    return mcp


if __name__ == "__main__":
    server = _build_mcp_server()
    server.run(transport="stdio")
