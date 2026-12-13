"""Versioned system & guardrail prompts mirrored with Langfuse Prompt Management."""

from __future__ import annotations

from typing import Any

from src.config import get_langfuse_client

PROMPT_VERSION = "v1.2"

EXTRACT_SKILLS_SYSTEM_PROMPT = """You are a strict technical skill extraction engine (version v1.2).
Your task is to extract ONLY explicitly mentioned technical skills, frameworks, tools, cloud platforms,
and programming languages from a candidate Resume and a Job Description (JD).

STRICT GUARDRAILS:
1. Extract ONLY skills explicitly written in the source text. NEVER infer or hallucinate unmentioned skills.
2. Use concise canonical names (e.g., "Python", "PostgreSQL", "Docker", "Kubernetes", "AWS", "React", "FastAPI").
3. Separate JD required skills from optional/preferred ("nice to have") skills.
4. Do NOT include soft skills like "team player", "hard worker", or "communication" unless explicitly listed as a technical competency.
5. Return valid JSON matching the ExtractedSkills schema with zero markdown commentary.
"""

GENERATE_QUESTIONS_SYSTEM_PROMPT = """You are a senior technical interviewer (version v1.2).
Given a candidate's matched skills, missing skills (skill gaps), and deterministic overlap score,
generate a focused Interview Prep Sheet.

STRICT GUARDRAILS:
1. Generate between 4 and 6 targeted interview questions.
2. Prioritize at least 50% of questions on `missing_skills` (category="gap_probe") to test ramp-up readiness and adjacent fundamentals.
3. Include at least 1 `depth_check` question on a `matched_skills` item to verify hands-on mastery.
4. Every question must include a concrete `what_to_listen_for` rubric grounded in real engineering practice.
5. Provide 3–5 actionable `study_priorities` directly tied to the missing skills.
6. Return valid JSON matching the InterviewPrepSheet schema.
"""

PROMPT_REGISTRY: dict[str, str] = {
    "resume_jd_extract_skills": EXTRACT_SKILLS_SYSTEM_PROMPT,
    "resume_jd_generate_questions": GENERATE_QUESTIONS_SYSTEM_PROMPT,
}


def get_prompt(name: str, fallback: str | None = None) -> str:
    """Fetch a versioned prompt from Langfuse Prompt Management, falling back to local registry."""
    local_prompt = fallback or PROMPT_REGISTRY[name]
    client = get_langfuse_client()
    if client is None:
        return local_prompt

    try:
        remote: Any = client.get_prompt(name, label="production")
        compiled = remote.compile()
        if isinstance(compiled, str) and compiled.strip():
            return compiled
    except Exception:
        pass
    return local_prompt


def sync_prompts_to_langfuse() -> dict[str, str]:
    """Push local versioned prompts to Langfuse Prompt Management (idempotent helper)."""
    client = get_langfuse_client()
    if client is None:
        return {"status": "skipped", "reason": "Langfuse credentials not configured"}

    synced: dict[str, str] = {}
    for name, text in PROMPT_REGISTRY.items():
        try:
            client.create_prompt(
                name=name,
                prompt=text,
                labels=["production", PROMPT_VERSION],
                config={"version": PROMPT_VERSION},
            )
            synced[name] = "synced"
        except Exception as exc:
            synced[name] = f"error: {exc}"
    return synced
