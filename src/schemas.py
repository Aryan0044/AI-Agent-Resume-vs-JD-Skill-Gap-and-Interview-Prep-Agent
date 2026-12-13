"""Pydantic v2 structured output schemas for all 3 pipeline stages."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class ExtractedSkills(BaseModel):
    """Stage 1 output: structured skill extraction from Resume and JD."""

    candidate_name: str = Field(
        ...,
        description="Candidate full name extracted from the resume (or 'Unknown Candidate').",
    )
    role_title: str = Field(
        ...,
        description="Target job title extracted from the Job Description.",
    )
    resume_skills: list[str] = Field(
        default_factory=list,
        description="Canonical technical and domain skills explicitly present in the resume.",
    )
    jd_required_skills: list[str] = Field(
        default_factory=list,
        description="Canonical required skills explicitly listed in the Job Description.",
    )
    jd_preferred_skills: list[str] = Field(
        default_factory=list,
        description="Optional/nice-to-have skills mentioned in the Job Description.",
    )

    @field_validator("resume_skills", "jd_required_skills", "jd_preferred_skills", mode="before")
    @classmethod
    def _dedupe_and_strip(cls, value: list[str]) -> list[str]:
        if not value:
            return []
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            norm = str(item).strip()
            key = norm.lower()
            if norm and key not in seen:
                seen.add(key)
                cleaned.append(norm)
        return cleaned


class GapAnalysisResult(BaseModel):
    """Stage 2 output: deterministic skill overlap computed via FastMCP."""

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    extra_skills: list[str] = Field(default_factory=list)
    overlap_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Exact deterministic percentage: len(matched) / len(jd_required) * 100.",
    )
    gap_severity: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="LOW (>=75%), MEDIUM (45%–74.99%), HIGH (<45%).",
    )
    total_jd_skills: int = Field(..., ge=0)
    total_matched_skills: int = Field(..., ge=0)


class InterviewQuestion(BaseModel):
    """A single targeted interview question anchored to a skill gap or strength."""

    skill: str = Field(..., description="Specific missing or matched skill being probed.")
    category: Literal["gap_probe", "depth_check", "system_design", "behavioral"] = Field(
        ...,
        description="Question category.",
    )
    difficulty: Literal["Junior", "Mid", "Senior"] = Field(...)
    question: str = Field(..., min_length=15, description="Clear, actionable interview question.")
    what_to_listen_for: str = Field(
        ...,
        min_length=10,
        description="Concise rubric bullet describing a strong candidate response.",
    )


class InterviewPrepSheet(BaseModel):
    """Stage 3 output: targeted interview questions and prep plan."""

    summary: str = Field(..., description="2-sentence executive summary of candidate readiness.")
    questions: list[InterviewQuestion] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="3 to 8 targeted interview questions prioritized by missing skills.",
    )
    study_priorities: list[str] = Field(
        default_factory=list,
        description="Top 3–5 concrete topics the candidate should review before the interview.",
    )
