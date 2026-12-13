"""LangGraph Sequential Plan-and-Execute Pipeline:
   extract_skills -> score_gap -> generate_questions

Constraints enforced:
- Local ~4B Ollama model with num_ctx=8192
- Official Filesystem MCP Server + Local FastMCP Server via langchain-mcp-adapters
- Active toolset strictly capped at <= 4 narrowly typed tools
- recursion_limit=6 to prevent infinite loops on 4B models
- Fine-grained Langfuse CallbackHandler tracing with per-stage latency & token metrics
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from src.agent.mcp_server import compute_skill_overlap_core, save_prep_sheet_core
from src.config import PROJECT_ROOT, create_langfuse_handler, get_llm, settings
from src.prompts import get_prompt
from src.schemas import ExtractedSkills, GapAnalysisResult, InterviewPrepSheet

ALLOWED_FS_TOOLS = ("read_file", "read_text_file", "list_directory")
ALLOWED_LOCAL_TOOLS = ("compute_skill_overlap", "save_prep_sheet")


class AgentState(TypedDict, total=False):
    resume_path: str
    jd_path: str
    resume_text: str
    jd_text: str
    extracted_skills: dict[str, Any]
    gap_analysis: dict[str, Any]
    interview_prep: dict[str, Any]
    prep_sheet_path: str
    stage_metrics: dict[str, dict[str, Any]]
    session_id: str
    errors: list[str]


def _extract_tool_payload(raw_result: Any) -> dict[str, Any]:
    """Normalize MCP tool return values (dict, JSON string, or content blocks) to a dict."""
    if isinstance(raw_result, dict):
        return raw_result
    if isinstance(raw_result, str):
        try:
            return json.loads(raw_result)
        except json.JSONDecodeError:
            return {"text": raw_result}
    if isinstance(raw_result, list) and raw_result:
        first = raw_result[0]
        if isinstance(first, dict) and "text" in first:
            try:
                return json.loads(first["text"])
            except json.JSONDecodeError:
                return {"text": first["text"]}
    return {"raw": str(raw_result)}


def _extract_text_payload(raw_result: Any) -> str:
    """Normalize Filesystem MCP read_file output to plain text."""
    if isinstance(raw_result, str):
        return raw_result
    if isinstance(raw_result, list):
        parts = []
        for block in raw_result:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if isinstance(raw_result, dict) and "text" in raw_result:
        return str(raw_result["text"])
    return str(raw_result)


def _filter_tools_strictly(all_tools: list[Any]) -> dict[str, Any]:
    """Enforce the <= 4 narrowly typed MCP tool cap for reliable 4B execution."""
    selected: dict[str, Any] = {}
    fs_read_selected = False

    for tool in all_tools:
        name = getattr(tool, "name", "")
        if name in ("read_file", "read_text_file") and not fs_read_selected:
            selected["read_file"] = tool
            fs_read_selected = True
        elif name == "list_directory" and "list_directory" not in selected:
            selected["list_directory"] = tool
        elif name in ALLOWED_LOCAL_TOOLS and name not in selected:
            selected[name] = tool

    if len(selected) > settings.max_tools:
        raise ValueError(
            f"Tool cap violated: {len(selected)} tools selected (max={settings.max_tools})."
        )
    return selected


def build_mcp_server_config() -> dict[str, dict[str, Any]]:
    """Configure both the official stdio Filesystem MCP server and our local FastMCP server."""
    mcp_script = str((PROJECT_ROOT / "src" / "agent" / "mcp_server.py").resolve())
    data_dir = str(settings.data_dir.resolve())
    return {
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", data_dir],
            "transport": "stdio",
        },
        "skill_gap_tools": {
            "command": sys.executable,
            "args": [mcp_script],
            "transport": "stdio",
        },
    }


def _build_workflow(tools_by_name: dict[str, Any], callbacks: list[Any]):
    """Compile the deterministic 3-node Sequential Plan-and-Execute LangGraph."""
    llm = get_llm()
    skill_extractor_llm = llm.with_structured_output(ExtractedSkills)
    question_gen_llm = llm.with_structured_output(InterviewPrepSheet)

    # ------------------------------------------------------------------
    # Node 1: extract_skills
    # ------------------------------------------------------------------
    async def extract_skills_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        resume_text = state.get("resume_text", "")
        jd_text = state.get("jd_text", "")

        # Read files via official Filesystem MCP server if text wasn't injected directly
        read_tool = tools_by_name.get("read_file")
        if not resume_text and state.get("resume_path"):
            if read_tool is not None:
                raw_resume = await read_tool.ainvoke(
                    {"path": str(Path(state["resume_path"]).resolve())},
                    config={"callbacks": callbacks, "tags": ["stage:extract_skills", "mcp:filesystem"]},
                )
                resume_text = _extract_text_payload(raw_resume)
            else:
                resume_text = Path(state["resume_path"]).read_text(encoding="utf-8")

        if not jd_text and state.get("jd_path"):
            if read_tool is not None:
                raw_jd = await read_tool.ainvoke(
                    {"path": str(Path(state["jd_path"]).resolve())},
                    config={"callbacks": callbacks, "tags": ["stage:extract_skills", "mcp:filesystem"]},
                )
                jd_text = _extract_text_payload(raw_jd)
            else:
                jd_text = Path(state["jd_path"]).read_text(encoding="utf-8")

        sys_prompt = get_prompt("resume_jd_extract_skills")
        user_msg = (
            f"=== CANDIDATE RESUME ===\n{resume_text}\n\n"
            f"=== JOB DESCRIPTION ===\n{jd_text}\n\n"
            "Extract candidate_name, role_title, resume_skills, jd_required_skills, and jd_preferred_skills."
        )

        extracted: ExtractedSkills = await skill_extractor_llm.ainvoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)],
            config={
                "callbacks": callbacks,
                "tags": ["stage:extract_skills"],
                "metadata": {"stage": "extract_skills", "schema": "ExtractedSkills"},
            },
        )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metrics = dict(state.get("stage_metrics", {}))
        metrics["extract_skills"] = {
            "latency_ms": latency_ms,
            "resume_skill_count": len(extracted.resume_skills),
            "jd_required_skill_count": len(extracted.jd_required_skills),
        }

        return {
            "resume_text": resume_text,
            "jd_text": jd_text,
            "extracted_skills": extracted.model_dump(),
            "stage_metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 2: score_gap
    # ------------------------------------------------------------------
    async def score_gap_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        extracted = state["extracted_skills"]
        resume_skills = extracted.get("resume_skills", [])
        jd_skills = extracted.get("jd_required_skills", [])

        overlap_tool = tools_by_name.get("compute_skill_overlap")
        if overlap_tool is not None:
            raw_gap = await overlap_tool.ainvoke(
                {"resume_skills": resume_skills, "jd_skills": jd_skills},
                config={"callbacks": callbacks, "tags": ["stage:score_gap", "mcp:fastmcp"]},
            )
            gap_dict = _extract_tool_payload(raw_gap)
        else:
            gap_dict = compute_skill_overlap_core(resume_skills=resume_skills, jd_skills=jd_skills)

        validated_gap = GapAnalysisResult.model_validate(gap_dict)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        metrics = dict(state.get("stage_metrics", {}))
        metrics["score_gap"] = {
            "latency_ms": latency_ms,
            "overlap_score": validated_gap.overlap_score,
            "gap_severity": validated_gap.gap_severity,
            "missing_count": len(validated_gap.missing_skills),
        }

        return {
            "gap_analysis": validated_gap.model_dump(),
            "stage_metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 3: generate_questions
    # ------------------------------------------------------------------
    async def generate_questions_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        extracted = state["extracted_skills"]
        gap = state["gap_analysis"]

        sys_prompt = get_prompt("resume_jd_generate_questions")
        user_msg = (
            f"Candidate: {extracted.get('candidate_name', 'Unknown Candidate')}\n"
            f"Target Role: {extracted.get('role_title', 'Target Role')}\n"
            f"Deterministic Overlap Score: {gap['overlap_score']}% ({gap['gap_severity']} gap)\n"
            f"Matched Skills: {', '.join(gap['matched_skills']) or 'None'}\n"
            f"Missing Skills (Priority Gaps): {', '.join(gap['missing_skills']) or 'None'}\n"
            f"Extra Candidate Skills: {', '.join(gap['extra_skills']) or 'None'}\n\n"
            "Generate EXACTLY 5 interview questions in the InterviewPrepSheet: "
            "cover every missing skill first, then add depth_check questions on matched skills to reach 5 total."
        )

        prep_sheet: InterviewPrepSheet = await question_gen_llm.ainvoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)],
            config={
                "callbacks": callbacks,
                "tags": ["stage:generate_questions"],
                "metadata": {"stage": "generate_questions", "schema": "InterviewPrepSheet"},
            },
        )

        # Persist Markdown prep sheet via local FastMCP tool
        save_tool = tools_by_name.get("save_prep_sheet")
        save_args = {
            "candidate_name": extracted.get("candidate_name", "Unknown Candidate"),
            "role_title": extracted.get("role_title", "Target Role"),
            "overlap_score": gap["overlap_score"],
            "matched_skills": gap["matched_skills"],
            "missing_skills": gap["missing_skills"],
            "questions_json": json.dumps([q.model_dump() for q in prep_sheet.questions]),
            "study_priorities": prep_sheet.study_priorities,
            "summary": prep_sheet.summary,
            "output_dir": str(settings.prep_sheet_dir),
        }

        if save_tool is not None:
            raw_save = await save_tool.ainvoke(
                save_args,
                config={"callbacks": callbacks, "tags": ["stage:generate_questions", "mcp:fastmcp"]},
            )
            save_result = _extract_tool_payload(raw_save)
        else:
            save_result = save_prep_sheet_core(**save_args)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metrics = dict(state.get("stage_metrics", {}))
        metrics["generate_questions"] = {
            "latency_ms": latency_ms,
            "question_count": len(prep_sheet.questions),
            "saved_path": save_result.get("file_path", ""),
        }

        return {
            "interview_prep": prep_sheet.model_dump(),
            "prep_sheet_path": save_result.get("file_path", ""),
            "stage_metrics": metrics,
        }

    graph = StateGraph(AgentState)
    graph.add_node("extract_skills", extract_skills_node)
    graph.add_node("score_gap", score_gap_node)
    graph.add_node("generate_questions", generate_questions_node)

    graph.add_edge(START, "extract_skills")
    graph.add_edge("extract_skills", "score_gap")
    graph.add_edge("score_gap", "generate_questions")
    graph.add_edge("generate_questions", END)

    return graph.compile()


async def run_pipeline(
    resume_path: str | None = None,
    jd_path: str | None = None,
    resume_text: str | None = None,
    jd_text: str | None = None,
    use_mcp: bool = True,
    session_id: str | None = None,
    tags: list[str] | None = None,
) -> AgentState:
    """Execute the 3-node Resume vs. JD Skill Gap pipeline with MCP tools and Langfuse tracing."""
    langfuse_handler, sid = create_langfuse_handler(session_id=session_id, tags=tags)
    callbacks = [langfuse_handler] if langfuse_handler is not None else []

    initial_state: AgentState = {
        "resume_path": resume_path or "",
        "jd_path": jd_path or "",
        "resume_text": resume_text or "",
        "jd_text": jd_text or "",
        "stage_metrics": {},
        "session_id": sid,
        "errors": [],
    }

    run_config = {
        "recursion_limit": settings.recursion_limit,
        "callbacks": callbacks,
        "run_name": "resume_jd_skill_gap_pipeline",
        "metadata": {
            "session_id": sid,
            "use_mcp": use_mcp,
            "model": settings.ollama_model,
        },
    }

    if not use_mcp:
        workflow = _build_workflow(tools_by_name={}, callbacks=callbacks)
        return await workflow.ainvoke(initial_state, config=run_config)

    from langchain_mcp_adapters.client import MultiServerMCPClient
    
    server_cfg = build_mcp_server_config()
    client = MultiServerMCPClient(server_cfg)
    '''
    # Compatible with langchain-mcp-adapters >= 0.1.0 (direct get_tools) and earlier context-manager API
    if hasattr(client, "__aenter__"):
        async with client as active_client:
            all_tools = active_client.get_tools()
            if hasattr(all_tools, "__await__"):
                all_tools = await all_tools
            tools_by_name = _filter_tools_strictly(all_tools)
            workflow = _build_workflow(tools_by_name=tools_by_name, callbacks=callbacks)
            result = await workflow.ainvoke(initial_state, config=run_config)
    else:
        all_tools = await client.get_tools()
        tools_by_name = _filter_tools_strictly(all_tools)
        workflow = _build_workflow(tools_by_name=tools_by_name, callbacks=callbacks)
        result = await workflow.ainvoke(initial_state, config=run_config)
    '''
    
    server_cfg = build_mcp_server_config()
    client = MultiServerMCPClient(server_cfg)
    all_tools = await client.get_tools()
    tools_by_name = _filter_tools_strictly(all_tools)
    workflow = _build_workflow(tools_by_name=tools_by_name, callbacks=callbacks)
    result = await workflow.ainvoke(initial_state, config=run_config)

    if langfuse_handler is not None and hasattr(langfuse_handler, "flush"):
        langfuse_handler.flush()

    return result
