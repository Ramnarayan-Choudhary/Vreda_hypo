"""
WandB tracker for AI-Researcher pipeline.
Tracks: LLM calls, token usage, costs, tool calls, errors, agent transitions.
Enable by setting WANDB_API_KEY in .env / setup.env
"""
import os
import time
import traceback
from typing import Optional

_run = None
_enabled = False
_step = 0
_run_totals = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_tokens": 0,
    "total_cost_usd": 0.0,
    "total_llm_calls": 0,
    "total_tool_calls": 0,
    "tool_errors": 0,
    "llm_errors": 0,
    "retries": 0,
    "context_truncations": 0,
}


def init(run_name: Optional[str] = None, config: Optional[dict] = None):
    """Call once at pipeline start. No-op if WANDB_API_KEY not set."""
    global _run, _enabled, _step, _run_totals
    api_key = os.getenv("WANDB_API_KEY", "").strip()
    if not api_key:
        print("[WandB] WANDB_API_KEY not set — tracking disabled.")
        return

    try:
        import wandb
        _run = wandb.init(
            project=os.getenv("WANDB_PROJECT", "ai-researcher"),
            entity=os.getenv("WANDB_ENTITY", None) or None,
            name=run_name or f"pipeline-{int(time.time())}",
            config=config or {},
            reinit=True,
        )
        _enabled = True
        _step = 0
        _run_totals = {k: 0 if isinstance(v, int) else 0.0 for k, v in _run_totals.items()}
        print(f"[WandB] Tracking enabled → {_run.url}")
    except Exception as e:
        print(f"[WandB] Failed to init: {e}")
        _enabled = False


def _next_step():
    global _step
    _step += 1
    return _step


def log_llm_call(
    agent_name: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_sec: float,
    cost_usd: float = 0.0,
    success: bool = True,
):
    """Log a single LLM API call."""
    global _run_totals
    if not _enabled:
        return

    _run_totals["total_llm_calls"] += 1
    _run_totals["total_input_tokens"] += input_tokens
    _run_totals["total_output_tokens"] += output_tokens
    _run_totals["total_tokens"] += input_tokens + output_tokens
    _run_totals["total_cost_usd"] += cost_usd
    if not success:
        _run_totals["llm_errors"] += 1

    try:
        import wandb
        wandb.log({
            # Per-call metrics
            "llm/agent": agent_name,
            "llm/model": model,
            "llm/input_tokens": input_tokens,
            "llm/output_tokens": output_tokens,
            "llm/total_tokens": input_tokens + output_tokens,
            "llm/latency_sec": latency_sec,
            "llm/cost_usd": cost_usd,
            "llm/success": int(success),
            # Running totals
            "totals/llm_calls": _run_totals["total_llm_calls"],
            "totals/input_tokens": _run_totals["total_input_tokens"],
            "totals/output_tokens": _run_totals["total_output_tokens"],
            "totals/total_tokens": _run_totals["total_tokens"],
            "totals/cost_usd": _run_totals["total_cost_usd"],
            "totals/llm_errors": _run_totals["llm_errors"],
        }, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_llm_call failed: {e}")


def log_tool_call(
    agent_name: str,
    tool_name: str,
    success: bool,
    error_msg: str = "",
    duration_sec: float = 0.0,
):
    """Log a single tool call."""
    global _run_totals
    if not _enabled:
        return

    _run_totals["total_tool_calls"] += 1
    if not success:
        _run_totals["tool_errors"] += 1

    try:
        import wandb
        log_data = {
            "tool/agent": agent_name,
            "tool/name": tool_name,
            "tool/success": int(success),
            "tool/duration_sec": duration_sec,
            "totals/tool_calls": _run_totals["total_tool_calls"],
            "totals/tool_errors": _run_totals["tool_errors"],
        }
        if not success and error_msg:
            log_data["tool/error"] = error_msg[:500]
        wandb.log(log_data, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_tool_call failed: {e}")


def log_error(source: str, error_type: str, message: str):
    """Log any pipeline error."""
    if not _enabled:
        return
    try:
        import wandb
        wandb.log({
            "error/source": source,
            "error/type": error_type,
            "error/message": message[:1000],
        }, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_error failed: {e}")


def log_retry(agent_name: str, attempt: int, reason: str):
    """Log a retry event."""
    global _run_totals
    if not _enabled:
        return
    _run_totals["retries"] += 1
    try:
        import wandb
        wandb.log({
            "retry/agent": agent_name,
            "retry/attempt": attempt,
            "retry/reason": reason[:300],
            "totals/retries": _run_totals["retries"],
        }, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_retry failed: {e}")


def log_context_truncation(agent_name: str, original_tokens: int, truncated_tokens: int):
    """Log when message was truncated to fit context window."""
    global _run_totals
    if not _enabled:
        return
    _run_totals["context_truncations"] += 1
    try:
        import wandb
        wandb.log({
            "truncation/agent": agent_name,
            "truncation/original_tokens": original_tokens,
            "truncation/truncated_tokens": truncated_tokens,
            "totals/context_truncations": _run_totals["context_truncations"],
        }, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_context_truncation failed: {e}")


def log_agent_transition(from_agent: str, to_agent: str):
    """Log when pipeline switches from one agent to another."""
    if not _enabled:
        return
    try:
        import wandb
        wandb.log({
            "agent/transition_from": from_agent,
            "agent/transition_to": to_agent,
        }, step=_next_step())
    except Exception as e:
        print(f"[WandB] log_agent_transition failed: {e}")


def log_pipeline_summary(extra: dict = None):
    """Call at end of pipeline to log final summary."""
    if not _enabled:
        return
    try:
        import wandb
        summary = {**_run_totals, **(extra or {})}
        for k, v in summary.items():
            wandb.run.summary[k] = v
        print(f"[WandB] Pipeline summary logged → cost=${_run_totals['total_cost_usd']:.4f}, "
              f"tokens={_run_totals['total_tokens']:,}, calls={_run_totals['total_llm_calls']}")
    except Exception as e:
        print(f"[WandB] log_pipeline_summary failed: {e}")


def finish():
    """Call at pipeline end."""
    if not _enabled:
        return
    try:
        import wandb
        log_pipeline_summary()
        wandb.finish()
        print("[WandB] Run finished.")
    except Exception as e:
        print(f"[WandB] finish failed: {e}")
