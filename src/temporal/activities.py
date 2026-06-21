from temporalio import activity
from src.agent.state import AgentState
from src.agent.nodes import (
    supervisor_logic,
    tool_caller_logic,
    critic_logic,
    final_answer_logic
)
from src.visualization.explanation import generate_execution_explanation_logic

@activity.defn(name="run_supervisor_activity")
async def run_supervisor_activity(state: AgentState, settings: dict) -> dict:
    """Temporal activity wrapper for the supervisor node."""
    activity.heartbeat("Supervisor starting reasoning...")
    api_key = settings.get("nvidia_api_key", "")
    return await supervisor_logic(state, api_key=api_key)

@activity.defn(name="run_tool_caller_activity")
async def run_tool_caller_activity(state: AgentState, settings: dict) -> dict:
    """Temporal activity wrapper for the tool caller node."""
    activity.heartbeat("Tool caller executing tools...")
    tavily_key = settings.get("tavily_api_key", "")
    return await tool_caller_logic(state, tavily_api_key=tavily_key)

@activity.defn(name="run_critic_activity")
async def run_critic_activity(state: AgentState, settings: dict) -> dict:
    """Temporal activity wrapper for the critic node."""
    activity.heartbeat("Critic starting self-critique...")
    api_key = settings.get("nvidia_api_key", "")
    return await critic_logic(state, api_key=api_key)

@activity.defn(name="run_final_answer_activity")
async def run_final_answer_activity(state: AgentState, settings: dict) -> dict:
    """Temporal activity wrapper for the final answer synthesis node."""
    activity.heartbeat("Final answer synthesizing...")
    api_key = settings.get("nvidia_api_key", "")
    return await final_answer_logic(state, api_key=api_key)

@activity.defn(name="run_explanation_activity")
async def run_explanation_activity(state: AgentState, settings: dict) -> str:
    """Temporal activity wrapper for generating execution explanation."""
    activity.heartbeat("Generating reasoning explanation...")
    api_key = settings.get("nvidia_api_key", "")
    return await generate_execution_explanation_logic(state, api_key=api_key)

@activity.defn(name="update_db_activity")
async def update_db_activity(run_id: str, status: str, state: dict, explanation: str = "", mermaid_diagram: str = "") -> None:
    """Updates the SQLite database with the current state of the run."""
    from src.storage.database import RunDatabase
    db = RunDatabase()
    db.update_run_status(
        run_id,
        status=status,
        reasoning_steps=state.get("reasoning_steps", []),
        tools_used=state.get("tools_used", []),
        result=state.get("final_answer"),
        iteration_count=state.get("iteration", 0),
        explanation=explanation,
        mermaid_diagram=mermaid_diagram
    )

