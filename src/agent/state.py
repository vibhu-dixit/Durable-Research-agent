from typing import TypedDict

class AgentState(TypedDict):
    messages: list[dict]             # List of message dicts: {"role": "user"|"assistant"|"tool"|"system", "content": str, "tool_calls": list, "id": str, "name": str}
    query: str                       # Original research query
    reasoning_steps: list[dict]      # Trace of reasoning: [{"step": str, "iteration": int, "content": str, "has_tool_calls": bool, "time": str}]
    current_step: str                # Current node: "supervisor" | "tool_caller" | "critic" | "final_answer"
    iteration: int                   # Current iteration count
    max_iterations: int              # Limit on loops
    final_answer: dict               # Parsed final structured answer
    critique: str                    # Feedback from critic node
    tools_used: list[str]            # Set of tools used
