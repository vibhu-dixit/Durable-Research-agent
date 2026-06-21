from langgraph.graph import StateGraph, START, END
from src.agent.state import AgentState
from src.agent.nodes import (
    supervisor_node,
    tool_caller_node,
    critic_node,
    final_answer_node
)

# --- Conditional Routers ---

def route_supervisor(state: AgentState) -> str:
    """Route from supervisor to tool_caller or critic."""
    last_msg = state["messages"][-1]
    if last_msg.get("tool_calls"):
        return "tool_caller"
    return "critic"

def route_critic(state: AgentState) -> str:
    """Route from critic to supervisor (loop) or final_answer."""
    critique = state.get("critique", "")
    
    # If critique approves, go to final answer
    if "SATISFACTORY" in critique:
        return "final_answer"
        
    # If we reached maximum iterations, force final answer
    if state["iteration"] >= state["max_iterations"]:
        return "final_answer"
        
    # Otherwise, loop back to supervisor to address feedback
    return "supervisor"

# --- Graph Assembly ---

def build_agent_graph() -> StateGraph:
    """Constructs and compiles the StateGraph for the research agent."""
    workflow_graph = StateGraph(AgentState)
    
    # Add Nodes
    workflow_graph.add_node("supervisor", supervisor_node)
    workflow_graph.add_node("tool_caller", tool_caller_node)
    workflow_graph.add_node("critic", critic_node)
    workflow_graph.add_node("final_answer", final_answer_node)
    
    # Add Edges
    workflow_graph.add_edge(START, "supervisor")
    
    # Conditional Edges
    workflow_graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "tool_caller": "tool_caller",
            "critic": "critic"
        }
    )
    
    workflow_graph.add_edge("tool_caller", "supervisor")
    
    workflow_graph.add_conditional_edges(
        "critic",
        route_critic,
        {
            "supervisor": "supervisor",
            "final_answer": "final_answer"
        }
    )
    
    workflow_graph.add_edge("final_answer", END)
    
    # Compile
    return workflow_graph.compile()

# Global graph instance
agent_graph = build_agent_graph()
