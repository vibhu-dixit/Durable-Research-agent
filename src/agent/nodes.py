import time
from typing import Dict, Any, List
from datetime import timedelta
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from src.config import Config
from src.agent.state import AgentState
from src.agent.prompts import SUPERVISOR_PROMPT, CRITIC_PROMPT, FINAL_ANSWER_PROMPT
from src.agent.tools import web_search, calculator

# Import Temporal SDK elements safely (they might not be running in workflow context)
try:
    from temporalio import workflow
    import temporal_placeholder # to avoid import issues
except ImportError:
    workflow = None

# --- Helper to create LLM instance ---
def get_llm(api_key: str = "", model_name: str = ""):
    from langchain_openai import ChatOpenAI
    key = api_key or Config.NVIDIA_API_KEY
    model = model_name or Config.MODEL_NAME
    
    return ChatOpenAI(
        model=model,
        base_url=Config.NVIDIA_BASE_URL,
        api_key=key,
        temperature=0.1,
        max_tokens=4096,
    )

# --- Direct/Underlying Node Logic ---
# These are the actual implementations, which can be run either as Temporal Activities or directly.

async def supervisor_logic(state: AgentState, api_key: str = "") -> dict:
    """Executes the supervisor reasoning node."""
    llm = get_llm(api_key=api_key)
    
    # Format the system prompt with the query
    sys_prompt = SUPERVISOR_PROMPT.format(query=state["query"])
    
    # We bind tools to the LLM
    from langchain_core.tools import tool
    
    @tool
    def run_web_search(query: str) -> str:
        """Searches the web for information."""
        return "Search executed" # Placeholder for schema binding
        
    @tool
    def run_calculator(expression: str) -> str:
        """Evaluates a mathematical expression."""
        return "Calculation executed" # Placeholder for schema binding
        
    tools = [run_web_search, run_calculator]
    llm_with_tools = llm.bind_tools(tools)
    
    # Prepare messages: inject system prompt at the beginning
    messages = [SystemMessage(content=sys_prompt)]
    for msg in state["messages"]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            # Recreate tool calls if any
            tool_calls = []
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tool_calls.append({
                        "name": tc["name"],
                        "args": tc["args"],
                        "id": tc["id"],
                        "type": "tool_call"
                    })
            messages.append(AIMessage(content=msg["content"], tool_calls=tool_calls))
        elif msg["role"] == "tool":
            from langchain_core.messages import ToolMessage
            messages.append(ToolMessage(content=msg["content"], tool_call_id=msg["tool_call_id"]))
            
    # Invoke model
    response = llm_with_tools.invoke(messages)
    
    # Construct assistant message dict
    assistant_msg = {
        "role": "assistant",
        "content": response.content or "",
        "tool_calls": []
    }
    
    if response.tool_calls:
        for tc in response.tool_calls:
            assistant_msg["tool_calls"].append({
                "name": tc["name"],
                "args": tc["args"],
                "id": tc["id"]
            })
            
    # Record reasoning step
    reasoning = {
        "step": "think",
        "iteration": state["iteration"],
        "content": response.content or "(Invoking tools...)",
        "has_tool_calls": bool(response.tool_calls),
        "time": time.strftime("%H:%M:%S")
    }
    
    new_messages = state["messages"] + [assistant_msg]
    
    return {
        "messages": new_messages,
        "iteration": state["iteration"] + 1,
        "current_step": "supervisor",
        "reasoning_steps": state["reasoning_steps"] + [reasoning]
    }


async def tool_caller_logic(state: AgentState, tavily_api_key: str = "") -> dict:
    """Executes the tool caller node."""
    last_msg = state["messages"][-1]
    if last_msg["role"] != "assistant" or not last_msg.get("tool_calls"):
        return state # Nothing to do
        
    new_messages = list(state["messages"])
    tools_used = list(state["tools_used"])
    
    for tool_call in last_msg["tool_calls"]:
        name = tool_call["name"]
        args = tool_call["args"]
        call_id = tool_call["id"]
        
        result_content = ""
        if name in ("run_web_search", "web_search"):
            query = args.get("query", "")
            result_content = web_search(query, api_key=tavily_api_key)
            tools_used.append(f"web_search: {query}")
        elif name in ("run_calculator", "calculator"):
            expr = args.get("expression", "")
            result_content = calculator(expr)
            tools_used.append(f"calculator: {expr}")
        else:
            result_content = f"Error: Tool '{name}' not found."
            
        tool_msg = {
            "role": "tool",
            "content": result_content,
            "tool_call_id": call_id,
            "name": name
        }
        new_messages.append(tool_msg)
        
        # Record reasoning step for tool observation
        reasoning = {
            "step": "observe",
            "iteration": state["iteration"] - 1,
            "content": f"Tool '{name}' Output:\n{result_content[:300]}...",
            "has_tool_calls": False,
            "time": time.strftime("%H:%M:%S")
        }
        state["reasoning_steps"].append(reasoning)
        
    return {
        "messages": new_messages,
        "tools_used": list(set(tools_used)),
        "current_step": "tool_caller",
        "reasoning_steps": state["reasoning_steps"]
    }


async def critic_logic(state: AgentState, api_key: str = "") -> dict:
    """Executes the critic self-critique node."""
    llm = get_llm(api_key=api_key)
    
    # Format critique prompt
    sys_prompt = CRITIC_PROMPT.format(query=state["query"])
    
    # Prepare messages history
    messages = [SystemMessage(content=sys_prompt)]
    for msg in state["messages"]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
            
    response = llm.invoke(messages)
    
    critique_content = response.content or ""
    
    # Record reasoning step
    reasoning = {
        "step": "critique",
        "iteration": state["iteration"],
        "content": critique_content,
        "has_tool_calls": False,
        "time": time.strftime("%H:%M:%S")
    }
    
    return {
        "critique": critique_content,
        "current_step": "critic",
        "reasoning_steps": state["reasoning_steps"] + [reasoning]
    }


async def final_answer_logic(state: AgentState, api_key: str = "") -> dict:
    """Executes the final answer synthesis node."""
    llm = get_llm(api_key=api_key)
    
    sys_prompt = FINAL_ANSWER_PROMPT.format(query=state["query"])
    
    # Reconstruct whole history
    messages = [SystemMessage(content=sys_prompt)]
    for msg in state["messages"]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
        elif msg["role"] == "tool":
            from langchain_core.messages import ToolMessage
            messages.append(ToolMessage(content=msg["content"], tool_call_id=msg["tool_call_id"]))
            
    # Add final critique feedback if available
    if state.get("critique"):
        messages.append(HumanMessage(content=f"Here is the critic's review:\n{state['critique']}\nSynthesize the final report now."))
        
    response = llm.invoke(messages)
    
    # Record reasoning step
    reasoning = {
        "step": "final_answer",
        "iteration": state["iteration"],
        "content": response.content or "",
        "has_tool_calls": False,
        "time": time.strftime("%H:%M:%S")
    }
    
    # Formulate structured response dict
    final_answer = {
        "report": response.content or "",
        "confidence": 0.9 if "SATISFACTORY" in state.get("critique", "") else 0.7,
        "sources": list(state["tools_used"]),
        "key_findings": [line for line in (response.content or "").split("\n") if line.strip().startswith("-") or line.strip().startswith("•")][:5]
    }
    
    return {
        "final_answer": final_answer,
        "current_step": "final_answer",
        "reasoning_steps": state["reasoning_steps"] + [reasoning]
    }


# --- Temporal-Aware Wrapper Nodes for LangGraph ---

async def supervisor_node(state: AgentState) -> dict:
    """Temporal-aware wrapper for supervisor node."""
    # Check if running in a Temporal Workflow context
    if workflow and workflow.in_workflow():
        return await workflow.execute_activity(
            "run_supervisor_activity",
            state,
            start_to_close_timeout=timedelta(seconds=120)
        )
    return await supervisor_logic(state)


async def tool_caller_node(state: AgentState) -> dict:
    """Temporal-aware wrapper for tool caller node."""
    if workflow and workflow.in_workflow():
        return await workflow.execute_activity(
            "run_tool_caller_activity",
            state,
            start_to_close_timeout=timedelta(seconds=60)
        )
    return await tool_caller_logic(state)


async def critic_node(state: AgentState) -> dict:
    """Temporal-aware wrapper for critic node."""
    if workflow and workflow.in_workflow():
        return await workflow.execute_activity(
            "run_critic_activity",
            state,
            start_to_close_timeout=timedelta(seconds=120)
        )
    return await critic_logic(state)


async def final_answer_node(state: AgentState) -> dict:
    """Temporal-aware wrapper for final answer node."""
    if workflow and workflow.in_workflow():
        return await workflow.execute_activity(
            "run_final_answer_activity",
            state,
            start_to_close_timeout=timedelta(seconds=120)
        )
    return await final_answer_logic(state)
