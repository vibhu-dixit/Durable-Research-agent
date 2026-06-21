import json
from src.agent.state import AgentState
from src.agent.nodes import get_llm

EXPLANATION_SYSTEM_PROMPT = """You are a Research Analyst specializing in explaining agentic workflows. 
Your goal is to explain a research agent's execution trace in clear, readable, natural language.

You will be given the original query, the tools used, the final result, and the step-by-step reasoning steps the agent took.
Explain:
1. What was the agent's initial plan and how did it think about the query?
2. What tools did it call, what queries did it search, and why?
3. What did the Critic evaluate or request to modify?
4. How did the agent synthesize the final response, and what is your overall assessment of the execution path?

Present your explanation as a structured markdown report. Use a friendly, professional tone. Avoid agent jargon where possible; explain it in terms of human analytical steps."""

async def generate_execution_explanation_logic(state: AgentState, api_key: str = "") -> str:
    """Generates an LLM-powered natural language explanation of the agent's reasoning trace."""
    try:
        llm = get_llm(api_key=api_key)
        
        # Prepare context data
        context = {
            "query": state["query"],
            "tools_used": list(state.get("tools_used", [])),
            "reasoning_steps": [
                {
                    "step": step["step"],
                    "iteration": step.get("iteration", 0),
                    "content": step["content"][:800] + ("..." if len(step["content"]) > 800 else "")
                }
                for step in state.get("reasoning_steps", [])
            ],
            "final_answer": state.get("final_answer", {}).get("report", "")[:1000]
        }
        
        # Invoke LLM
        from langchain_core.messages import SystemMessage, HumanMessage
        messages = [
            SystemMessage(content=EXPLANATION_SYSTEM_PROMPT),
            HumanMessage(content=f"Here is the execution trace context:\n{json.dumps(context, indent=2)}\n\nGenerate the markdown explanation report now.")
        ]
        
        response = llm.invoke(messages)
        return response.content or "No explanation generated."
    except Exception as e:
        return f"Failed to generate explanation. Error details: {str(e)}"
