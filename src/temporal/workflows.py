from datetime import timedelta
from temporalio import workflow
from temporalio.common import RetryPolicy

# Import activities safely using import passthrough for deterministic workflow execution
with workflow.unsafe.imports_passed_through():
    from src.temporal.activities import (
        run_supervisor_activity,
        run_tool_caller_activity,
        run_critic_activity,
        run_final_answer_activity,
        run_explanation_activity,
        update_db_activity
    )
    from src.visualization.mermaid_builder import MermaidFlowchart

@workflow.defn(name="ResearchAgentWorkflow")
class ResearchAgentWorkflow:
    @workflow.run
    async def run(self, query: str, run_id: str, settings: dict) -> dict:
        # 1. Initialize State
        state = {
            "messages": [{"role": "user", "content": query}],
            "query": query,
            "reasoning_steps": [],
            "current_step": "init",
            "iteration": 0,
            "max_iterations": settings.get("max_iterations", 5),
            "final_answer": {},
            "critique": "",
            "tools_used": []
        }
        
        # Define retry policy for LLM calls (robust to transient API failures)
        llm_retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=2),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(seconds=30),
            maximum_attempts=3
        )
        
        # Update DB to 'running'
        await workflow.execute_activity(
            update_db_activity,
            args=[run_id, "running", state],
            start_to_close_timeout=timedelta(seconds=10)
        )
        
        while state["iteration"] < state["max_iterations"]:
            # --- 2. Supervisor Node ---
            supervisor_delta = await workflow.execute_activity(
                run_supervisor_activity,
                args=[state, settings],
                start_to_close_timeout=timedelta(seconds=120),
                retry_policy=llm_retry_policy
            )
            state = {**state, **supervisor_delta}
            
            # Update DB with reasoning step
            await workflow.execute_activity(
                update_db_activity,
                args=[run_id, "running", state],
                start_to_close_timeout=timedelta(seconds=10)
            )
            
            # Check route from supervisor
            last_msg = state["messages"][-1]
            if last_msg.get("tool_calls"):
                # --- 3. Tool Caller Node ---
                tool_delta = await workflow.execute_activity(
                    run_tool_caller_activity,
                    args=[state, settings],
                    start_to_close_timeout=timedelta(seconds=60),
                    retry_policy=RetryPolicy(maximum_attempts=5)
                )
                state = {**state, **tool_delta}
                
                # Update DB after tool executions
                await workflow.execute_activity(
                    update_db_activity,
                    args=[run_id, "running", state],
                    start_to_close_timeout=timedelta(seconds=10)
                )
                
                # Loop back to supervisor
                continue
                
            # --- 4. Critic Node ---
            critic_delta = await workflow.execute_activity(
                run_critic_activity,
                args=[state, settings],
                start_to_close_timeout=timedelta(seconds=120),
                retry_policy=llm_retry_policy
            )
            state = {**state, **critic_delta}
            
            # Update DB after critique
            await workflow.execute_activity(
                update_db_activity,
                args=[run_id, "running", state],
                start_to_close_timeout=timedelta(seconds=10)
            )
            
            # Check route from critic
            if "SATISFACTORY" in state.get("critique", ""):
                break
                
        # --- 5. Final Answer Synthesis ---
        final_delta = await workflow.execute_activity(
            run_final_answer_activity,
            args=[state, settings],
            start_to_close_timeout=timedelta(seconds=120),
            retry_policy=llm_retry_policy
        )
        state = {**state, **final_delta}
        
        # --- 6. Generate AI Explanation ---
        explanation = await workflow.execute_activity(
            run_explanation_activity,
            args=[state, settings],
            start_to_close_timeout=timedelta(seconds=90),
            retry_policy=llm_retry_policy
        )
        
        # --- 7. Generate Mermaid Flowchart ---
        # Generate the diagram locally (since it is deterministic, we can do it inside the workflow
        # or we can do it in an activity. Let's build it here or pass the state. Building here is clean)
        chart = MermaidFlowchart()
        mermaid_code = chart.build_from_state(state)
        
        # Update DB to 'completed' with final answer, explanation, and diagram
        await workflow.execute_activity(
            update_db_activity,
            args=[run_id, "completed", state, explanation, mermaid_code],
            start_to_close_timeout=timedelta(seconds=10)
        )
        
        return {**state, "explanation": explanation, "mermaid_diagram": mermaid_code}
