import asyncio
from temporalio.client import Client
from temporalio.worker import Worker, UnsandboxedWorkflowRunner
from src.config import Config
from src.temporal.workflows import ResearchAgentWorkflow
from src.temporal.activities import (
    run_supervisor_activity,
    run_tool_caller_activity,
    run_critic_activity,
    run_final_answer_activity,
    run_explanation_activity,
    update_db_activity
)

async def run_worker():
    print(f"Connecting to Temporal server at {Config.TEMPORAL_HOST}...")
    client = await Client.connect(Config.TEMPORAL_HOST, namespace=Config.TEMPORAL_NAMESPACE)
    
    # We must use UnsandboxedWorkflowRunner because LangGraph imports libraries
    # (like pydantic/openai/etc.) that are not deterministic or conflict with the Temporal sandbox.
    worker = Worker(
        client,
        task_queue="research-agent-queue",
        workflows=[ResearchAgentWorkflow],
        activities=[
            run_supervisor_activity,
            run_tool_caller_activity,
            run_critic_activity,
            run_final_answer_activity,
            run_explanation_activity,
            update_db_activity
        ],
        workflow_runner=UnsandboxedWorkflowRunner()
    )
    
    print("Worker started! Listening on task queue 'research-agent-queue'...")
    await worker.run()

if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        print("\nWorker stopped by user.")
