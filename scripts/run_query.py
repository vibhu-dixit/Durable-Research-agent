import os
import sys
import asyncio
import time

# Ensure project root is in system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.agent.graph import agent_graph

async def main():
    if len(sys.argv) < 2:
        print("Usage: python run_query.py \"your research query\"")
        sys.exit(1)
        
    query = sys.argv[1]
    print(f"🔬 Starting research on: '{query}'")
    print(f"🤖 Model: {Config.MODEL_NAME}")
    print("-" * 50)
    
    # Initialize state
    state = {
        "messages": [{"role": "user", "content": query}],
        "query": query,
        "reasoning_steps": [],
        "current_step": "init",
        "iteration": 0,
        "max_iterations": Config.MAX_ITERATIONS,
        "final_answer": {},
        "critique": "",
        "tools_used": []
    }
    
    # Run the graph directly
    try:
        result = await agent_graph.ainvoke(state)
        
        print("\n" + "=" * 20 + " Reasoning Trace " + "=" * 20)
        for idx, step in enumerate(result["reasoning_steps"], 1):
            print(f"\n[{step['time']}] Step {idx} - Type: {step['step'].upper()} (Iter {step['iteration']})")
            print(step["content"])
            
        print("\n" + "=" * 20 + " Final Synthesis Report " + "=" * 20)
        report = result.get("final_answer", {}).get("report", "No report generated.")
        print(report)
        
        print("\n" + "=" * 20 + " Meta Information " + "=" * 20)
        print(f"Confidence Score: {result.get('final_answer', {}).get('confidence', 0.0)}")
        print(f"Tools Used: {result.get('tools_used', [])}")
        
    except Exception as e:
        print(f"\n❌ Research failed: {str(e)}")
        print("\nPlease check that your NVIDIA_API_KEY and TAVILY_API_KEY are correctly set in the .env file.")

if __name__ == "__main__":
    asyncio.run(main())
