import os
import sys
import time
import uuid
import json
import asyncio
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from datetime import datetime

# Ensure project root is in system path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.storage.database import RunDatabase
from src.visualization.mermaid_builder import MermaidFlowchart
from src.visualization.history_parser import TemporalHistoryParser

# Try importing Temporal client
try:
    from temporalio.client import Client as TemporalClient
    TEMPORAL_SDK_AVAILABLE = True
except ImportError:
    TEMPORAL_SDK_AVAILABLE = False

# Initialize DB
db = RunDatabase()

# Set page config
st.set_page_config(
    page_title="Durable Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark glassmorphism and modern theme
st.markdown("""
<style>
    /* Premium dark style */
    .stApp {
        background: linear-gradient(135deg, #0e0e1e 0%, #15152a 50%, #0d1b2a 100%);
        color: #e2e8f0;
    }
    
    /* Header styling */
    .glow-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0px 0px 20px rgba(96, 165, 250, 0.2);
        margin-bottom: 0.5rem;
    }
    
    /* Glassmorphism card container */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Custom buttons */
    .stButton > button {
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 28px;
        font-weight: 700;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.4);
        border: none;
        color: white;
    }
    
    /* Status indicators */
    .badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    
    .badge-running { background: rgba(59, 130, 246, 0.2); border: 1px solid #3b82f6; color: #60a5fa; }
    .badge-completed { background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; color: #34d399; }
    .badge-failed { background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; color: #f87171; }
    .badge-pending { background: rgba(107, 114, 128, 0.2); border: 1px solid #6b7280; color: #9ca3af; }
    
    /* Custom sidebar style */
    [data-testid="stSidebar"] {
        background: rgba(10, 10, 20, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Custom tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.05);
        background: rgba(255, 255, 255, 0.02);
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(255, 255, 255, 0.05);
    }
    
    /* Streamlit Metric Custom styling */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check Temporal status
async def get_temporal_status() -> bool:
    if not TEMPORAL_SDK_AVAILABLE:
        return False
    try:
        # Quick check for local Temporal server frontend
        await TemporalClient.connect(Config.TEMPORAL_HOST)
        return True
    except Exception:
        return False

# Initialize Session State
if "nvidia_key" not in st.session_state:
    st.session_state.nvidia_key = Config.NVIDIA_API_KEY
if "tavily_key" not in st.session_state:
    st.session_state.tavily_key = Config.TAVILY_API_KEY
if "current_run_id" not in st.session_state:
    st.session_state.current_run_id = None
if "run_status" not in st.session_state:
    st.session_state.run_status = "idle"

# Async runner wrapper to start workflow
async def start_research_workflow(query: str, run_id: str, settings: dict):
    try:
        client = await TemporalClient.connect(Config.TEMPORAL_HOST)
        # Start the workflow asynchronously
        handle = await client.start_workflow(
            "ResearchAgentWorkflow",
            args=[query, run_id, settings],
            id=f"research-workflow-{run_id}",
            task_queue="research-agent-queue"
        )
        return handle.id, handle.first_execution_run_id
    except Exception as e:
        raise e

# --- UI Layout ---

# Page Header
st.markdown("<h1 class='glow-header'>🔬 Durable Research Agent</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size:1.15rem; color:#94a3b8;'>Durable ReAct Agent Orchestration with LangGraph & Temporal</p>", unsafe_allow_html=True)
st.write("---")

# Sidebar
with st.sidebar:
    st.image("https://raw.githubusercontent.com/temporalio/brand/master/logo/temporal-logo.png", width=150)
    st.markdown("### ⚙️ System Status")
    
    # Check Temporal Server Status
    is_temporal_online = asyncio.run(get_temporal_status())
    if is_temporal_online:
        st.markdown('<span class="badge badge-completed">● Temporal Server: ONLINE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-failed">● Temporal Server: OFFLINE</span>', unsafe_allow_html=True)
        st.warning("Temporal Server is not running. Please start the docker-compose setup to enable durable execution.")
        
    st.write("")
    st.markdown("### 🔑 API Authentication")
    st.session_state.nvidia_key = st.text_input("NVIDIA API Key", value=st.session_state.nvidia_key, type="password", help="Free from build.nvidia.com")
    st.session_state.tavily_key = st.text_input("Tavily API Key", value=st.session_state.tavily_key, type="password", help="Free from tavily.com")
    
    st.write("")
    st.markdown("### 🧠 Configuration")
    model_name = st.selectbox("LLM Model Name", ["google/gemma-4-31b-it", "google/gemma-2-9b-it"], index=0)
    max_iter = st.slider("Max Iterations (Safety Limit)", min_value=3, max_value=10, value=Config.MAX_ITERATIONS)
    
    st.write("")
    st.markdown("### 📊 Database Statistics")
    all_runs = db.get_runs()
    total_runs = len(all_runs)
    completed_runs = len([r for r in all_runs if r["status"] == "completed"])
    failed_runs = len([r for r in all_runs if r["status"] == "failed"])
    
    col_stat1, col_stat2 = st.columns(2)
    col_stat1.metric("Total Runs", total_runs)
    col_stat2.metric("Success Rate", f"{(completed_runs/total_runs*100):.0f}%" if total_runs else "N/A")
    
    # Database Actions
    if st.button("🧹 Clear DB History", use_container_width=True):
        db.clear_database()
        st.success("Database cleared!")
        time.sleep(1)
        st.rerun()

# Mermaid Renderer Helper using components.html and CDN
def render_mermaid(mermaid_code: str, height: int = 500):
    html_content = f"""
    <div class="mermaid" style="display: flex; justify-content: center; background: transparent;">
    {mermaid_code}
    </div>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    <script>
        mermaid.initialize({{ 
            startOnLoad: true, 
            theme: 'dark',
            flowchart: {{ useMaxWidth: true, htmlLabels: true, curve: 'basis' }}
        }});
    </script>
    """
    components.html(html_content, height=height, scrolling=True)

# Tabs definitions
tab_research, tab_viz, tab_history = st.tabs(["🔬 Interactive Research", "📊 Observability Layer", "📜 Run History"])

# -----------------
# TAB 1: RESEARCH
# -----------------
with tab_research:
    col_left, col_right = st.columns([3, 1])
    
    with col_left:
        st.markdown("### ⚡ Submit a Research Request")
        query_input = st.text_area("What would you like me to research?", height=80, placeholder="Explain the concept of quantum key distribution and compute the value of 1.45 ^ 6...")
        
        # Verify inputs and run button
        api_ok = st.session_state.nvidia_key and st.session_state.nvidia_key != "YOUR_NVIDIA_API_KEY_HERE"
        run_disabled = not is_temporal_online or not api_ok
        
        if not api_ok:
            st.info("⚠️ Please enter a valid NVIDIA API Key in the sidebar to begin research.")
            
        if st.button("🚀 Execute Durable Research", disabled=run_disabled):
            # Create a new run record in SQLite
            new_run_id = str(uuid.uuid4())
            st.session_state.current_run_id = new_run_id
            st.session_state.run_status = "running"
            
            run_record = {
                "id": new_run_id,
                "query": query_input,
                "status": "pending",
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            db.save_run(run_record)
            
            # Start workflow via Temporal
            settings = {
                "nvidia_api_key": st.session_state.nvidia_key,
                "tavily_api_key": st.session_state.tavily_key,
                "model_name": model_name,
                "max_iterations": max_iter
            }
            
            try:
                wf_id, run_id = asyncio.run(start_research_workflow(query_input, new_run_id, settings))
                db.update_run_status(new_run_id, "running", workflow_id=wf_id, run_id=run_id)
                st.success("Temporal workflow successfully triggered!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                db.update_run_status(new_run_id, "failed")
                st.error(f"Failed to start workflow: {str(e)}")
                st.session_state.run_status = "idle"
                
    with col_right:
        st.markdown("### 📈 Live Stats")
        if st.session_state.current_run_id:
            current_run = db.get_run(st.session_state.current_run_id)
            if current_run:
                status_color_map = {
                    "running": "badge-running",
                    "completed": "badge-completed",
                    "failed": "badge-failed",
                    "pending": "badge-pending"
                }
                badge_class = status_color_map.get(current_run["status"], "badge-pending")
                st.markdown(f"**Status**: <span class='badge {badge_class}'>{current_run['status']}</span>", unsafe_allow_html=True)
                st.metric("Iterations", current_run.get("iteration_count", 0))
                st.metric("Tools Invoked", len(current_run.get("tools_used", [])))
            else:
                st.write("No active run.")
        else:
            st.write("No active run.")

    st.write("---")
    
    # Render reasoning trace dynamically while workflow is executing
    if st.session_state.current_run_id:
        st.markdown("### 🧠 Agent Execution Log")
        
        # We wrap the trace display in a Streamlit fragment to refresh every 2 seconds
        # keeping UI highly responsive without page-level flickering
        @st.fragment(run_every="2s")
        def render_live_trace(run_id: str):
            run_data = db.get_run(run_id)
            if not run_data:
                st.write("Initializing...")
                return
                
            # Render trace steps
            steps = run_data.get("reasoning_steps", [])
            if not steps:
                st.info("🔄 Temporal workflow started. Waiting for the agent supervisor to begin reasoning...")
            else:
                for idx, step in enumerate(steps, 1):
                    step_type = step["step"]
                    step_time = step.get("time", "")
                    
                    if step_type == "think":
                        emoji = "🧠"
                        title = f"Supervisor Node — Reasoning Step (Iter {step.get('iteration', 0)}) [{step_time}]"
                    elif step_type == "observe":
                        emoji = "🔧"
                        title = f"Tool Execution — Observation [{step_time}]"
                    elif step_type == "critique":
                        emoji = "🔍"
                        title = f"Critic Node — Quality Review [{step_time}]"
                    elif step_type == "final_answer":
                        emoji = "🏆"
                        title = f"Synthesis Node — Creating Final Report [{step_time}]"
                    else:
                        emoji = "⚙️"
                        title = f"Step {idx} [{step_time}]"
                        
                    with st.expander(f"{emoji} {title}", expanded=(idx == len(steps))):
                        st.markdown(step["content"])
                        
            # If the run has finished, stop polling
            if run_data["status"] in ("completed", "failed"):
                if run_data["status"] == "completed" and run_data.get("result"):
                    st.success("✅ Research task complete!")
                    st.markdown("### 🏆 Final Research Report")
                    st.markdown(f"<div class='glass-card'>{run_data['result']['report']}</div>", unsafe_allow_html=True)
                elif run_data["status"] == "failed":
                    st.error("❌ Workflow execution failed. Please check workers/docker logs.")
                st.session_state.run_status = "idle"
                # Stop rerun fragment
                st.write("---")
                
        render_live_trace(st.session_state.current_run_id)

# -----------------
# TAB 2: OBSERVABILITY
# -----------------
with tab_viz:
    st.markdown("### 📊 Observability & Temporal History")
    
    if st.session_state.current_run_id:
        active_run = db.get_run(st.session_state.current_run_id)
        if active_run:
            col_viz1, col_viz2 = st.columns([1, 1])
            
            with col_viz1:
                st.markdown("#### 🗺️ Agent Step-by-Step Flow")
                if active_run.get("mermaid_diagram"):
                    render_mermaid(active_run["mermaid_diagram"], height=550)
                else:
                    # Generate dynamic diagram for currently running workflow
                    builder = MermaidFlowchart()
                    temp_code = builder.build_from_state(active_run)
                    render_mermaid(temp_code, height=550)
                    
            with col_viz2:
                st.markdown("#### 📝 AI-Generated Explanation")
                if active_run.get("explanation"):
                    st.markdown(f"<div class='glass-card'>{active_run['explanation']}</div>", unsafe_allow_html=True)
                else:
                    st.info("🔄 The AI explanation is generated on workflow completion.")
                    
            st.write("---")
            st.markdown("#### ⏱️ Temporal System Audit Trail")
            
            if active_run.get("workflow_id"):
                parser = TemporalHistoryParser()
                # Run async history fetcher
                hist_events = asyncio.run(parser.get_workflow_history_events(
                    active_run["workflow_id"], 
                    run_id=active_run.get("run_id")
                ))
                
                # Render history in a table
                hist_df = pd.DataFrame(hist_events)
                if not hist_df.empty:
                    st.dataframe(
                        hist_df,
                        column_config={
                            "id": st.column_config.NumberColumn("Event ID", width="small"),
                            "type": st.column_config.TextColumn("Event Type"),
                            "time": st.column_config.TextColumn("Timestamp"),
                            "details": st.column_config.TextColumn("Payload Details", width="large")
                        },
                        use_container_width=True,
                        hide_index=True
                    )
            else:
                st.info("No Temporal workflow associated with this run record.")
        else:
            st.info("Please trigger a research run to view observability features.")
    else:
        st.info("Please trigger a research run to view observability features.")

# -----------------
# TAB 3: RUN HISTORY
# -----------------
with tab_history:
    st.markdown("### 📜 Past Research Runs")
    history_runs = db.get_runs()
    
    if not history_runs:
        st.info("No past runs found in database.")
    else:
        for run in history_runs:
            status_text = "✅ Completed" if run["status"] == "completed" else ("❌ Failed" if run["status"] == "failed" else "⏳ Running")
            
            with st.expander(f"🔍 Query: \"{run['query'][:60]}...\" — {status_text} (Created: {run['created_at']})"):
                col_h1, col_h2 = st.columns(2)
                
                with col_h1:
                    st.markdown("#### 🏆 Final Report Summary")
                    if run.get("result"):
                        st.markdown(run["result"]["report"][:1000] + ("..." if len(run["result"]["report"]) > 1000 else ""))
                    else:
                        st.write("No report output available.")
                        
                with col_h2:
                    st.markdown("#### 📊 Execution Flowchart")
                    if run.get("mermaid_diagram"):
                        render_mermaid(run["mermaid_diagram"], height=350)
                    else:
                        st.write("No flowchart available.")
                        
                st.write("---")
                col_hb1, col_hb2 = st.columns(2)
                with col_hb1:
                    if st.button("👀 Set as Active Run", key=f"active_{run['id']}"):
                        st.session_state.current_run_id = run["id"]
                        st.success("Set as active run! Visit Observability tab to review details.")
                        time.sleep(1)
                        st.rerun()
                with col_hb2:
                    if st.button("🗑️ Delete Record", key=f"delete_{run['id']}"):
                        db.delete_run(run["id"])
                        st.success("Record deleted!")
                        time.sleep(1)
                        st.rerun()
