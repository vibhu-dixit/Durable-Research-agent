# Durable Research Agent 🔬

A production-grade, fault-tolerant research agent built with **LangGraph** (agentic state graph), **Temporal** (durable orchestration & retries), and **NVIDIA NIM** (API LLM backend), styled beautifully in a glassmorphism **Streamlit** dashboard.

## 🚀 Key Features
- **Fault-Tolerant ReAct Loop**: The agent's reasoning loop (Think → Act → Observe → Critique → Final Answer) runs inside a Temporal Workflow. If the network drops or a crash occurs, Temporal resumes execution exactly where it left off.
- **Self-Critique Layer**: Ensures research completeness, accuracy, and logic.
- **Dynamic Mermaid Flowcharts**: Renders real-time, color-coded flowcharts of the execution steps.
- **AI-Generated Explanations**: Explains *why* the agent chose specific tools, search terms, or paths.
- **Temporal Audit Log**: Provides full visibility into execution histories (scheduled events, attempts, failures, retries).
- **SQLite Run Persistence**: Keeps a local history of past queries and research reports.

---

## 🛠️ Tech Stack
- **Agent Logic**: LangGraph, LangChain
- **Orchestration**: Temporal Python SDK
- **LLM Backend**: NVIDIA NIM (`google/gemma-4-31b-it` or `google/gemma-2-9b-it`)
- **Web UI**: Streamlit
- **Visualization**: Mermaid.js
- **Metadata Storage**: SQLite

---

## ⚙️ Quick Start Guide

### 1. Prerequisites
- **Python 3.11+**
- **Docker Desktop** (for running the Temporal Server)
- **NVIDIA NIM API Key** (from [build.nvidia.com](https://build.nvidia.com))
- **Tavily API Key** (from [tavily.com](https://tavily.com))

### 2. Project Setup
Clone or place the project files in your workspace, and install the dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the `.env.example` template to `.env` and fill in your API keys:
```bash
cp .env.example .env
```
*(Alternatively, you can input your keys directly in the Streamlit Sidebar during execution).*

### 4. Start Temporal Server (Docker)
Ensure Docker Desktop is running, then start the Temporal Server and Web UI:
```bash
docker compose up -d
```
- **Temporal Web UI** is available at: [http://localhost:8080](http://localhost:8080)
- **Temporal gRPC Server** runs on: `localhost:7233`

### 5. Launch the Temporal Worker
In a new terminal window, start the Temporal worker:
```bash
python scripts/start_worker.py
```
This worker polls the task queue and executes the agent nodes and tools as Temporal Activities.

### 6. Run the Streamlit Dashboard
Start the web dashboard to submit research queries:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser!

---

## 🔬 CLI Testing (No Temporal Required)
You can test the agent's reasoning loop directly via the CLI without running Docker or Temporal:
```bash
python scripts/run_query.py "Explain quantum entanglement and calculate 2 ^ 10."
```

---

## 📂 Project Structure
- `app.py`: Streamlit frontend application.
- `docker-compose.yml`: Local Temporal server stack.
- `src/`:
  - `agent/`: LangGraph agent definition, state, tools, and prompts.
  - `temporal/`: Temporal workflows, activities, and worker.
  - `visualization/`: Mermaid builder, history parser, and AI explainer.
  - `storage/`: SQLite database setup and helper CRUD functions.
  - `config.py`: Settings parser.
- `scripts/`: CLI runner and worker start scripts.
