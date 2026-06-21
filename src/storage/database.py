import os
import json
import sqlite3
from datetime import datetime
from contextlib import contextmanager
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "runs.db")

class RunDatabase:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def _init_db(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    workflow_id TEXT,
                    run_id TEXT,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL,           -- pending | running | completed | failed
                    result TEXT,                     -- JSON final answer
                    mermaid_diagram TEXT,            -- Generated Mermaid flowchart
                    explanation TEXT,                -- AI explanation
                    reasoning_steps TEXT,            -- JSON array of reasoning trace
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_seconds REAL,
                    iteration_count INTEGER DEFAULT 0,
                    tools_used TEXT                  -- JSON list of tools
                )
            """)

    def save_run(self, run_data: dict):
        """Insert or replace a complete run record."""
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO runs (
                    id, workflow_id, run_id, query, status, result, mermaid_diagram,
                    explanation, reasoning_steps, created_at, completed_at,
                    duration_seconds, iteration_count, tools_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_data["id"],
                run_data.get("workflow_id"),
                run_data.get("run_id"),
                run_data["query"],
                run_data["status"],
                json.dumps(run_data.get("result")) if run_data.get("result") else None,
                run_data.get("mermaid_diagram"),
                run_data.get("explanation"),
                json.dumps(run_data.get("reasoning_steps")) if run_data.get("reasoning_steps") else None,
                run_data["created_at"],
                run_data.get("completed_at"),
                run_data.get("duration_seconds"),
                run_data.get("iteration_count", 0),
                json.dumps(run_data.get("tools_used", []))
            ))

    def update_run_status(self, db_id: str, status: str, **kwargs):
        """Update specific columns of a run."""
        fields = ["status = ?"]
        values = [status]
        
        for k, v in kwargs.items():
            if k in ("result", "reasoning_steps", "tools_used"):
                fields.append(f"{k} = ?")
                values.append(json.dumps(v))
            elif k in ("mermaid_diagram", "explanation", "completed_at", "duration_seconds", "iteration_count", "run_id", "workflow_id"):
                fields.append(f"{k} = ?")
                values.append(v)
                
        values.append(db_id)
        query = f"UPDATE runs SET {', '.join(fields)} WHERE id = ?"
        
        with self._get_conn() as conn:
            conn.execute(query, tuple(values))

    def get_run(self, run_id: str) -> Optional[dict]:
        """Fetch a single run by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            
            data = dict(row)
            # Deserialize JSON fields
            if data.get("result"):
                data["result"] = json.loads(data["result"])
            if data.get("reasoning_steps"):
                data["reasoning_steps"] = json.loads(data["reasoning_steps"])
            if data.get("tools_used"):
                data["tools_used"] = json.loads(data["tools_used"])
            return data

    def get_runs(self, limit: int = 50) -> List[dict]:
        """Fetch recent runs list."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            
            results = []
            for row in rows:
                data = dict(row)
                if data.get("result"):
                    data["result"] = json.loads(data["result"])
                if data.get("reasoning_steps"):
                    data["reasoning_steps"] = json.loads(data["reasoning_steps"])
                if data.get("tools_used"):
                    data["tools_used"] = json.loads(data["tools_used"])
                results.append(data)
            return results

    def delete_run(self, run_id: str):
        """Delete a run by ID."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def clear_database(self):
        """Clears all runs."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM runs")
