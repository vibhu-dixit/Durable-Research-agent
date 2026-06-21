from datetime import datetime
from typing import List, Dict, Any
from temporalio.client import Client
from src.config import Config

class TemporalHistoryParser:
    def __init__(self, host: str = Config.TEMPORAL_HOST):
        self.host = host

    async def get_workflow_history_events(self, workflow_id: str, run_id: str = None) -> List[Dict[str, Any]]:
        """Connects to Temporal and retrieves the raw execution history events for a given workflow run."""
        try:
            client = await Client.connect(self.host)
            handle = client.get_workflow_handle(workflow_id, run_id=run_id)
            
            parsed_events = []
            async for event in handle.fetch_history_events():
                event_type = event.event_type.name if hasattr(event.event_type, "name") else str(event.event_type)
                timestamp = event.event_time.ToDatetime().strftime("%H:%M:%S") if event.event_time else ""
                
                event_data = {
                    "id": event.event_id,
                    "type": event_type,
                    "time": timestamp,
                    "details": ""
                }
                
                # Extract event specific details
                if event.HasField("workflow_execution_started_event_attributes"):
                    attrs = event.workflow_execution_started_event_attributes
                    query_val = ""
                    if attrs.input and hasattr(attrs.input, "payloads") and attrs.input.payloads:
                        try:
                            import json
                            raw_data = attrs.input.payloads[0].data.decode("utf-8", errors="ignore")
                            # Try to strip JSON encoding if present
                            try:
                                decoded_val = json.loads(raw_data)
                                if isinstance(decoded_val, str):
                                    query_val = decoded_val
                                else:
                                    query_val = raw_data
                            except Exception:
                                query_val = raw_data
                        except Exception:
                            query_val = "<unparseable query>"
                    event_data["details"] = f"Started workflow with input query: '{query_val}'" if query_val else "Started workflow"
                elif event.HasField("activity_task_scheduled_event_attributes"):
                    attrs = event.activity_task_scheduled_event_attributes
                    event_data["details"] = f"Scheduled Activity: '{attrs.activity_type.name}'"
                elif event.HasField("activity_task_started_event_attributes"):
                    attrs = event.activity_task_started_event_attributes
                    event_data["details"] = f"Started Activity (Attempt {attrs.attempt})"
                elif event.HasField("activity_task_completed_event_attributes"):
                    attrs = event.activity_task_completed_event_attributes
                    event_data["details"] = "Activity completed successfully."
                elif event.HasField("activity_task_failed_event_attributes"):
                    attrs = event.activity_task_failed_event_attributes
                    event_data["details"] = f"Activity FAILED. Error: {attrs.failure.message if attrs.failure else 'Unknown'}"
                elif event.HasField("workflow_execution_completed_event_attributes"):
                    event_data["details"] = "Workflow execution completed successfully!"
                
                parsed_events.append(event_data)
                
            return parsed_events
        except Exception as e:
            return [{"id": 0, "type": "ERROR", "time": "", "details": f"Failed to retrieve Temporal history: {str(e)}"}]
