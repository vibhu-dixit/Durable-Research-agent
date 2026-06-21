from src.agent.state import AgentState

class MermaidFlowchart:
    def __init__(self, direction="TD"):
        self.direction = direction
        self.nodes = []
        self.links = []
        self.styles = []
        
    def build_from_state(self, state: AgentState) -> str:
        """Parses the AgentState's reasoning_steps to build a custom color-coded Mermaid flowchart."""
        reasoning_steps = state.get("reasoning_steps", [])
        if not reasoning_steps:
            return f"graph {self.direction}\n    start([\"Waiting for agent initialization...\"])"
            
        lines = [f"graph {self.direction}"]
        
        # Add START node
        self._add_node("start", "🟢 Research Query Submitted", shape="stadium")
        
        last_node_id = "start"
        
        # Iterate and construct flow nodes
        for idx, rstep in enumerate(reasoning_steps):
            step_type = rstep["step"]
            iteration = rstep.get("iteration", 0)
            time_str = rstep.get("time", "")
            
            node_id = f"step_{idx}_{step_type}"
            
            if step_type == "think":
                label = f"🧠 Think (Iter {iteration})<br/>{time_str}"
                self._add_node(node_id, label, shape="rounded")
                self._add_style(node_id, fill="#1e3a8a", stroke="#3b82f6", color="#ffffff") # Deep Blue
                
            elif step_type == "observe":
                label = f"🔧 Tool Call & Observe<br/>{time_str}"
                self._add_node(node_id, label, shape="hexagon")
                self._add_style(node_id, fill="#b45309", stroke="#f59e0b", color="#ffffff") # Amber / Orange
                
            elif step_type == "critique":
                label = f"🔍 Critique & Review<br/>{time_str}"
                self._add_node(node_id, label, shape="diamond")
                self._add_style(node_id, fill="#581c87", stroke="#a855f7", color="#ffffff") # Purple
                
            elif step_type == "final_answer":
                label = f"🏆 Synthesis & Report<br/>{time_str}"
                self._add_node(node_id, label, shape="stadium")
                self._add_style(node_id, fill="#065f46", stroke="#10b981", color="#ffffff") # Emerald Green
                
            else:
                label = f"Node {step_type}"
                self._add_node(node_id, label, shape="rect")
                
            # Add link from last node
            self._add_link(last_node_id, node_id)
            last_node_id = node_id
            
        # Add END node if completed
        if reasoning_steps[-1]["step"] == "final_answer":
            self._add_node("complete", "🏁 Research Complete", shape="stadium")
            self._add_style("complete", fill="#1f2937", stroke="#4b5563", color="#ffffff")
            self._add_link(last_node_id, "complete")
            
        # Compile everything
        lines.extend(self.nodes)
        lines.extend(self.links)
        lines.extend(self.styles)
        
        return "\n".join(lines)
        
    def _add_node(self, node_id: str, label: str, shape: str = "rect"):
        shapes = {
            "rect": f'{node_id}["{label}"]',
            "rounded": f'{node_id}("{label}")',
            "diamond": f'{node_id}{{"{label}"}}',
            "circle": f'{node_id}(("{label}"))',
            "hexagon": f'{node_id}{{{{"{label}"}}}}',
            "stadium": f'{node_id}(["{label}"])',
        }
        self.nodes.append(f"    {shapes.get(shape, shapes['rect'])}")
        
    def _add_link(self, src: str, dst: str, label: str = ""):
        if label:
            self.links.append(f'    {src} -->|"{label}"| {dst}')
        else:
            self.links.append(f'    {src} --> {dst}')
            
    def _add_style(self, node_id: str, fill: str, stroke: str, color: str = "#fff"):
        self.styles.append(f'    style {node_id} fill:{fill},stroke:{stroke},color:{color},stroke-width:2px')
