import ast
import operator as op
from typing import Dict, Any
from tavily import TavilyClient
from langchain_community.tools import DuckDuckGoSearchRun
from src.config import Config

# --- Safe Math Evaluator ---
OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg
}

def safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif hasattr(ast, "Num") and isinstance(node, getattr(ast, "Num")):  # Fallback for Python < 3.8
        return node.n
    elif isinstance(node, ast.BinOp):
        return OPERATORS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        return OPERATORS[type(node.op)](safe_eval(node.operand))
    else:
        raise TypeError(f"Unsupported mathematical syntax: {type(node)}")

def evaluate_math(expression: str) -> str:
    """Safely evaluates a mathematical expression using AST parsing."""
    try:
        cleaned = expression.replace(" ", "").replace("^", "**")
        tree = ast.parse(cleaned, mode='eval')
        result = safe_eval(tree.body)
        return str(result)
    except Exception as e:
        return f"Error: Cannot evaluate expression '{expression}'. Detail: {str(e)}"

# --- Web Search Tools ---
def search_tavily(query: str, api_key: str) -> str:
    """Search the web using Tavily Client."""
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=5)
        results = response.get("results", [])
        if not results:
            return f"No results found for query: '{query}'"
        
        formatted = []
        for idx, item in enumerate(results, 1):
            formatted.append(f"[{idx}] Source: {item.get('url')}\nContent: {item.get('content')}\n")
        return "\n".join(formatted)
    except Exception as e:
        raise RuntimeError(f"Tavily search failed: {str(e)}")

def search_ddg(query: str) -> str:
    """Search the web using DuckDuckGo (no key required)."""
    try:
        search = DuckDuckGoSearchRun()
        return search.run(query)
    except Exception as e:
        return f"DuckDuckGo search failed: {str(e)}"

# --- Main Tool Interfaces ---
def web_search(query: str, api_key: str = "") -> str:
    """Searches the web for information on a query.
    If Tavily key is provided or config has it, it uses Tavily. Otherwise, falls back to DuckDuckGo.
    """
    key = api_key or Config.TAVILY_API_KEY
    if key and key != "YOUR_TAVILY_API_KEY_HERE":
        try:
            return search_tavily(query, key)
        except Exception as e:
            # Fallback to DDG on failure
            return f"Tavily search failed (falling back to DDG): {str(e)}\n\nDuckDuckGo Results:\n" + search_ddg(query)
    else:
        return search_ddg(query)

def calculator(expression: str) -> str:
    """Evaluates a mathematical expression safely."""
    return evaluate_math(expression)
