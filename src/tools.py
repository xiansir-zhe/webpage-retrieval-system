"""Agent tools — functions the agent can invoke."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import Agent

# Tool registry
TOOLS: dict[str, dict] = {}


def tool(name: str, description: str, parameters: dict):
    """Decorator to register a tool function."""
    def decorator(func):
        TOOLS[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "function": func,
        }
        return func
    return decorator


@tool(
    name="search_indexes",
    description="Search the knowledge index registry to find relevant pages for a query. Returns matching index entries with their descriptions. Use this FIRST to find which indexes might have the answer.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query to match against index descriptions and tags"}
        },
        "required": ["query"],
    },
)
def search_indexes(agent: Agent, query: str) -> str:
    results = agent.registry.search_by_query(query, top_k=5)
    if not results:
        return "No matching indexes found. Consider adding a new index with add_index."
    lines = []
    for e in results:
        cached = "cached" if agent.memory.is_fresh(e.id, e.ttl_days) else "not cached"
        parent_note = f" (under [{e.parent_id}])" if e.parent_id else ""
        lines.append(f"- [{e.id}] ({cached}){parent_note} {e.url}\n  {e.description}")
    return "\n".join(lines)


@tool(
    name="browse_indexes",
    description="Browse the hierarchical structure of the knowledge index registry. Use this to navigate the index tree, see categories, and discover related indexes.",
    parameters={
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "description": "Browse mode: 'roots' (top-level categories with child counts), 'children' (children of an entry), 'path' (breadcrumb from root), 'tree' (full hierarchy)",
                "enum": ["roots", "children", "path", "tree"],
            },
            "index_id": {
                "type": "string",
                "description": "Index ID (required for 'children' and 'path' modes)",
            },
        },
        "required": ["mode"],
    },
)
def browse_indexes(agent: Agent, mode: str, index_id: str = "") -> str:
    if mode == "roots":
        roots = agent.registry.get_roots()
        if not roots:
            return "No top-level indexes. The registry is empty or all indexes have parents."
        lines = []
        for e in sorted(roots, key=lambda x: x.id):
            child_count = len(agent.registry.get_children(e.id))
            cached = "cached" if agent.memory.is_fresh(e.id, e.ttl_days) else "not cached"
            suffix = f" ({child_count} children)" if child_count else ""
            lines.append(f"- [{e.id}] ({cached}){suffix}\n  {e.description}")
        return "\n".join(lines)

    elif mode == "children":
        if not index_id:
            return "Error: index_id is required for 'children' mode."
        entry = agent.registry.get(index_id)
        if not entry:
            return f"Index '{index_id}' not found."
        children = agent.registry.get_children(index_id)
        if not children:
            return f"[{index_id}] has no children."
        # Show breadcrumb path
        path = agent.registry.get_path(index_id)
        breadcrumb = " > ".join(e.id for e in path)
        lines = [f"Path: {breadcrumb}", f"Children of [{index_id}]:"]
        for c in sorted(children, key=lambda x: x.id):
            grandchild_count = len(agent.registry.get_children(c.id))
            cached = "cached" if agent.memory.is_fresh(c.id, c.ttl_days) else "not cached"
            suffix = f" ({grandchild_count} children)" if grandchild_count else ""
            lines.append(f"  - [{c.id}] ({cached}){suffix}\n    {c.description}")
        return "\n".join(lines)

    elif mode == "path":
        if not index_id:
            return "Error: index_id is required for 'path' mode."
        path = agent.registry.get_path(index_id)
        if not path:
            return f"Index '{index_id}' not found."
        parts = []
        for i, e in enumerate(path):
            indent = "  " * i
            parts.append(f"{indent}{'>' if i > 0 else ''} [{e.id}] {e.description[:80]}")
        return "\n".join(parts)

    elif mode == "tree":
        tree_text = agent.registry.get_tree()
        return tree_text

    return f"Unknown mode: {mode}. Use roots, children, path, or tree."


@tool(
    name="fetch_page",
    description="Fetch and read a page from a registered index. The page content will be extracted and made available for answering questions. Use after search_indexes to load a specific page.",
    parameters={
        "type": "object",
        "properties": {
            "index_id": {"type": "string", "description": "The index ID to fetch (from search_indexes results)"}
        },
        "required": ["index_id"],
    },
)
def fetch_page(agent: Agent, index_id: str) -> str:
    entry = agent.registry.get(index_id)
    if not entry:
        return f"Index '{index_id}' not found."

    # Check Tier 1 cache first
    if agent.memory.is_fresh(index_id, entry.ttl_days):
        cached = agent.memory.load_summary(index_id)
        agent.scratchpad.add(index_id, entry.url, cached["summary"])
        return f"[From cache] {entry.url}\n\n{cached['summary']}"

    # Fetch from web (Tier 2)
    result = agent.fetcher.fetch(entry.url)
    if not result.success:
        return f"Failed to fetch {entry.url}: {result.error}"

    # Extract relevant content using keyword pre-filter
    content = agent.fetcher.extract_relevant(result.content, agent.current_query or "", max_chunks=5)

    # Use LLM to compress into a focused extraction
    extracted = agent.compressor.extract_relevant(content, agent.current_query or "", agent.llm.complete)

    # Cache the extraction as Tier 1 summary
    agent.memory.save_summary(index_id, entry.url, extracted)

    # Update last_fetched
    agent.registry.update(index_id, last_fetched=datetime.now())

    # Add to scratchpad
    agent.scratchpad.add(index_id, entry.url, extracted)

    return f"[Fetched] {result.title} ({result.url})\n\n{extracted}"


@tool(
    name="fetch_url",
    description="Fetch any URL directly (not from index registry). Use for URLs the user provides that aren't registered yet.",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to fetch"},
        },
        "required": ["url"],
    },
)
def fetch_url(agent: Agent, url: str) -> str:
    result = agent.fetcher.fetch(url)
    if not result.success:
        return f"Failed to fetch {url}: {result.error}"
    content = agent.fetcher.extract_relevant(result.content, agent.current_query or "", max_chunks=5)
    extracted = agent.compressor.extract_relevant(content, agent.current_query or "", agent.llm.complete)
    agent.scratchpad.add("direct-url", url, extracted)
    return f"[Fetched] {result.title} ({url})\n\n{extracted}"


@tool(
    name="add_index",
    description="Add a new URL to the knowledge index registry. The agent will auto-generate a description by fetching the page. Use when discovering a useful new documentation page.",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to register"},
            "id": {"type": "string", "description": "Short unique slug ID (e.g. 'langchain-retriever')"},
            "tags": {"type": "string", "description": "Comma-separated tags (e.g. 'langchain,retriever,rag')"},
            "parent_id": {"type": "string", "description": "Optional parent index ID for hierarchical organization"},
        },
        "required": ["url", "id"],
    },
)
def add_index(agent: Agent, url: str, id: str, tags: str = "", parent_id: str = "") -> str:
    from .models import IndexEntry

    # Fetch the page to auto-generate description
    result = agent.fetcher.fetch(url)
    if not result.success:
        return f"Failed to fetch {url}: {result.error}. Index not added."

    # Generate description using LLM
    snippet = result.content[:5000]
    description = agent.llm.complete(
        f"Write a concise description (3-5 sentences) of what this web page covers. "
        f"Focus on the specific topics, APIs, or concepts it documents. "
        f"This description will be used to decide whether to fetch this page when answering questions.\n\n"
        f"Page title: {result.title}\nURL: {url}\nContent preview:\n{snippet}\n\nDescription:"
    )

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    entry = IndexEntry(
        id=id, url=url, description=description.strip(),
        tags=tag_list, parent_id=parent_id or None,
    )
    agent.registry.add(entry)

    # Also cache the page summary
    extracted = agent.compressor.extract_relevant(result.content, "general overview", agent.llm.complete)
    agent.memory.save_summary(id, url, extracted)
    agent.registry.update(id, last_fetched=datetime.now())

    return f"Added index [{id}] for {url}\nDescription: {description.strip()}\nTags: {tag_list}"


@tool(
    name="update_index",
    description="Update an existing index entry's description or tags.",
    parameters={
        "type": "object",
        "properties": {
            "index_id": {"type": "string", "description": "Index ID to update"},
            "description": {"type": "string", "description": "New description (optional)"},
            "tags": {"type": "string", "description": "New comma-separated tags (optional)"},
        },
        "required": ["index_id"],
    },
)
def update_index(agent: Agent, index_id: str, description: str = "", tags: str = "") -> str:
    kwargs = {}
    if description:
        kwargs["description"] = description
    if tags:
        kwargs["tags"] = [t.strip() for t in tags.split(",") if t.strip()]
    if not kwargs:
        return "Nothing to update."
    result = agent.registry.update(index_id, **kwargs)
    if not result:
        return f"Index '{index_id}' not found."
    return f"Updated [{index_id}]: {kwargs}"


@tool(
    name="list_indexes",
    description="List all registered indexes with their descriptions and status.",
    parameters={"type": "object", "properties": {}},
)
def list_indexes(agent: Agent) -> str:
    return agent.registry.format_for_prompt()


def get_tools_for_prompt() -> str:
    """Format tool descriptions for the system prompt."""
    lines = []
    for name, info in TOOLS.items():
        params = info["parameters"].get("properties", {})
        param_strs = []
        required = info["parameters"].get("required", [])
        for pname, pinfo in params.items():
            req = " (required)" if pname in required else " (optional)"
            param_strs.append(f"    - {pname}: {pinfo.get('description', '')}{req}")
        params_text = "\n".join(param_strs) if param_strs else "    (no parameters)"
        lines.append(f"### {name}\n{info['description']}\nParameters:\n{params_text}")
    return "\n\n".join(lines)


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    """Parse a tool call from the agent's response.

    Expected format:
    TOOL: tool_name
    ARGS: {"key": "value", ...}

    Returns (tool_name, args_dict) or None if no tool call found.
    """
    tool_match = re.search(r'TOOL:\s*(\w+)', text)
    if not tool_match:
        return None
    tool_name = tool_match.group(1)
    args_match = re.search(r'ARGS:\s*(\{.*?\})', text, re.DOTALL)
    args = {}
    if args_match:
        try:
            args = json.loads(args_match.group(1))
        except json.JSONDecodeError:
            pass
    return tool_name, args


def execute_tool(agent: Agent, tool_name: str, args: dict) -> str:
    """Execute a registered tool and return the result."""
    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}. Available: {', '.join(TOOLS.keys())}"
    func = TOOLS[tool_name]["function"]
    try:
        return func(agent, **args)
    except TypeError as e:
        return f"Tool argument error: {e}"
    except Exception as e:
        return f"Tool execution error: {e}"
