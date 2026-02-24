"""ReAct agent loop — the brain of the system."""

from __future__ import annotations

from pathlib import Path

import yaml

from .compressor import ContextCompressor, estimate_tokens
from .fetcher import WebFetcher
from .llm import LLMClient
from .memory import MemoryManager
from .registry import IndexRegistry
from .scratchpad import Scratchpad
from .tools import execute_tool, get_tools_for_prompt, parse_tool_call

SYSTEM_PROMPT = """\
You are a knowledge retrieval agent. You answer questions by looking up information \
from a curated index of web pages (mostly technical documentation).

## How you work
1. When the user asks a question, first check the Available Knowledge Indexes below.
   Indexes are organized hierarchically — parent categories contain related child indexes.
2. Use search_indexes to find relevant indexes by keyword, or browse_indexes to navigate the hierarchy tree.
   - browse_indexes mode="roots" shows top-level categories with child counts.
   - browse_indexes mode="children" + index_id drills into a category.
   - browse_indexes mode="tree" shows the full hierarchy at a glance.
3. Use fetch_page to load a specific index's content. Only fetch when needed.
4. After reading the fetched content, answer the user's question.
5. If no index matches, use fetch_url to fetch a URL the user provides, or suggest adding a new index.

## Tool calling format
When you need to use a tool, respond EXACTLY in this format:
THOUGHT: <your reasoning about what to do>
TOOL: <tool_name>
ARGS: {{"param": "value"}}

When you have the answer and do NOT need a tool, respond normally without TOOL/ARGS.

## Available Tools
{tools}
"""


class Agent:
    """ReAct agent with lazy-loading knowledge retrieval."""

    def __init__(self, project_dir: Path | None = None):
        self.project_dir = project_dir or Path(".")
        self._load_config()

        self.llm = LLMClient(
            base_url=self.config["llm"]["base_url"],
            model=self.config["llm"]["model"],
            api_key=self.config["llm"]["api_key"],
            max_tokens=self.config["llm"]["max_tokens"],
            temperature=self.config["llm"]["temperature"],
        )
        self.registry = IndexRegistry(self.project_dir / "index_registry.json")
        self.fetcher = WebFetcher(
            timeout=self.config["fetcher"]["timeout"],
            max_content_length=self.config["fetcher"]["max_content_length"],
            user_agent=self.config["fetcher"]["user_agent"],
        )
        self.memory = MemoryManager(self.project_dir / self.config["cache"]["cache_dir"])
        self.compressor = ContextCompressor(
            max_context_tokens=self.config["context"]["max_context_tokens"],
            compression_threshold=self.config["context"]["compression_threshold"],
            max_extract_tokens=self.config["context"]["max_extract_tokens"],
        )
        self.scratchpad = Scratchpad()
        self.messages: list[dict] = []
        self.current_query: str | None = None

    def _load_config(self) -> None:
        config_path = self.project_dir / "config.yaml"
        if config_path.exists():
            self.config = yaml.safe_load(config_path.read_text())
        else:
            self.config = {
                "llm": {"provider": "openai", "base_url": "https://api.openai.com/v1",
                         "model": "gpt-4o-mini", "api_key": "$OPENAI_API_KEY",
                         "max_tokens": 4096, "temperature": 0.1},
                "context": {"max_context_tokens": 16000, "compression_threshold": 0.75,
                            "max_extract_tokens": 3000},
                "cache": {"default_ttl_days": 30, "cache_dir": ".cache"},
                "fetcher": {"timeout": 30, "max_content_length": 100000,
                           "user_agent": "WebpageRetrievalAgent/0.1"},
            }

    def _build_messages(self) -> list[dict]:
        """Build the full message list for the LLM, with compression."""
        system = SYSTEM_PROMPT.format(tools=get_tools_for_prompt())
        index_desc = self.registry.format_for_prompt()
        scratchpad_text = self.scratchpad.to_text()

        return self.compressor.build_context(
            system_prompt=system,
            index_descriptions=index_desc,
            scratchpad_text=scratchpad_text,
            current_content=None,  # current page content is in scratchpad
            messages=self.messages,
            llm_func=self.llm.complete,
        )

    def ask(self, question: str, max_steps: int = 8) -> str:
        """Process a user question through the ReAct loop.

        Returns the final answer text.
        """
        self.current_query = question
        self.messages.append({"role": "user", "content": question})

        for step in range(max_steps):
            # Build context and call LLM
            context = self._build_messages()
            response = self.llm.chat(context)

            # Check if the response contains a tool call
            tool_call = parse_tool_call(response)

            if tool_call is None:
                # No tool call — this is the final answer
                self.messages.append({"role": "assistant", "content": response})
                self.current_query = None

                # Compress scratchpad if it's getting large
                if self.scratchpad.token_estimate() > 1000:
                    self.scratchpad.compress(self.llm.complete)

                return response

            # Execute the tool
            tool_name, args = tool_call
            tool_result = execute_tool(self, tool_name, args)

            # Add the thought + tool call and result to conversation
            self.messages.append({"role": "assistant", "content": response})
            self.messages.append({
                "role": "user",
                "content": f"[Tool Result for {tool_name}]\n{tool_result}"
            })

        # Max steps reached
        final = "I've done multiple lookups but couldn't fully resolve the question. Here's what I found so far:\n\n"
        final += self.scratchpad.to_text() if self.scratchpad else "No findings accumulated."
        self.messages.append({"role": "assistant", "content": final})
        self.current_query = None
        return final

    def reset(self) -> None:
        """Reset conversation state (keep indexes and cache)."""
        self.messages.clear()
        self.scratchpad.clear()
        self.current_query = None
