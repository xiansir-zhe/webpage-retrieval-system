"""Context window compression and assembly."""

from typing import Callable


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


class ContextCompressor:
    """Handles context window budget and compression."""

    def __init__(self, max_context_tokens: int = 16000,
                 compression_threshold: float = 0.75,
                 max_extract_tokens: int = 3000):
        self.max_context_tokens = max_context_tokens
        self.compression_threshold = compression_threshold
        self.max_extract_tokens = max_extract_tokens

    def should_compress(self, current_tokens: int) -> bool:
        """Returns True if we should compress to free up space."""
        return current_tokens > int(self.max_context_tokens * self.compression_threshold)

    def extract_relevant(self, page_content: str, query: str,
                         llm_func: Callable[[str], str]) -> str:
        """Use LLM to extract only the relevant parts of a page for the query.

        This is the 'extract-then-discard' pattern: we don't put the full page
        into the agent context. Instead we extract the useful parts first.
        """
        prompt = f"""Extract the key information from this page content that is relevant to the query.
Produce a focused extraction (max ~{self.max_extract_tokens} tokens) that preserves:
- Specific facts, numbers, and names
- Code examples if present
- API signatures and parameter descriptions
- Key concepts and relationships

Query: {query}

Page content:
{page_content[:50000]}

Extracted relevant content:"""
        return llm_func(prompt)

    def compress_findings(self, findings_text: str,
                          llm_func: Callable[[str], str]) -> str:
        """Compress accumulated findings into a shorter summary."""
        prompt = f"""Merge and compress the following research findings into a concise summary.
Preserve key facts, code examples, and specific technical details.
Remove redundancy and verbose explanations. Keep it under 500 tokens.

Findings:
{findings_text}

Compressed summary:"""
        return llm_func(prompt)

    def compress_conversation(self, messages: list[dict],
                              llm_func: Callable[[str], str]) -> str:
        """Compress conversation history into a summary."""
        convo_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in messages
        )
        prompt = f"""Summarize this conversation concisely, preserving:
- The user's original questions and goals
- Key answers and facts discovered
- Any pending questions or next steps

Conversation:
{convo_text}

Summary:"""
        return llm_func(prompt)

    def build_context(self, system_prompt: str, index_descriptions: str,
                      scratchpad_text: str, current_content: str | None,
                      messages: list[dict],
                      llm_func: Callable[[str], str] | None = None) -> list[dict]:
        """Assemble the full context window, compressing if needed.

        Returns a list of messages ready for the LLM API.
        """
        # Build system message
        system_parts = [system_prompt, "\n## Available Knowledge Indexes\n", index_descriptions]
        if scratchpad_text:
            system_parts.append(f"\n## Research Findings So Far\n{scratchpad_text}")
        if current_content:
            system_parts.append(f"\n## Currently Loaded Page Content\n{current_content}")

        system_msg = "\n".join(system_parts)

        # Estimate total tokens
        total = estimate_tokens(system_msg)
        for m in messages:
            total += estimate_tokens(m["content"])

        # Compress if over budget
        if self.should_compress(total) and llm_func:
            # First try compressing scratchpad
            if scratchpad_text and estimate_tokens(scratchpad_text) > 500:
                compressed_pad = self.compress_findings(scratchpad_text, llm_func)
                system_parts = [system_prompt, "\n## Available Knowledge Indexes\n",
                               index_descriptions,
                               f"\n## Research Findings So Far (compressed)\n{compressed_pad}"]
                if current_content:
                    system_parts.append(f"\n## Currently Loaded Page Content\n{current_content}")
                system_msg = "\n".join(system_parts)

            # If still over, compress older conversation messages
            total = estimate_tokens(system_msg) + sum(estimate_tokens(m["content"]) for m in messages)
            if self.should_compress(total) and len(messages) > 4:
                old_msgs = messages[:-4]
                recent_msgs = messages[-4:]
                summary = self.compress_conversation(old_msgs, llm_func)
                messages = [{"role": "system", "content": f"[Previous conversation summary]\n{summary}"}] + recent_msgs

        result = [{"role": "system", "content": system_msg}]
        result.extend(messages)
        return result
