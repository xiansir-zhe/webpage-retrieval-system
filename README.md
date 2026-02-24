# Webpage Retrieval Agent (WRA)

A lazy-loading knowledge agent with an index-first architecture for retrieving and querying information from web pages. Uses a ReAct (Reasoning + Acting) agent pattern to intelligently search, fetch, and extract relevant content from a curated registry of web pages.

## Features

- **Index-First Architecture** — Maintains a registry of page URLs with LLM-generated descriptions, so the agent knows *what* it has before fetching anything.
- **Lazy Loading** — Page content is fetched only when needed, not upfront.
- **Three-Tier Memory** — Tier 0 (index descriptions, always in prompt) → Tier 1 (compressed summaries, disk-cached) → Tier 2 (full page content, ephemeral).
- **BM25 Search** — Fast keyword-based search over index descriptions to find relevant pages.
- **Context Compression** — Automatically compresses context when approaching the LLM's token limit.
- **Interactive CLI** — REPL mode with slash commands, or single-shot queries from the command line.

## Requirements

- Python 3.10+
- An OpenAI-compatible LLM API key (OpenAI, Azure OpenAI, DeepSeek, etc.) or a local Ollama instance

## Installation

```bash
git clone <repo-url>
cd webpage-retrival-system

# Install
pip install -e .

# Optional: local LLM support via Ollama
pip install -e ".[local]"

# Optional: dev dependencies (pytest)
pip install -e ".[dev]"
```

## Configuration

### 1. Set your API key

The default config uses Azure OpenAI. Export the corresponding environment variable:

```bash
export AZURE_OPENAI_API_KEY="your-key-here"
```

### 2. Edit `config.yaml`

Adjust the LLM provider, model, and endpoint to match your setup:

```yaml
llm:
  provider: "openai"
  base_url: "https://api.openai.com/v1"       # or your Azure/DeepSeek/Ollama endpoint
  model: "gpt-4o"                               # any supported model
  api_key: "$OPENAI_API_KEY"                     # env var name prefixed with $
  max_tokens: 16384
  temperature: 0.1

context:
  max_context_tokens: 128000
  compression_threshold: 0.75
  max_extract_tokens: 8000

cache:
  default_ttl_days: 30
  cache_dir: ".cache"

fetcher:
  timeout: 30
  max_content_length: 100000
  user_agent: "WebpageRetrievalAgent/0.1"
```

## Usage

### Interactive REPL

```bash
wra
```

This opens an interactive session where you can ask questions and the agent will search its index, fetch pages as needed, and synthesize answers.

### Single-Shot Query

```bash
wra "How does Gemini image generation work?"
```

### Custom Project Directory

```bash
wra --project-dir /path/to/project
```

This lets you use a different `config.yaml` and `index_registry.json` in another directory.

### Slash Commands

Inside the REPL:

| Command | Description |
|---------|-------------|
| `/add <url> [id] [tags]` | Add a URL to the index (auto-generates description) |
| `/remove <id>` | Remove an index entry |
| `/list` | List all registered indexes |
| `/cache` | Show cached summaries |
| `/clear` | Clear conversation history |
| `/clear-cache` | Clear all cached summaries |
| `/help` | Show available commands |
| `/quit` | Exit the REPL |

## How It Works

1. **You ask a question** in the REPL or via CLI.
2. **The agent searches** its index registry using BM25 to find relevant pages.
3. **Pages are fetched** on demand — HTML is converted to clean Markdown.
4. **An LLM extracts** the relevant information from the page content.
5. **Results are cached** to disk so subsequent queries about the same page are instant.
6. **The agent reasons** over the extracted content and provides a synthesized answer.

## Project Structure

```
├── src/
│   ├── agent.py         # ReAct agent core loop
│   ├── cli.py           # CLI entry point and REPL
│   ├── compressor.py    # Context window compression
│   ├── fetcher.py       # Web page fetching (HTML → Markdown)
│   ├── llm.py           # OpenAI-compatible LLM client
│   ├── memory.py        # Tier 1 disk-backed cache
│   ├── models.py        # Pydantic data models
│   ├── registry.py      # Index registry with BM25 search
│   ├── scratchpad.py    # Research findings accumulator
│   └── tools.py         # Agent tool definitions
├── config.yaml          # Configuration file
├── index_registry.json  # Registered page index
└── pyproject.toml       # Python project metadata
```

## License

MIT
