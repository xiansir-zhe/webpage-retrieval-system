"""Web page fetcher — fetch URLs and convert to clean markdown."""

import re
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md


@dataclass
class FetchResult:
    """Result of fetching a web page."""

    url: str
    title: str
    content: str  # clean markdown content
    raw_length: int  # original HTML length
    content_length: int  # markdown content length
    success: bool
    error: str | None = None


class WebFetcher:
    def __init__(
        self,
        timeout: int = 30,
        max_content_length: int = 100000,
        user_agent: str = "WebpageRetrievalAgent/0.1",
    ):
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.headers = {"User-Agent": user_agent}

    def fetch(self, url: str) -> FetchResult:
        """Fetch a URL and return clean markdown content."""
        try:
            with httpx.Client(
                timeout=self.timeout, follow_redirects=True, headers=self.headers
            ) as client:
                resp = client.get(url)
                resp.raise_for_status()

            raw_html = resp.text
            soup = BeautifulSoup(raw_html, "html.parser")

            # Extract title
            title = ""
            if soup.title and soup.title.string:
                title = soup.title.string.strip()

            # Remove noise elements
            for tag in soup.find_all(
                [
                    "script",
                    "style",
                    "nav",
                    "footer",
                    "header",
                    "aside",
                    "iframe",
                    "noscript",
                    "svg",
                    "img",
                ]
            ):
                tag.decompose()

            # Try to find main content area
            main = (
                soup.find("main")
                or soup.find("article")
                or soup.find("div", {"role": "main"})
                or soup.find(
                    "div",
                    class_=lambda c: c
                    and (
                        "content" in c.lower()
                        or "article" in c.lower()
                        or "doc" in c.lower()
                    ),
                )
                or soup.body
                or soup
            )

            # Convert to markdown
            content = md(
                str(main),
                heading_style="ATX",
                code_language_callback=lambda el: el.get("class", [""])[0].replace(
                    "language-", ""
                )
                if el.get("class")
                else "",
            )

            # Clean up excessive whitespace
            content = re.sub(r"\n{3,}", "\n\n", content)
            content = content.strip()

            # Truncate if too long
            if len(content) > self.max_content_length:
                content = (
                    content[: self.max_content_length]
                    + "\n\n[... content truncated ...]"
                )

            return FetchResult(
                url=url,
                title=title,
                content=content,
                raw_length=len(raw_html),
                content_length=len(content),
                success=True,
            )
        except httpx.HTTPStatusError as e:
            return FetchResult(
                url=url,
                title="",
                content="",
                raw_length=0,
                content_length=0,
                success=False,
                error=f"HTTP {e.response.status_code}: {e.response.reason_phrase}",
            )
        except httpx.RequestError as e:
            return FetchResult(
                url=url,
                title="",
                content="",
                raw_length=0,
                content_length=0,
                success=False,
                error=f"Request failed: {str(e)}",
            )
        except Exception as e:
            return FetchResult(
                url=url,
                title="",
                content="",
                raw_length=0,
                content_length=0,
                success=False,
                error=f"Unexpected error: {str(e)}",
            )

    def extract_relevant(
        self,
        content: str,
        query: str,
        max_chunks: int = 3,
        chunk_size: int = 1500,
    ) -> str:
        """Extract chunks from content most relevant to the query using simple keyword matching.

        This is a cheap local extraction — no LLM needed. Used as a pre-filter
        before sending content to the LLM for full analysis.
        """
        if len(content) <= chunk_size:
            return content

        # Split into chunks by double newline (paragraph-level)
        paragraphs = content.split("\n\n")

        # Build chunks of ~chunk_size chars
        chunks: list[str] = []
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        if not chunks:
            return content[: chunk_size * max_chunks]

        # Score each chunk by keyword overlap with query
        query_terms = set(query.lower().split())
        scored = []
        for i, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            score = sum(1 for term in query_terms if term in chunk_lower)
            # Boost early chunks (often contain key definitions)
            score += 0.5 if i == 0 else 0
            scored.append((score, i, chunk))

        scored.sort(key=lambda x: (-x[0], x[1]))

        # Take top chunks, but maintain original order
        selected = sorted(scored[:max_chunks], key=lambda x: x[1])

        result = "\n\n---\n\n".join(chunk for _, _, chunk in selected)
        return result
