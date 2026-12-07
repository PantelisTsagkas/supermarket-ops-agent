"""Search over internal company documents (RAG retrieval), built with LlamaIndex.

LlamaIndex does the document work: loading markdown files, splitting them by heading,
embedding the chunks and finding the closest ones to a question. The LangChain agent
then uses this as one of its tools, next to the MCP store tools.

Build the index once (it costs a few embedding calls) with:  uv run ops-agent-index
"""

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import BaseNode

from ops_agent.config import Settings, get_settings

TOP_K = 3

# The label format_hits puts above each chunk, e.g. [psychri-alysida.md › Έλεγχοι].
SOURCE_LABEL = re.compile(r"^\[(?P<source>[^\]\n]+?) › (?P<section>[^\]\n]+)\]$", re.MULTILINE)

# File metadata that should not be mixed into the text we embed.
EXCLUDED_METADATA = ["file_path", "file_type", "file_size", "creation_date", "last_modified_date"]


@dataclass(frozen=True)
class DocHit:
    source: str  # file name, e.g. "politiki-epistrofon.md"
    section: str  # heading of the chunk, e.g. "Ευπαθή προϊόντα"
    text: str
    score: float


def default_embedding(settings: Settings) -> BaseEmbedding:
    # Imported here so tests that use a mock embedding do not need an OpenAI key.
    from llama_index.embeddings.openai import OpenAIEmbedding

    return OpenAIEmbedding(model=settings.embedding_model)


def load_nodes(docs_dir: Path) -> list[BaseNode]:
    """Read the markdown files and split them into one chunk per heading section."""
    documents = SimpleDirectoryReader(str(docs_dir), required_exts=[".md"]).load_data()
    for document in documents:
        document.excluded_embed_metadata_keys = EXCLUDED_METADATA
        document.excluded_llm_metadata_keys = EXCLUDED_METADATA
    return MarkdownNodeParser().get_nodes_from_documents(documents)


def build_index(docs_dir: Path, embed_model: BaseEmbedding) -> VectorStoreIndex:
    return VectorStoreIndex(load_nodes(docs_dir), embed_model=embed_model)


def load_or_build_index(
    settings: Settings, embed_model: BaseEmbedding | None = None
) -> VectorStoreIndex:
    """Load the saved index from disk, or build and save it if there is none yet."""
    embed_model = embed_model or default_embedding(settings)
    if (settings.index_dir / "docstore.json").exists():
        storage = StorageContext.from_defaults(persist_dir=str(settings.index_dir))
        return load_index_from_storage(storage, embed_model=embed_model)  # type: ignore[return-value]
    index = build_index(settings.docs_dir, embed_model)
    index.storage_context.persist(persist_dir=str(settings.index_dir))
    return index


def _section_title(node: BaseNode) -> str:
    first_line = node.get_content().strip().splitlines()[0] if node.get_content().strip() else ""
    return first_line.lstrip("#").strip() if first_line.startswith("#") else "(εισαγωγή)"


class DocsSearch:
    def __init__(self, index: VectorStoreIndex, top_k: int = TOP_K) -> None:
        self._retriever = index.as_retriever(similarity_top_k=top_k)

    def search(self, query: str) -> list[DocHit]:
        results = self._retriever.retrieve(query)
        return [
            DocHit(
                source=str(result.node.metadata.get("file_name", "unknown")),
                section=_section_title(result.node),
                text=result.node.get_content().strip(),
                score=round(float(result.score or 0.0), 3),
            )
            for result in results
        ]


def format_hits(hits: list[DocHit]) -> str:
    """Turn hits into the text the agent sees, each with a label like [file.md › Section]."""
    if not hits:
        return "No matching internal documents found."
    blocks = [f"[{hit.source} › {hit.section}]\n{hit.text}" for hit in hits]
    return "\n\n---\n\n".join(blocks)


def parse_source_labels(tool_output: str) -> list[str]:
    """Read the "file › section" labels back out of a search_internal_docs result.

    Args:
        tool_output: Text returned by the docs tool, as built by format_hits.

    Returns:
        Labels like "psychri-alysida.md › Έλεγχοι", in the order they were returned.
    """
    return [f"{m['source']} › {m['section']}" for m in SOURCE_LABEL.finditer(tool_output)]


def make_docs_tool(docs_search: DocsSearch) -> BaseTool:
    @tool
    def search_internal_docs(query: str) -> str:
        """Search the company's internal procedures and policies (in Greek).

        Covers: returns policy, cold chain and fridge temperatures, supplier deliveries and
        order cut-offs, expiry-date discounts and donations, store opening hours and shifts.
        Write the query in Greek for best results. Cite the [file › section] label in your answer.
        """
        return format_hits(docs_search.search(query))

    return search_internal_docs


def main() -> None:
    """Build (or rebuild) the saved index. Needs OPENAI_API_KEY."""
    settings = get_settings()
    index = build_index(settings.docs_dir, default_embedding(settings))
    index.storage_context.persist(persist_dir=str(settings.index_dir))
    print(f"Indexed {len(index.docstore.docs)} chunks into {settings.index_dir}")


if __name__ == "__main__":
    main()
