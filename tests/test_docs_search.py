from ops_agent.config import PROJECT_ROOT
from ops_agent.docs_search import (
    DocHit,
    DocsSearch,
    format_hits,
    load_nodes,
    parse_source_labels,
)


def test_documents_are_split_by_heading() -> None:
    nodes = load_nodes(PROJECT_ROOT / "docs" / "internal")
    files = {n.metadata["file_name"] for n in nodes}
    assert len(files) == 5
    assert len(nodes) > len(files)  # more than one chunk per document


def test_file_metadata_is_not_embedded() -> None:
    node = load_nodes(PROJECT_ROOT / "docs" / "internal")[0]
    embedded_text = node.get_content(metadata_mode="embed")
    assert "last_modified_date" not in embedded_text
    assert "file_path" not in embedded_text


def test_search_returns_source_and_section(docs_search: DocsSearch) -> None:
    hits = docs_search.search("επιστροφή ευπαθών")
    sections = {(h.source, h.section) for h in hits}
    assert ("politiki-epistrofon.md", "Ευπαθή προϊόντα") in sections


def test_format_hits_labels_each_chunk() -> None:
    hit = DocHit("a.md", "Ενότητα", "κείμενο", 0.9)
    assert format_hits([hit]).startswith("[a.md › Ενότητα]\nκείμενο")
    assert format_hits([]) == "No matching internal documents found."


def test_source_labels_round_trip_through_format_hits() -> None:
    hits = [
        DocHit("psychri-alysida.md", "Τι κάνουμε σε απόκλιση", "Αν ψυγείο [σημείωση]...", 0.9),
        DocHit("paralaves-promitheuton.md", "Παραγγελίες", "Έως τις 14:00.", 0.8),
    ]
    assert parse_source_labels(format_hits(hits)) == [
        "psychri-alysida.md › Τι κάνουμε σε απόκλιση",
        "paralaves-promitheuton.md › Παραγγελίες",
    ]
    assert parse_source_labels(format_hits([])) == []
