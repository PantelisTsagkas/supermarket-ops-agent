import pytest

from ops_agent.language import answer_language_instruction, detect_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How many bottles of olive oil does the Kalamaria store have?", "en"),
        ("Πόσα τεμάχια φέτα ΠΟΠ έχει το κατάστημα του Πειραιά;", "el"),
        # Brand names in Latin letters inside a Greek sentence stay Greek.
        ("Πόσα κουτιά Coca-Cola έχουμε στο Χαλάνδρι;", "el"),
        # A Greek place name inside an English sentence stays English.
        ("Is there a promotion on olive oil in Περιστέρι?", "en"),
        # No letters at all: fall back to Greek, the chain's working language.
        ("123?", "el"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_instruction_names_the_language() -> None:
    assert "English" in answer_language_instruction("en")
    assert "Greek" in answer_language_instruction("el")
