"""The README opens with the technical report's Figure 1, the diagram of the app's path.

Each document holds exactly one Mermaid block, and the README's is the report's, word for word,
so the two cannot drift apart.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MERMAID = re.compile(r"^```mermaid\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def diagrams(doc):
    """A document's Mermaid blocks, with its line endings read as LF."""
    return MERMAID.findall((REPO / doc).read_bytes().decode("utf-8").replace("\r\n", "\n"))


def test_each_document_holds_one_diagram():
    for doc in ("README.md", "docs/technical_report.md"):
        found = diagrams(doc)
        assert len(found) == 1, f"{doc} holds {len(found)} Mermaid blocks"


def test_the_readme_holds_the_reports_diagram_word_for_word():
    readme, report = diagrams("README.md"), diagrams("docs/technical_report.md")
    assert readme == report, "the README's diagram differs from the report's Figure 1"