"""The technical report cites, word for word, every dataset it names.

A dataset's required citation is the quoted block, or blocks, under its heading in the Required
Citations section of docs/data_sources.md. Once the report names a dataset outside its References
section, each of those blocks must appear in References; only line breaks may differ.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REPORT = "docs/technical_report.md"
SOURCES = "docs/data_sources.md"

# The names that count as naming a dataset, by its heading under Required Citations.
NAMES = {
    "UBFC-rPPG": ("UBFC-rPPG",),
    "UBFC-Phys": ("UBFC-Phys",),
    "MCD-rPPG": ("MCD-rPPG", "MCD"),
    "ECG-Fitness": ("ECG-Fitness",),
    "DLCN": ("DLCN",),
    "PhysDrive": ("PhysDrive",),
    "VitalVideos-Worldwide": ("VitalVideos",),
    "Rice iPPG (HRVCam)": ("Rice iPPG", "HRVCam"),
    "MR-NIRP Indoor": ("MR-NIRP",),
}


def read(path):
    return (REPO / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def flat(text):
    """Text with every run of whitespace, line breaks included, as one space."""
    return " ".join(text.split())


def section(text, heading):
    """The span of a level-2 section, from its heading to the next level-2 heading; None when
    the text has no such heading."""
    start = re.search(rf"^## {re.escape(heading)}[ \t]*$", text, re.M)
    if start is None:
        return None
    after = re.compile(r"^## ", re.M).search(text, start.end())
    return start.start(), after.start() if after else len(text)


def quoted_blocks(text):
    """Each run of quoted lines ('> ...'), without the quote marks, whitespace collapsed."""
    return [flat(re.sub(r"^> ?", "", block, flags=re.M))
            for block in re.findall(r"(?:^>.*(?:\n|$))+", text, re.M)]


def required_citations(text):
    """The quoted blocks under each dataset heading of a Required Citations section."""
    span = section(text, "Required Citations")
    assert span is not None, "no Required Citations section"
    part = text[span[0]:span[1]]
    return {match.group(1): quoted_blocks(match.group(2))
            for match in re.finditer(r"^### (.+?)[ \t]*\n(.*?)(?=^### |\Z)", part, re.M | re.S)}


def names_dataset(text, names):
    return any(re.search(rf"(?<![\w-]){re.escape(name)}(?!\w)", text) for name in names)


def uncited(report, citations):
    """Each required citation the report lacks, as 'dataset: citation'."""
    span = section(report, "References")
    body = report if span is None else report[:span[0]] + report[span[1]:]
    references = "" if span is None else flat(report[span[0]:span[1]])
    return [f"{dataset}: {citation}" for dataset, names in NAMES.items()
            if names_dataset(body, names)
            for citation in citations[dataset] if citation not in references]


def test_every_dataset_with_a_required_citation_has_its_names():
    citations = required_citations(read(SOURCES))
    assert set(citations) == set(NAMES), (
        f"headings without names: {sorted(set(citations) - set(NAMES))}; "
        f"names without a heading: {sorted(set(NAMES) - set(citations))}")
    assert all(citations.values()), "a dataset under Required Citations has no quoted citation"


def test_quoted_blocks_are_read_whole_and_apart():
    text = 'Before.\n\n> A. Author. "A title\n> on two lines." 2020.\n\nBetween.\n\n> Second.\n'
    assert quoted_blocks(text) == ['A. Author. "A title on two lines." 2020.', "Second."]


def test_every_dataset_the_report_names_is_cited_word_for_word():
    missing = uncited(read(REPORT), required_citations(read(SOURCES)))
    assert not missing, ("the report names these datasets without their required citation:\n  "
                         + "\n  ".join(missing))