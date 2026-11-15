"""Every figure in the scanned parts of the project's documents, held to its source.

The registry is claims.py, with the technical report's claims in claims_report.py. These tests
read committed files only - documents, JSON summaries, notebooks, CSVs and the app's own code -
so they need no dataset and run anywhere.
"""
import csv
import importlib
import json
import re
from functools import lru_cache
from pathlib import Path

import pytest

from app.live_vitals.tests import claims as registry
from app.live_vitals.tests import claims_report as report

REPO = Path(__file__).resolve().parents[3]
# A figure as written: a sign only where it cannot be a hyphen inside a range or a name, the
# second number of a range such as 6-14% kept, thousands separators allowed, a percent sign kept.
FIGURE = re.compile(r"(?<![\w.−+])(?<![A-Za-z_]-)[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
                    r"(?!\w)(?!\.\d)")
COUNT = re.compile(r"(?<![\w/.])(\d+)(?: of (?:the )?|/)(\d+)(?![\w/]|\.\d)")


def plain(quote):
    """A quote as the document has it: without the braces that mark its figures."""
    return quote.replace("{", "").replace("}", "")


@lru_cache(maxsize=None)
def document(doc):
    return (REPO / doc).read_text(encoding="utf-8").replace("\r\n", "\n")


def located(item):
    """The quote's offset in its document, or None unless it occurs exactly once."""
    text, quote = document(item.doc), plain(item.quote)
    return text.index(quote) if text.count(quote) == 1 else None


def where(item):
    """The quote's offset in its document; the quote must occur exactly once."""
    count = document(item.doc).count(plain(item.quote))
    assert count == 1, f"{item.doc}: the quote occurs {count} times: {plain(item.quote)!r}"
    return located(item)


def braced(quote):
    """The marked figures of a quote, as (offset in the plain quote, figure as written)."""
    figures, removed = [], 0
    for match in re.finditer(r"\{([^{}]*)\}", quote):
        figures.append((match.start() - removed, match.group(1)))
        removed += 2
    return figures


def shown(figure):
    """A written figure as (value, decimals): '−0.78' -> (-0.78, 2), '96%' -> (96.0, 0)."""
    number = figure.rstrip("%").replace(",", "").replace("−", "-").lstrip("+")
    return float(number), (len(number.split(".")[1]) if "." in number else 0)


@lru_cache(maxsize=None)
def notebook_text(name):
    """Everything a committed notebook printed, cell after cell."""
    matches = [p for p in (REPO / "Notebooks").rglob(name) if ".ipynb_checkpoints" not in p.parts]
    assert len(matches) == 1, f"{name}: {len(matches)} notebooks have that name"
    cells = json.loads(matches[0].read_text(encoding="utf-8"))["cells"]
    texts = []
    for cell in cells:
        for output in cell.get("outputs", []):
            text = output.get("text") or output.get("data", {}).get("text/plain", "")
            texts.append("".join(text))
    return "\n".join(texts)


@lru_cache(maxsize=None)
def json_file(path):
    return json.loads((REPO / path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def csv_rows(path):
    with open(REPO / path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def value(source):
    """A source's value, scaled; None for a figure the document defines rather than measures."""
    kind, args = source.kind, source.args
    if kind == "defined":
        return None
    if kind == "summary":
        node = json_file(args[0])
        for key in args[1:]:
            node = node[key]
        result = float(node)
    elif kind == "printed":
        name, pattern, group = args
        found = [match.group(group) for match in re.finditer(pattern, notebook_text(name))]
        assert len(found) == 1, f"{name}: {pattern!r} matches {len(found)} times"
        result = float(found[0])
    elif kind == "constant":
        module, name, *keys = args
        node = getattr(importlib.import_module(module), name)
        for key in keys:
            node = node[key]
        result = float(node)
    elif kind == "counted":
        path, where_, distinct = args
        rows = [r for r in csv_rows(path)
                if all(r[c] in (v if isinstance(v, tuple) else (v,)) for c, v in where_)]
        if distinct is None:
            result = float(len(rows))
        else:
            columns = distinct if isinstance(distinct, tuple) else (distinct,)
            result = float(len({tuple(r[c] for c in columns) for r in rows}))
    elif kind == "computed":
        result = float(args[0](REPO))
    elif kind == "derived":
        function, *sources = args
        result = float(function(*(value(s) for s in sources)))
    else:
        raise ValueError(f"unknown source kind {kind!r}")
    return result * source.scale


def agrees(figure, actual):
    """A written figure agrees with its source when it is a correct rounding of it; a value
    exactly halfway between two written ones may be rounded either way."""
    written, decimals = shown(figure)
    return abs(actual - written) <= 0.5 * 10 ** -decimals + 1e-9 * max(1.0, abs(written))


CLAIMS = registry.CLAIMS + report.CLAIMS
EXEMPT = registry.EXEMPT + report.EXEMPT


@pytest.mark.parametrize("item", CLAIMS, ids=lambda c: f"{c.doc}:{plain(c.quote)[:50]}")
def test_each_figure_agrees_with_its_source(item):
    figures = braced(item.quote)
    assert len(figures) == len(item.sources), (
        f"{len(figures)} figures marked, {len(item.sources)} sources given")
    where(item)
    wrong = [(figure, value(source)) for (_, figure), source in zip(figures, item.sources)
             if value(source) is not None and not agrees(figure, value(source))]
    assert not wrong, "written against source: " + "; ".join(f"{f} vs {v:g}" for f, v in wrong)


def required(text):
    """The spans that must be accounted for: decimals, percentages, and both numbers of a count
    written as 'N of M' or 'N/M'."""
    spans = set()
    for match in FIGURE.finditer(text):
        token = match.group()
        if "." in token or token.endswith("%"):
            spans.add(match.span())
    for match in COUNT.finditer(text):
        spans.add(match.span(1))
        spans.add(match.span(2))
    return spans


def covered(doc):
    """The spans the registry accounts for in a document: marked figures and exempt stretches.
    A quote the document no longer holds accounts for nothing; its own test reports it."""
    marked, exempt = set(), []
    for item in CLAIMS:
        start = located(item) if item.doc == doc else None
        if start is not None:
            for offset, figure in braced(item.quote):
                marked.add((start + offset, start + offset + len(figure)))
    for item in EXEMPT:
        start = located(item) if item.doc == doc else None
        if start is not None:
            exempt.append((start, start + len(plain(item.quote))))
    return marked, exempt


def scanned(doc, first, after):
    """The stretch of a document the scan reads: from heading `first` to heading `after`."""
    text = document(doc)
    start = text.index(first) if first else 0
    end = text.index(after, start) if after else len(text)
    return start, end


@pytest.mark.parametrize("doc, first, after", registry.SCANNED,
                         ids=lambda x: x if isinstance(x, str) else "")
def test_every_figure_is_claimed_or_exempt(doc, first, after):
    text = document(doc)
    start, end = scanned(doc, first, after)
    marked, exempt = covered(doc)
    missing = []
    for span in sorted(required(text)):
        if not start <= span[0] < end or span in marked:
            continue
        if any(a <= span[0] and span[1] <= b for a, b in exempt):
            continue
        line = text.count("\n", 0, span[0]) + 1
        missing.append(f"line {line}: {text[span[0]:span[1]]}")
    assert not missing, f"{len(missing)} figures without a source:\n  " + "\n  ".join(missing)


def test_every_exemption_says_why():
    for item in EXEMPT:
        where(item)
        assert len(item.reason) > 10, f"{item.doc}: {plain(item.quote)!r} needs a reason"