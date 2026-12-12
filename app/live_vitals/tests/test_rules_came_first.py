"""Appendix A of the technical report, held to the repository's history.

Appendix A grades each rule behind a verdict by what git shows about when the rule was written:
the commit that added it, set against the commit its run used, as the run's JSON summary records
it (through docs/commit_map.tsv for runs before the 2026-11-10 rewrite), or against the commit
that added the code that ran it or its results. These tests rebuild the appendix's table from
the rows below and from git, require the report to hold exactly that table, and check each row.
They need the whole history: CI checks out with fetch-depth 0, and a shallow clone fails here
rather than skipping.
"""
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import pytest

REPO = Path(__file__).resolve().parents[3]
REPORT = REPO / "docs" / "technical_report.md"
INDEX = REPO / "docs" / "notebook_index.md"
COMMIT_MAP = REPO / "docs" / "commit_map.tsv"
APPENDIX = "## Appendix A"
HEADER = "| Rule | Committed | Run, code or results | Tree | Strength |"
# The rewrite, told in the same words in the report (section 12) and in the notebook index.
REWRITE = ("On 2026-11-10 the repository's history was rewritten to remove material that should "
           "not have been published. Every older commit hash changed, and `docs/commit_map.tsv` "
           "maps old to new. Each rewritten commit keeps its place, its dates and its files, minus "
           "the removed material; a few commit messages and the spelling of the author's name "
           "were corrected at the same time.")

NOTEBOOKS = "Notebooks/Phase 3 Notebooks/"
NB_29 = NOTEBOOKS + "NB_P3_29_ECG-Fitness_Preprocessing.ipynb"
NB_32 = NOTEBOOKS + "NB_P3_32_App_Level_Battery.ipynb"
NB_37 = NOTEBOOKS + "NB_P3_37_VitalVideos_PRV_Confirmation.ipynb"
NB_38 = NOTEBOOKS + "NB_P3_38_HR_Robustness_Checks.ipynb"
NB_40 = NOTEBOOKS + "NB_P3_40_RR_Confirmation.ipynb"
NB_41 = NOTEBOOKS + "NB_P3_41_RR_App_Path.ipynb"
MODELS = ("hr_physnet_v2", "hr_physnet_v3", "hr_spectral")
# NB_P3_32's battery: three sets, each read by v2, v3 and POS in one run.
BATTERY = tuple(f"Data/{folder}/summary_{model}_{split}.json"
                for folder, split in (("phase3_eval", "split-heldout"),
                                      ("ubfc_phys_eval", "tasks-T1"),
                                      ("vitalvideos_eval", "split-val"))
                for model in MODELS)
ECG_SCRIPT = "app/live_vitals/scripts/check_ecg_fitness.py"
ECG_RUN = tuple(f"Data/ecg_fitness_eval/summary_{model}.json" for model in MODELS)

# The words each kind of evidence earns: how firmly the history shows that the rule came first.
STRENGTH = {
    "run": "committed before its run",
    "code": "committed before the code that ran it",
    "results": "committed before its results",
    "with results": "agreed before its run, committed with its results",
}


class Row(NamedTuple):
    rule: str                # the table's first column
    notebook: str            # the notebook that states the rule
    rule_commit: str
    kind: str                # a key of STRENGTH
    against: str             # the commit the rule is set against
    summaries: tuple = ()    # for a run: its summaries, each recording the commit it ran at
    run_name: str = "run"    # for a run: how the table names it
    code: str = ""           # for code: the file that commit added


ROWS = (
    Row("NB_P3_29, ECG-Fitness", NB_29, "cdc5178", "code", "25e8134", code=ECG_SCRIPT),
    Row("NB_P3_32, v3 against v2", NB_32, "cf2f378", "run", "cf2f378", BATTERY),
    Row("NB_P3_37, pulse-rate variability", NB_37, "d7fc7ee", "run", "ca90937",
        ("Data/vv_hrv_eval/summary_stage2.json",), "stage 2 run"),
    Row("NB_P3_38, below 60 bpm", NB_38, "399fcd2", "run", "017803b",
        ("Data/hr_robustness/summary_low_hr.json",)),
    Row("NB_P3_38, after a browser-grade encode", NB_38, "399fcd2", "run", "c6af5d2",
        ("Data/hr_robustness/summary_reencode.json",)),
    Row("NB_P3_38, at lower frame rates", NB_38, "399fcd2", "run", "fb1b2c3",
        ("Data/hr_robustness/summary_frame_rate.json",)),
    Row("NB_P3_40, breathing rate", NB_40, "e10605a", "run", "53fb6c4",
        ("Data/rr_eval/summary_confirm.json",)),
    Row("NB_P3_41, the app's path against the confirming run", NB_41, "7f08bcf", "with results",
        "7f08bcf"),
    Row("NB_P3_41, the frame below the face box", NB_41, "e01c90e", "with results", "e01c90e"),
    Row("NB_P3_41, accuracy by torso size", NB_41, "e01c90e", "with results", "e01c90e"),
    Row("NB_P3_41, the paced captures", NB_41, "51b2ea0", "results", "462e24f"),
)


class Run(NamedTuple):
    commit: str              # the commit it ran at, translated if it predates the rewrite
    dirty: bool              # whether a tracked file differed from that commit
    changed: frozenset       # the tracked files that did
    day: str                 # the UTC date its summary was written


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


@lru_cache(maxsize=None)
def history():
    """The commits reachable from HEAD: the whole history, or the tests fail."""
    assert git("rev-parse", "--is-shallow-repository").strip() == "false", (
        "a shallow clone: these tests need the whole history (fetch-depth: 0)")
    return frozenset(git("rev-list", "HEAD").split())


@lru_cache(maxsize=None)
def resolve(sha):
    """A commit's full hash; the commit must be in HEAD's history."""
    reachable = history()
    done = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet",
                           f"{sha}^{{commit}}"], capture_output=True, text=True)
    assert done.returncode == 0, f"{sha}: no such commit here"
    commit = done.stdout.strip()
    assert commit in reachable, f"{sha} is not in HEAD's history"
    return commit


@lru_cache(maxsize=None)
def date(sha):
    """A commit's date in its own time zone, as the table writes it."""
    return git("show", "-s", "--format=%cd", "--date=format:%Y-%m-%d", resolve(sha)).strip()


@lru_cache(maxsize=None)
def touched(sha):
    """The paths a commit changes against its first parent."""
    names = git("diff-tree", "--no-commit-id", "--name-only", "-r", "-z", resolve(sha))
    return frozenset(names.split("\0")) - {""}


def comes_before(first, second):
    """True when `first` is `second` or an ancestor of it."""
    return subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor",
                           resolve(first), resolve(second)], capture_output=True).returncode == 0


@lru_cache(maxsize=None)
def commit_map():
    """docs/commit_map.tsv, in its order: each commit from before the rewrite, and the one it
    became."""
    lines = COMMIT_MAP.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
    assert lines[0] == "old\tnew", "the map's header"
    pairs = [tuple(line.split("\t")) for line in lines[1:]]
    assert all(len(pair) == 2 for pair in pairs), "a row without two columns"
    return tuple(pairs)


def recorded(path):
    """A committed summary's run, as its provenance records it."""
    provenance = json.loads((REPO / path).read_text(encoding="utf-8"))["provenance"]
    block = provenance["git"]
    return Run(dict(commit_map()).get(block["commit"], block["commit"]), block["dirty"],
               frozenset(block["changed"]), provenance["written_utc"][:10])


def tree(row):
    """What the table says of the run's working tree."""
    if row.kind != "run":
        return "not recorded"
    return "not clean" if any(recorded(path).dirty for path in row.summaries) else "clean"


def cells(row):
    """The row as the appendix's table writes it."""
    against = {
        "run": f"{row.run_name} at `{row.against}`",
        "code": f"code at `{row.against}`, {date(row.against)}",
        "results": f"results at `{row.against}`, {date(row.against)}",
        "with results": "results in the same commit",
    }[row.kind]
    return [row.rule, f"`{row.rule_commit}`, {date(row.rule_commit)}", against, tree(row),
            STRENGTH[row.kind]]


def words(path):
    """A document's text with every run of whitespace, line breaks included, as one space."""
    return " ".join(path.read_text(encoding="utf-8").split())


def appendix():
    text = REPORT.read_text(encoding="utf-8").replace("\r\n", "\n")
    return text[text.index(APPENDIX):]


def test_the_appendix_holds_exactly_these_rows():
    lines = [line.strip() for line in appendix().splitlines() if line.startswith("|")]
    assert lines[0] == HEADER and set(lines[1].replace("|", "").split()) == {"---"}
    table = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    assert table == [cells(row) for row in ROWS]


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.rule)
def test_each_rule_came_first_as_graded(row):
    assert row.notebook in touched(row.rule_commit), (
        f"{row.rule_commit} does not touch {row.notebook}")
    assert comes_before(row.rule_commit, row.against), (
        f"{row.rule_commit} does not come before {row.against}")
    same = resolve(row.rule_commit) == resolve(row.against)
    if row.kind == "run":
        for path in row.summaries:
            ran = recorded(path).commit
            assert resolve(ran) == resolve(row.against), (
                f"{path} records a run at {ran[:7]}, not {row.against}")
    elif row.kind == "code":
        assert not same, "the rule and the code share a commit"
        added = git("log", "--diff-filter=A", "--format=%H", "--reverse", "--", row.code).split()
        assert added[0] == resolve(row.against), f"{row.code} was first added in {added[0][:7]}"
    else:
        assert same == (row.kind == "with results"), (
            f"{row.kind}: the rule's commit and {row.against} should "
            f"{'be one commit' if row.kind == 'with results' else 'differ'}")
        assert row.notebook in touched(row.against), (
            f"{row.against} does not hold results in {row.notebook}")


def test_the_ecg_fitness_note_matches_the_history():
    """NB_P3_29's note: the notebook unchanged since its rule; a first summary recording no
    commit; the summaries committed now from one later run with files not yet committed,
    committed with those summaries."""
    assert git("log", "--format=%H", "--", NB_29).split() == [resolve("cdc5178")], (
        "NB_P3_29 changed after its rule was committed")
    first = git("log", "--diff-filter=A", "--format=%H", "--reverse", "--", ECG_RUN[0]).split()[0]
    assert "provenance" not in json.loads(git("show", f"{first}:{ECG_RUN[0]}"))
    runs = {recorded(path) for path in ECG_RUN}
    assert len(runs) == 1, "the summaries record different runs"
    run = runs.pop()
    lasts = {git("log", "-1", "--format=%H", "--", path).strip() for path in ECG_RUN}
    assert len(lasts) == 1, "the summaries were last committed apart"
    last = lasts.pop()
    assert run.dirty and run.changed and comes_before(run.commit, last)
    assert run.changed <= touched(last), "a changed file was not committed with the summaries"
    count = {1: "one file", 2: "two files", 3: "three files"}[len(run.changed)]
    note = (f"The benchmark's first summary (`{first[:7]}`, {date(first)}) records no commit. "
            f"Its three summaries now committed come from a run on {run.day} at "
            f"`{resolve(run.commit)[:7]}`, with {count} changed and not yet committed; those "
            f"{count} were committed with the summaries, in `{last[:7]}`.")
    assert note in " ".join(appendix().split())


def test_the_commit_map_maps_onto_this_history():
    """Every rewritten commit is in the history, in the map's order from the root, one line of
    descent; no commit from before the rewrite is back in it."""
    reachable = history()
    pairs = commit_map()
    assert all(len(old) == len(new) == 40 for old, new in pairs)
    old, new = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    assert len(set(old)) == len(old) and len(set(new)) == len(new), "a commit listed twice"
    from_root = git("rev-list", "--reverse", "--first-parent", "HEAD").split()
    assert from_root[:len(new)] == new, "the map's new commits are not the history's first ones"
    assert not set(old) & reachable, "a commit from before the rewrite is in the history"


def test_the_rewrite_is_told_alike():
    for doc in (REPORT, INDEX):
        assert REWRITE in words(doc), f"{doc.name} does not tell the rewrite in these words"