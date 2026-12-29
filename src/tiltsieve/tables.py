"""Results as tables, and switching off the bad tilts in the metadata of Warp."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from tiltsieve.warp import (
    new_xml,
    read_use_tilt,
    set_use_tilt,
    write_file,
)

FOLDER = "tiltsieve"
TILTS, SERIES, EXCLUDE, SWITCHED_OFF = "tilts.csv", "series.csv", "exclude.txt", "switched_off.json"
MIN_TILTS = 3


def write_table(path: Path, rows: list[dict]) -> None:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_file(path, text.getvalue().encode())


def read_bad_tilts(path: Path) -> dict[str, set[str]]:
    """Movies to switch off, by tilt series; the table may have been edited by hand."""
    bad: dict[str, set[str]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            keep = row["keep"].strip().lower()
            if keep not in ("true", "false", ""):
                raise ValueError(f"{path}: keep must be True, False or empty, not {row['keep']!r}")
            bad.setdefault(row["series"], set())
            if keep == "false":
                bad[row["series"]].add(row["movie"])
    return bad


def read_switched_off(processing: Path) -> dict[str, list[str]]:
    path = processing / FOLDER / SWITCHED_OFF
    return json.loads(path.read_text()) if path.is_file() else {}


def switch_off(
    tomostars: list[Path],
    source: Path,
    target: Path,
    bad: dict[str, set[str]],
) -> tuple[int, int, list[str]]:
    """Switch off `bad` tilts in the .xml files of `source`, and write them to `target`.

    Tilts that an earlier call switched off are switched on again if they are not bad any
    more. Those that something else switched off stay off. Returns the number of tilts that
    are off because of this tool, the number of tilt series that have any, and problems.
    """
    record = read_switched_off(target)
    # the files of another folder do not have our earlier changes
    earlier = record if source == target else {}
    problems = []
    for tomostar in tomostars:
        name = tomostar.stem
        if name not in bad:
            continue
        try:
            path = source / f"{name}.xml"
            if path.is_file():
                xml = path.read_bytes()
            else:
                xml = new_xml(tomostar)
            use = read_use_tilt(xml)
            for movie in set(earlier.get(name, [])) & set(use):
                use[movie] = True
            ours = [movie for movie, used in use.items() if used and movie in bad[name]]
            if ours and sum(use.values()) - len(ours) < MIN_TILTS:
                problems.append(f"{name}: hardly any good tilts, so none were switched off")
                ours = []
            for movie in ours:
                use[movie] = False
            new = set_use_tilt(xml, list(use.values()))
            if ours or name in earlier or source != target:
                # noted first, so that an interruption cannot leave a change without a record
                record[name] = ours
                write_file(target / FOLDER / SWITCHED_OFF, json.dumps(record, indent=1).encode())
                write_file(target / f"{name}.xml", new)
        except (OSError, ValueError, SyntaxError) as e:
            problems.append(f"{name}: not changed: {e}")
    return sum(map(len, record.values())), sum(map(bool, record.values())), problems
