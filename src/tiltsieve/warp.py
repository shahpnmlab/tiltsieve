"""Read and edit the files of a Warp project: .settings, .tomostar and tilt-series .xml."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from tiltsieve.series import TiltSeries, check_files, expand, movie_name

USE_TILT = re.compile(rb"(<UseTilt>)(.*?)(</UseTilt>)", re.DOTALL)


@dataclass(frozen=True)
class Settings:
    """What is needed of a WarpTools .settings file, with paths made absolute."""

    data: Path
    processing: Path
    extension: str
    recursive: bool
    voltage_kev: float
    cs_mm: float
    amplitude_contrast: float


def read_settings(path: Path) -> Settings:
    root = ET.parse(path).getroot()

    def value(section: str, name: str, default: str = "") -> str:
        node = root.find(f"{section}/Param[@Name='{name}']")
        return default if node is None else node.get("Value", default)

    data = value("Import", "DataFolder")
    folder = path.resolve().parent
    return Settings(
        data=folder / data,
        processing=folder / (value("Import", "ProcessingFolder") or data),
        extension=value("Import", "Extension", "*.tomostar"),
        recursive=value("Import", "DoRecursiveSearch") == "True",
        voltage_kev=float(value("CTF", "Voltage", "300")),
        cs_mm=float(value("CTF", "Cs", "2.7")),
        amplitude_contrast=float(value("CTF", "Amplitude", "0.07")),
    )


def find_tomostars(settings: Settings, input_data: list[str] | None) -> list[Path]:
    """The tilt series to work on, chosen by the same rules as in WarpTools."""
    if input_data:
        found = expand(input_data)
    elif settings.recursive:
        found = check_files(list(settings.data.rglob(settings.extension)))
    else:
        found = check_files(list(settings.data.glob(settings.extension)))
    wrong = [p.name for p in found if p.suffix.lower() != ".tomostar"]
    if wrong:
        raise ValueError(
            f"{wrong[0]} is not a .tomostar file; use the settings of the tilt series, "
            "not those of the frame series"
        )
    return found


def read_table(path: Path) -> dict[str, list[str]]:
    """The columns of a .tomostar file."""
    columns: list[str] = []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("_"):
            columns.append(line.split()[0])
        elif columns and line and not line.startswith("#"):
            rows.append(line.split())
    required = {"_wrpMovieName", "_wrpAngleTilt", "_wrpDose"}
    if not rows or not required <= set(columns):
        raise ValueError(f"{path.name} has no tilts, or lacks {', '.join(sorted(required))}")
    if any(len(row) != len(columns) for row in rows):
        raise ValueError(f"{path.name} has rows that do not match its {len(columns)} columns")
    table = {c: list(v) for c, v in zip(columns, zip(*rows, strict=True), strict=True)}
    table.setdefault("_wrpAxisAngle", ["0"] * len(rows))
    return table


def read_tomostar(path: Path) -> TiltSeries:
    table = read_table(path)
    movies = table["_wrpMovieName"]

    def averages(kind: str) -> list[Path]:
        # Warp keeps its results next to the .xml file of the movie, where the paths point to
        folders = [path.parent / Path(m.replace("\\", "/")).parent / kind for m in movies]
        return [f / f"{movie_name(m)}.mrc" for f, m in zip(folders, movies, strict=True)]

    return TiltSeries(
        name=path.stem,
        path=path,
        movie_paths=movies,
        angles=[float(v) for v in table["_wrpAngleTilt"]],
        axis_angles=[float(v) for v in table["_wrpAxisAngle"]],
        images=averages("average"),
        half_images=(averages("average/even"), averages("average/odd")),
    )


def new_xml(tomostar: Path) -> bytes:
    """Metadata of a tilt series that Warp has not processed yet."""
    table = read_table(tomostar)
    n = len(table["_wrpMovieName"])
    fields = {
        "Angles": table["_wrpAngleTilt"],
        "Dose": table["_wrpDose"],
        "UseTilt": [True] * n,
        "AxisAngle": table["_wrpAxisAngle"],
        "AxisOffsetX": [0] * n,
        "AxisOffsetY": [0] * n,
        "MoviePath": [escape(p) for p in table["_wrpMovieName"]],
    }
    body = "".join(
        "\t<{0}>{1}</{0}>\n".format(name, "\n".join(map(str, values)))
        for name, values in fields.items()
    )
    text = f'<?xml version="1.0" encoding="utf-8"?>\n<TiltSeries>\n{body}</TiltSeries>\n'
    return text.encode()


def read_use_tilt(xml: bytes) -> dict[str, bool]:
    """Whether Warp uses each tilt, by movie name and in the order of the file."""
    root = ET.fromstring(xml)
    movies = [movie_name(p.strip()) for p in (root.findtext("MoviePath") or "").split("\n")]
    text = root.findtext("UseTilt")
    use = [v.strip() == "True" for v in text.split("\n")] if text else []
    if len(use) != len(movies) or len(set(movies)) != len(movies):
        raise ValueError("UseTilt and MoviePath in the .xml do not match")
    return dict(zip(movies, use, strict=True))


def set_use_tilt(xml: bytes, use: list[bool]) -> bytes:
    """Replace the UseTilt values and leave every other byte as it is."""
    values = "\n".join(map(str, use)).encode()
    new, count = USE_TILT.subn(lambda m: m[1] + values + m[3], xml)
    if count != 1:
        raise ValueError("the .xml does not have exactly one UseTilt element")
    return new


def write_file(path: Path, content: bytes) -> None:
    """Write a file so that it is never seen half written."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    if path.exists():
        temporary.chmod(path.stat().st_mode)
    temporary.replace(path)
