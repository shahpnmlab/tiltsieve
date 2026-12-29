"""A tilt series, and reading one from a SerialEM .mdoc file and plain images."""

from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


@dataclass(frozen=True)
class TiltSeries:
    name: str
    path: Path  # .tomostar or .mdoc file
    movie_paths: list[str]
    angles: list[float]
    axis_angles: list[float]
    images: list[Path]  # motion-corrected averages
    half_images: tuple[list[Path], list[Path]]  # averages of the even and odd frames

    @property
    def movies(self) -> list[str]:
        return [movie_name(p) for p in self.movie_paths]


def movie_name(path: str) -> str:
    """Name of a movie without folder and extension, which is how Warp names its results."""
    return PureWindowsPath(path).stem  # splits at both kinds of slashes


def expand(patterns: list[str]) -> list[Path]:
    """Files from paths, patterns, and .txt files that list paths."""
    found = []
    for pattern in patterns:
        if pattern.lower().endswith(".txt"):
            lines = Path(pattern).read_text().splitlines()
            found += [Path(line.strip()) for line in lines if line.strip()]
        elif any(c in pattern for c in "*?"):
            found += [Path(p) for p in glob.glob(pattern)]
        else:
            found.append(Path(pattern))
    return check_files(found)


def check_files(found: list[Path]) -> list[Path]:
    """The files sorted, after checking that they exist and have different names."""
    found = sorted({p.absolute() for p in found if not p.name.startswith(".")})
    missing = [str(p) for p in found if not p.is_file()]
    if missing:
        raise ValueError(f"file not found: {missing[0]}")
    if len({p.stem for p in found}) < len(found):
        raise ValueError("some tilt series have the same file name")
    return found


def find_mdocs(patterns: list[str]) -> list[Path]:
    """The .mdoc files of tilt series; a folder stands for all those in it."""
    found = []
    for pattern in patterns:
        folder = Path(pattern)
        found += sorted(folder.glob("*.mdoc")) if folder.is_dir() else expand([pattern])
    return check_files(found)


def mdoc_series_name(path: Path) -> str:
    return re.sub(r"(\.(mrc|st|tif|tiff|eer))?\.mdoc$", "", path.name, flags=re.IGNORECASE)


@dataclass(frozen=True)
class ImageFolders:
    """Where the image of the movie `name.eer` is: `folder/name<suffix>.mrc`."""

    images: Path
    even: Path
    odd: Path
    suffix: str = ""

    def files(self, movies: list[str]) -> tuple[list[Path], tuple[list[Path], list[Path]]]:
        images = [self.images / f"{m}{self.suffix}.mrc" for m in movies]
        # MotionCor and RELION write the halves next to the average, others to a folder of each
        halves = []
        for folder, tag in ((self.even, "_EVN"), (self.odd, "_ODD")):
            tagged = [self.images / f"{m}{tag}.mrc" for m in movies]
            own = [folder / f"{m}.mrc" for m in movies]
            halves.append([t if t.is_file() else o for t, o in zip(tagged, own, strict=True)])
        return images, (halves[0], halves[1])


def read_mdoc(
    path: Path, folders: ImageFolders, tilt_axis: float | None
) -> tuple[TiltSeries, float | None]:
    """The tilt series of an .mdoc file, and the voltage in kV if the file has it."""
    header: dict[str, str] = {}
    sections: list[dict[str, str]] = []
    axis = tilt_axis
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("[ZValue"):
            sections.append({})
        elif axis is None and (match := re.search(r"Tilt axis angle\s*=\s*([-+.\d]+)", line)):
            axis = float(match[1])
        elif "=" in line and not line.startswith("["):
            key, value = (part.strip() for part in line.split("=", 1))
            (sections[-1] if sections else header)[key] = value
    # a tilt that was taken again can be listed twice, and the last one counts
    tilts = {
        movie_name(section["SubFramePath"]): section
        for section in sections
        if "SubFramePath" in section and "TiltAngle" in section
    }
    if not tilts:
        raise ValueError(f"{path.name} has no tilts with a TiltAngle and a SubFramePath")
    if axis is None:
        raise ValueError(f"{path.name} has no tilt axis angle, so give --tilt_axis")
    images, halves = folders.files(list(tilts))
    series = TiltSeries(
        name=mdoc_series_name(path),
        path=path,
        movie_paths=[section["SubFramePath"] for section in tilts.values()],
        angles=[float(section["TiltAngle"]) for section in tilts.values()],
        axis_angles=[axis] * len(tilts),
        images=images,
        half_images=halves,
    )
    return series, float(header["Voltage"]) if "Voltage" in header else None
