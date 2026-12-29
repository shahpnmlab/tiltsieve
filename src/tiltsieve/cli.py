"""Command line of tiltsieve. Options have the same names and meaning as in WarpTools."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Annotated

import typer

from tiltsieve import __version__, tables
from tiltsieve.series import ImageFolders, TiltSeries, find_mdocs, mdoc_series_name, read_mdoc
from tiltsieve.warp import (
    Settings,
    find_tomostars,
    read_settings,
    read_tomostar,
    read_use_tilt,
    write_file,
)

# with fewer, a few bad tilt series can change what counts as normal
ENOUGH_SERIES = 10
FROM_INPUT = "from the settings or .mdoc files, else 300 kV, 2.7 mm, 0.07"
PLAIN = "Without Warp"


class Check(StrEnum):
    dark = "dark"
    occluded = "occluded"
    contaminated = "contaminated"
    icy = "icy"
    moved = "moved"
    weak = "weak"
    blurred = "blurred"
    ctf = "ctf"
    astigmatic = "astigmatic"


CHECKS = tuple(Check)
# options that take several values after each other, which Typer itself does not offer
LISTS = ("--input_data", "--mdocs", "--device_list", "--ignore")

app = typer.Typer(
    name="tiltsieve",
    help="Find bad tilt images in Warp projects and switch them off.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

SettingsFile = Annotated[
    Path, typer.Option("--settings", help="WarpTools .settings file of the tilt series.")
]
InputData = Annotated[
    list[str] | None,
    typer.Option(
        "--input_data",
        metavar="FILE ...",
        help="Only these tilt series: .tomostar files, patterns, or .txt files listing them.",
        show_default="all in the settings",
    ),
]
InputProcessing = Annotated[
    Path | None,
    typer.Option(
        "--input_processing",
        metavar="DIR",
        help="Folder with the .xml files of the tilt series.",
        show_default="from the settings",
    ),
]
OutputProcessing = Annotated[
    Path | None,
    typer.Option(
        "--output_processing",
        metavar="DIR",
        help="Folder to write to.",
        show_default="same as the input",
    ),
]


@dataclass(frozen=True)
class Project:
    """The options that all commands have."""

    settings_path: Path
    input_data: list[str] | None
    input_processing: Path | None
    output_processing: Path | None

    @cached_property
    def settings(self) -> Settings:
        return read_settings(self.settings_path)

    @property
    def source(self) -> Path:
        return (self.input_processing or self.settings.processing).resolve()

    @property
    def target(self) -> Path:
        return (self.output_processing or self.source).resolve()

    def tomostars(self) -> list[Path]:
        return find_tomostars(self.settings, self.input_data)


def show_version(value: bool) -> None:
    if value:
        typer.echo(f"tiltsieve {__version__}")
        raise typer.Exit()


@app.callback()
def options(
    version: Annotated[
        bool,
        typer.Option("--version", callback=show_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    pass


@app.command("check")
def check_command(
    settings: Annotated[
        Path | None,
        typer.Option(
            "--settings", help="WarpTools .settings file of the tilt series.", show_default=False
        ),
    ] = None,
    input_data: InputData = None,
    input_processing: InputProcessing = None,
    output_processing: OutputProcessing = None,
    apply: Annotated[bool, typer.Option("--apply", help="Also switch off the bad tilts.")] = False,
    ignore: Annotated[
        list[Check] | None,
        typer.Option(
            "--ignore",
            metavar="CHECK ...",
            help=f"Keep tilts that only fail these checks: {', '.join(CHECKS)}.",
            show_default="none",
        ),
    ] = None,
    no_halves: Annotated[
        bool, typer.Option("--no_halves", help="Do not use the averages of even and odd frames.")
    ] = False,
    device_list: Annotated[
        list[int] | None,
        typer.Option("--device_list", metavar="N ...", help="GPUs to use.", show_default="all"),
    ] = None,
    perdevice: Annotated[
        int, typer.Option("--perdevice", min=1, help="Tilt series per GPU at a time.")
    ] = 1,
    angpix: Annotated[
        float | None,
        typer.Option("--angpix", help="Pixel size in Å.", show_default="from the images"),
    ] = None,
    voltage: Annotated[
        float | None, typer.Option("--voltage", help="In kV.", show_default=FROM_INPUT)
    ] = None,
    cs: Annotated[
        float | None, typer.Option("--cs", help="In mm.", show_default=FROM_INPUT)
    ] = None,
    amplitude: Annotated[
        float | None,
        typer.Option("--amplitude", help="Contrast.", show_default=FROM_INPUT),
    ] = None,
    mdocs: Annotated[
        list[str] | None,
        typer.Option(
            "--mdocs",
            metavar="FILE ...",
            help="SerialEM .mdoc files of the tilt series, or folders with them.",
            show_default=False,
            rich_help_panel=PLAIN,
        ),
    ] = None,
    images: Annotated[
        Path | None,
        typer.Option(
            "--images",
            metavar="DIR",
            help="Folder with a motion-corrected image for each movie, movie_name.mrc.",
            show_default=False,
            rich_help_panel=PLAIN,
        ),
    ] = None,
    suffix: Annotated[
        str,
        typer.Option(
            "--suffix",
            metavar="TEXT",
            help="What comes after the movie name, such as _MC in movie_name_MC.mrc.",
            show_default=False,
            rich_help_panel=PLAIN,
        ),
    ] = "",
    even: Annotated[
        Path | None,
        typer.Option(
            "--even",
            metavar="DIR",
            help="Folder with averages of the even frames.",
            show_default="movie_name_EVN.mrc or even/ in the images folder",
            rich_help_panel=PLAIN,
        ),
    ] = None,
    odd: Annotated[
        Path | None,
        typer.Option(
            "--odd",
            metavar="DIR",
            help="Folder with averages of the odd frames.",
            show_default="movie_name_ODD.mrc or odd/ in the images folder",
            rich_help_panel=PLAIN,
        ),
    ] = None,
    tilt_axis: Annotated[
        float | None,
        typer.Option(
            "--tilt_axis",
            help="Tilt axis angle in degrees.",
            show_default="from the .mdoc files",
            rich_help_panel=PLAIN,
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option(
            "--output", metavar="DIR", help="Folder for the results.", rich_help_panel=PLAIN
        ),
    ] = Path("tiltsieve"),
) -> None:
    """Find bad tilts and list them; changes nothing in Warp unless --apply is given.

    Takes either a Warp project (--settings), or plain images (--mdocs and --images).
    """
    if (settings is None) == (mdocs is None):
        raise typer.BadParameter("give either --settings, or --mdocs and --images")
    devices = choose_devices(device_list, perdevice)
    options = CheckOptions(set(ignore or []), not no_halves, angpix, voltage, cs, amplitude)
    if settings is None:
        if images is None:
            raise typer.BadParameter("--mdocs needs --images")
        if apply or input_data or input_processing or output_processing:
            raise typer.BadParameter(
                "--apply, --input_data, --input_processing and --output_processing are only for "
                "Warp projects (--settings)"
            )
        folders = ImageFolders(images, even or images / "even", odd or images / "odd", suffix)
        found, errors = read_all(
            find_mdocs(mdocs), mdoc_series_name, lambda path: read_mdoc(path, folders, tilt_axis)
        )
        raise typer.Exit(check(found, errors, output.resolve(), devices, options))

    if images is not None:
        raise typer.BadParameter("--images is for --mdocs; Warp knows where its images are")
    project = Project(settings, input_data, input_processing, output_processing)
    warp = project.settings
    options = replace(
        options,
        voltage=warp.voltage_kev if voltage is None else voltage,
        cs=warp.cs_mm if cs is None else cs,
        amplitude=warp.amplitude_contrast if amplitude is None else amplitude,
    )
    found, errors = read_all(
        project.tomostars(), lambda path: path.stem, lambda path: (read_tomostar(path), None)
    )
    code = check(found, errors, project.target / tables.FOLDER, devices, options, project.source)
    if apply and code != 2:
        code = max(code, apply_calls(project))
    raise typer.Exit(code)


@app.command("apply")
def apply_command(
    settings: SettingsFile,
    input_data: InputData = None,
    input_processing: InputProcessing = None,
    output_processing: OutputProcessing = None,
) -> None:
    """Switch off the tilts with keep = False in tilts.csv."""
    raise typer.Exit(
        apply_calls(Project(settings, input_data, input_processing, output_processing))
    )


@app.command("undo")
def undo_command(
    settings: SettingsFile,
    input_data: InputData = None,
    input_processing: InputProcessing = None,
    output_processing: OutputProcessing = None,
) -> None:
    """Switch on again what tiltsieve switched off."""
    raise typer.Exit(undo(Project(settings, input_data, input_processing, output_processing)))


def choose_devices(device_list: list[int] | None, per_device: int) -> list[str]:
    import torch

    count = torch.cuda.device_count()
    if wrong := [i for i in device_list or [] if not 0 <= i < count]:
        raise ValueError(f"there is no GPU {wrong[0]}; PyTorch finds {count}")
    names = [f"cuda:{i}" for i in device_list or range(count)]
    if not names:
        print("No GPU found, using the CPU, which is much slower", flush=True)
    return (names or ["cpu"]) * per_device


@dataclass(frozen=True)
class CheckOptions:
    ignore: set[str]
    use_halves: bool
    pixel_spacing: float | None
    voltage: float | None
    cs: float | None
    amplitude: float | None


def read_all(
    paths: list[Path],
    get_name: Callable[[Path], str],
    read: Callable[[Path], tuple[TiltSeries, float | None]],
) -> tuple[list[tuple[TiltSeries, float | None]], dict[str, str]]:
    """Tilt series with their voltage if known, and errors by name of the tilt series."""
    if not paths:
        raise ValueError("no tilt series found")
    found, errors = [], {}
    for path in paths:
        try:
            found.append(read(path))
        except (OSError, ValueError) as e:
            errors[get_name(path)] = str(e)
            print(f"{get_name(path)} failed: {e}", file=sys.stderr, flush=True)
    return found, errors


def first(*values: float | None) -> float:
    return next(value for value in values if value is not None)


def check(
    found: list[tuple[TiltSeries, float | None]],
    errors: dict[str, str],
    results: Path,
    devices: list[str],
    options: CheckOptions,
    xml_folder: Path | None = None,
) -> int:
    """Measure the tilt series and write the tables to `results`; returns the exit code."""
    from tiltsieve import measure

    (results / "measurements").mkdir(parents=True, exist_ok=True)
    jobs = [
        measure.Job(
            series,
            measure.Optics(
                voltage_kev=first(options.voltage, voltage, 300.0),
                spherical_aberration_mm=first(options.cs, 2.7),
                amplitude_contrast_fraction=first(options.amplitude, 0.07),
            ),
            options.use_halves,
            options.pixel_spacing,
            results / "measurements" / f"{series.name}.json",
        )
        for series, voltage in found
    ]
    print(f"{len(jobs)} tilt series, {len(set(devices))} device(s)", flush=True)
    start = time.monotonic()
    for done, (job, error) in enumerate(measure.run(jobs, devices), 1):
        if error:
            errors[job.series.name] = error
            print(f"{job.series.name} failed: {error}", file=sys.stderr, flush=True)
        left = (time.monotonic() - start) / done * (len(jobs) - done)
        clock = f"{int(left // 3600):02d}:{int(left // 60 % 60):02d}:{int(left % 60):02d}"
        print(f"{done}/{len(jobs)}, {clock} remaining", flush=True)

    measured = [job for job in jobs if job.series.name not in errors]
    if measured:
        report(measured, xml_folder, results, options.ignore, errors)
    print(f"Finished: {len(measured)} processed, {len(errors)} failed")
    if not measured:
        return 2
    return 1 if errors else 0


def report(
    jobs: list, xml_folder: Path | None, results: Path, ignore: set[str], errors: dict
) -> None:
    """Compare the measurements with each other and write the tables."""
    from torch_tilt_selection import check_tilts, fit_reference

    from tiltsieve.measure import load

    loaded = [load(job.result) for job in jobs]
    reference = fit_reference([measurements for _, measurements in loaded])
    tilt_rows, series_rows, exclude, no_halves = [], [], [], 0
    for job, (movies, measurements) in zip(jobs, loaded, strict=True):
        series = job.series
        checks = check_tilts(measurements, reference)
        for name in ignore:
            getattr(checks, name).zero_()
        no_halves += bool(measurements.half_correlation.isnan().all())
        try:
            xml = xml_folder / f"{series.name}.xml" if xml_folder else None
            use = read_use_tilt(xml.read_bytes()) if xml else {}
        except (OSError, ValueError, SyntaxError):
            use = {}
        order = sorted(range(len(series.movies)), key=series.angles.__getitem__)
        for i in order:
            movie = series.movies[i]
            row = {
                "series": series.name,
                "movie": movie,
                "tilt_angle": series.angles[i],
            }
            if xml_folder:
                row["used_by_warp"] = use.get(movie, True)
            if movie in movies:
                k = movies.index(movie)
                row |= {
                    "keep": bool(checks.keep[k]),
                    "failed": " ".join(checks.failed[k]),
                    "severity": round(float(checks.severity[k]), 2),
                }
                row |= {name: round(float(getattr(checks, name)[k]), 2) for name in CHECKS}
            else:
                row |= {"keep": "", "failed": "no image", "severity": ""}
                row |= dict.fromkeys(CHECKS, "")
            tilt_rows.append(row)
        bad = int((~checks.keep).sum())
        series_rows.append(
            {
                "series": series.name,
                "tilts": len(series.movies),
                "bad": bad,
                "verdict": checks.verdict,
                "error": "",
            }
        )
        if checks.verdict == "exclude":
            exclude.append(str(series.path))
    for name, error in errors.items():
        series_rows.append({"series": name, "tilts": "", "bad": "", "verdict": "", "error": error})

    tables.write_table(results / tables.TILTS, tilt_rows)
    tables.write_table(results / tables.SERIES, series_rows)
    write_file(results / tables.EXCLUDE, "".join(f"{p}\n" for p in exclude).encode())
    bad = [row for row in tilt_rows if row["keep"] is False]
    print(f"{len(bad)} of {len(tilt_rows)} tilts are bad")
    for name in CHECKS:
        if count := sum(name in row["failed"].split() for row in bad):
            print(f"  {name:<13}{count:>6}")
    if exclude:
        print(f"{len(exclude)} tilt series are mostly bad, see {results / tables.EXCLUDE}")
    if no_halves:
        print(
            f"{no_halves} tilt series were not checked for blur and loss of signal, because "
            "there are no averages of even and odd frames"
        )
    if len(jobs) < ENOUGH_SERIES:
        print(
            f"Warning: how much signal to expect was learned from only {len(jobs)} tilt series, so "
            "the calls are less reliable; check a whole session at once if you can"
        )
    print(f"Tables are in {results}", flush=True)


def apply_calls(project: Project) -> int:
    table = project.target / tables.FOLDER / tables.TILTS
    if not table.is_file():
        raise ValueError(f"{table} not found, run `tiltsieve check` first")
    return switch_off(project, project.source, tables.read_bad_tilts(table))


def undo(project: Project) -> int:
    # the files that were changed are those in the output folder
    nothing = {name: set() for name in tables.read_switched_off(project.target)}
    return switch_off(project, project.target, nothing)


def switch_off(project: Project, source: Path, bad: dict[str, set[str]]) -> int:
    tilts, series, problems = tables.switch_off(project.tomostars(), source, project.target, bad)
    print(f"{tilts} tilts in {series} tilt series are now switched off by tiltsieve", flush=True)
    for problem in problems:
        print(problem, file=sys.stderr, flush=True)
    return 1 if any("not changed" in p for p in problems) else 0


def repeat_list_options(args: list[str]) -> list[str]:
    """Turn `--device_list 0 1`, as in WarpTools, into `--device_list 0 --device_list 1`."""
    result: list[str] = []
    option = None
    for arg in args:
        if arg.startswith("--"):
            option = arg if arg in LISTS else None
            if option is None:
                result.append(arg)
        elif option:
            result += [option, arg]
        else:
            result.append(arg)
    return result


def main(argv: list[str] | None = None) -> int:
    args = repeat_list_options(sys.argv[1:] if argv is None else argv)
    try:
        app(args, prog_name="tiltsieve")
    except SystemExit as e:  # how Typer ends
        return e.code or 0
    except (OSError, ValueError, SyntaxError) as e:
        print(f"tiltsieve: {e}", file=sys.stderr)
        return 2
    return 0
