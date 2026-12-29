import csv

import mrcfile
import numpy as np
import pytest

from tiltsieve import cli, tables
from tiltsieve.series import find_mdocs, movie_name
from tiltsieve.warp import (
    new_xml,
    read_settings,
    read_tomostar,
    read_use_tilt,
    set_use_tilt,
)

N = 9
SETTINGS = """<?xml version="1.0" encoding="utf-8"?>
<Settings>
  <Import>
    <Param Name="DataFolder" Value="{data}" />
    <Param Name="ProcessingFolder" Value="{processing}" />
    <Param Name="Extension" Value="*.tomostar" />
  </Import>
  <CTF><Param Name="Voltage" Value="200" /><Param Name="Amplitude" Value="0.1" /></CTF>
</Settings>"""


@pytest.fixture
def project(tmp_path):
    for folder in ("tomostar", "tiltseries", "frameseries/average"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "ts.settings").write_text(
        SETTINGS.format(data="tomostar/", processing="tiltseries/")
    )
    for name in ("a", "b"):
        rows = "".join(
            f"  ../frameseries/{name}_{i}_{3.0 * i}.eer {3 * i - 12} 85.0 {3.1 * i}\n"
            for i in range(N)
        )
        (tmp_path / f"tomostar/{name}.tomostar").write_text(
            "\ndata_\n\nloop_\n_wrpMovieName #1\n_wrpAngleTilt #2\n_wrpAxisAngle #3\n"
            f"_wrpDose #4\n{rows}\n"
        )
    return tmp_path


def write_calls(project, bad, folder="tiltseries"):
    results = project / folder / tables.FOLDER
    results.mkdir(parents=True, exist_ok=True)
    rows = [
        {"series": s, "movie": f"{s}_{i}_{3.0 * i}", "keep": (s, i) not in bad}
        for s in ("a", "b")
        for i in range(N)
    ]
    tables.write_table(results / tables.TILTS, rows)


def off(project, name, folder="tiltseries"):
    use = read_use_tilt((project / folder / f"{name}.xml").read_bytes())
    return [i for i, used in enumerate(use.values()) if not used]


def run(project, command, *options):
    return cli.main([command, "--settings", str(project / "ts.settings"), *map(str, options)])


def test_read_project(project):
    settings = read_settings(project / "ts.settings")
    assert settings.data == project / "tomostar"
    assert (settings.voltage_kev, settings.cs_mm, settings.amplitude_contrast) == (200, 2.7, 0.1)
    series = read_tomostar(project / "tomostar/a.tomostar")
    assert series.angles[0] == -12
    expected = project / "frameseries/average/even/a_1_3.0.mrc"
    assert series.half_images[0][1].resolve() == expected


def test_movie_name():
    assert movie_name("../frames/x_001_-60.0.eer") == "x_001_-60.0"
    assert movie_name(r"..\frames\x_001_-60.0.eer") == "x_001_-60.0"


def test_edit_keeps_other_bytes(project):
    xml = b"\xef\xbb\xbf" + new_xml(project / "tomostar/a.tomostar")
    xml = xml.replace(b"</TiltSeries>", b'<New Value="1.50"/>\r\n</TiltSeries>')
    use = list(read_use_tilt(xml).values())
    assert set_use_tilt(xml, use) == xml
    changed = set_use_tilt(xml, [False] + use[1:])
    assert changed == xml.replace(b"<UseTilt>True", b"<UseTilt>False")


def test_apply_and_undo(project):
    write_calls(project, {("a", 0), ("a", 4)})
    assert run(project, "apply") == 0
    assert (off(project, "a"), (project / "tiltseries/b.xml").exists()) == ([0, 4], False)

    # something else switches off a tilt, and the calls change
    path = project / "tiltseries/a.xml"
    use = list(read_use_tilt(path.read_bytes()).values())
    use[8] = False
    path.write_bytes(set_use_tilt(path.read_bytes(), use))
    write_calls(project, {("a", 4), ("a", 5), ("a", 8)})
    assert run(project, "apply") == 0
    assert off(project, "a") == [4, 5, 8]
    assert run(project, "undo") == 0
    assert off(project, "a") == [8]


def test_separate_output(project):
    write_calls(project, {("a", 1)})
    assert run(project, "apply") == 0
    before = (project / "tiltseries/a.xml").read_bytes()
    write_calls(project, {("b", 2)}, "job")
    options = ("--input_processing", project / "tiltseries", "--output_processing")
    assert run(project, "apply", *options, project / "job") == 0
    assert (project / "tiltseries/a.xml").read_bytes() == before
    # what is off in the input stays off
    assert (off(project, "a", "job"), off(project, "b", "job")) == ([1], [2])


def test_few_good_tilts_are_left_alone(project, capsys):
    write_calls(project, {("a", i) for i in range(N - 2)})
    assert run(project, "apply") == 0
    assert "none were switched off" in capsys.readouterr().err
    assert not (project / "tiltseries/a.xml").exists()


def test_only_some_series(project):
    write_calls(project, {("a", 1), ("b", 1)})
    assert run(project, "apply", "--input_data", project / "tomostar/b*.tomostar") == 0
    assert not (project / "tiltseries/a.xml").exists()
    assert off(project, "b") == [1]


def test_wrong_input(project, capsys):
    assert run(project, "apply") == 2
    assert "run `tiltsieve check` first" in capsys.readouterr().err
    assert run(project, "check", "--input_data", project / "nothing.tomostar") == 2


def write_images(folder, name):
    rng = np.random.default_rng(0)
    folder.mkdir(exist_ok=True)
    for i in range(N):
        image = rng.poisson(5 if i == 6 else 20, (512, 512)).astype(np.float16)
        path = folder / f"{name}_{i}_{3.0 * i}.mrc"
        mrcfile.write(path, image, voxel_size=5.0)
    return path, image


# there is no CTF or specimen in these images
IGNORE = ["--ignore", *(name for name in cli.CHECKS if name != "dark")]


def test_check(project, monkeypatch):
    """Measure images with one that is much too dark, and one tilt series without images."""
    monkeypatch.setattr("tiltsieve.cli.choose_devices", lambda *_: ["cpu"])
    path, image = write_images(project / "frameseries/average", "a")
    assert run(project, "check", "--apply", *IGNORE) == 1  # b failed
    results = project / "tiltseries/tiltsieve"
    with (results / "tilts.csv").open() as f:
        rows = {row["movie"]: row for row in csv.DictReader(f)}
    assert len(rows) == N
    assert [m for m, row in rows.items() if row["keep"] == "False"] == ["a_6_18.0"]
    assert rows["a_6_18.0"]["failed"] == "dark"
    assert off(project, "a") == [6]
    assert not (project / "tiltseries/b.xml").exists()

    # measurements are reused until an average changes
    file = results / "measurements/a.json"
    first = file.stat().st_mtime_ns
    run(project, "check")
    assert file.stat().st_mtime_ns == first
    mrcfile.write(path, image + 1, voxel_size=5.0, overwrite=True)
    run(project, "check")
    assert file.stat().st_mtime_ns > first


def test_lists_as_in_warptools():
    args = ["check", "--device_list", "0", "1", "--apply", "--ignore", "icy", "--cs", "2.7"]
    assert cli.repeat_list_options(args) == [
        *["check", "--device_list", "0", "--device_list", "1", "--apply", "--ignore", "icy"],
        *["--cs", "2.7"],
    ]


def test_wrong_options(project, capsys):
    assert run(project, "check", "--ignore", "colour") == 2
    assert "colour" in capsys.readouterr().err
    assert cli.main(["--version"]) == 0


def test_check_without_warp(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("tiltsieve.cli.choose_devices", lambda *_: ["cpu"])
    write_images(tmp_path / "images", "a")
    (tmp_path / "mdocs").mkdir()
    tilts = "".join(
        f"[ZValue = {i}]\nTiltAngle = {3 * i - 12}\n"
        f"SubFramePath = X:\\data\\a_{i}_{3.0 * i}.eer\n\n"
        for i in range(N)
    )
    mdoc = tmp_path / "mdocs/a.mrc.mdoc"
    mdoc.write_text(f"Voltage = 200\n\n{tilts}")
    options = ["--mdocs", str(tmp_path / "mdocs"), "--images", str(tmp_path / "images")]
    options += ["--output", str(tmp_path / "out"), *IGNORE]
    assert cli.main(["check", *options]) == 2
    assert "--tilt_axis" in capsys.readouterr().err

    mdoc.write_text(f"Voltage = 200\n\n[T =   Tilt axis angle = 84.7, binning = 1]\n\n{tilts}")
    assert cli.main(["check", *options]) == 0
    with (tmp_path / "out/tilts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["series"], r["movie"]) for r in rows if r["keep"] == "False"] == [("a", "a_6_18.0")]
    assert cli.main(["check", *options, "--apply"]) == 2
    assert cli.main(["check"]) == 2


def test_find_mdocs(tmp_path):
    for name in ("b.mdoc", "a.mrc.mdoc", "notes.md"):
        (tmp_path / name).touch()
    assert [p.name for p in find_mdocs([str(tmp_path)])] == ["a.mrc.mdoc", "b.mdoc"]
