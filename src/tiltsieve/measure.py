"""Measure tilt series on one or more GPUs, and keep the measurements to not repeat them."""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tiltsieve.series import TiltSeries
from tiltsieve.warp import write_file

if TYPE_CHECKING:
    from torch_tilt_selection import TiltMeasurements

COMPLEX = ("half_correlation_harmonic", "astigmatism")
READ_THREADS = 8


@dataclass(frozen=True)
class Optics:
    voltage_kev: float
    spherical_aberration_mm: float
    amplitude_contrast_fraction: float


@dataclass(frozen=True)
class Job:
    series: TiltSeries
    optics: Optics
    use_halves: bool
    pixel_spacing: float | None  # from the images if None
    result: Path  # .json file for the measurements


def inputs(job: Job) -> tuple[list[int], bool, dict]:
    """Tilts that have an average, if all of those have half averages, and a fingerprint.

    The fingerprint changes if the averages or settings do, so old results are not reused.
    """
    from importlib.metadata import version

    files = job.series.images
    found = [i for i, f in enumerate(files) if f.is_file()]
    use_halves = job.use_halves and all(
        half[i].is_file() for half in job.series.half_images for i in found
    )
    used = [files, *job.series.half_images] if use_halves else [files]
    fingerprint = {
        "version": version("torch-tilt-selection"),
        "optics": vars(job.optics),
        "pixel_spacing": job.pixel_spacing,
        "tilts": [
            [
                job.series.movies[i],
                job.series.angles[i],
                job.series.axis_angles[i],
                *([f[i].stat().st_size, f[i].stat().st_mtime_ns] for f in used),
            ]
            for i in found
        ],
    }
    return found, use_halves, json.loads(json.dumps(fingerprint))


def load(path: Path, fingerprint: dict | None = None) -> tuple[list[str], TiltMeasurements] | None:
    """Movie names and measurements from a file, or None if it is missing or outdated."""
    import torch
    from torch_tilt_selection import TiltMeasurements

    try:
        content = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if fingerprint is not None and content["fingerprint"] != fingerprint:
        return None
    fields = {}
    for name, values in content["measurements"].items():
        if name == "pretilt_deg":
            fields[name] = values
        elif name in COMPLEX:
            fields[name] = torch.view_as_complex(torch.tensor(values, dtype=torch.float32))
        else:
            fields[name] = torch.tensor(values, dtype=torch.float32)
    return content["movies"], TiltMeasurements(**fields)


def save(path: Path, movies: list[str], measurements: TiltMeasurements, fingerprint: dict) -> None:
    import torch

    fields = {}
    for name, values in vars(measurements).items():
        if isinstance(values, torch.Tensor):
            values = torch.view_as_real(values) if values.is_complex() else values
            values = values.tolist()
        fields[name] = values
    content = {"fingerprint": fingerprint, "movies": movies, "measurements": fields}
    write_file(path, json.dumps(content).encode())


def measure(job: Job, device: str) -> None:
    """Measure one tilt series and save the result, unless that has been done before."""
    import mrcfile
    import numpy as np
    import torch
    from torch_tilt_selection import measure_tilts

    found, use_halves, fingerprint = inputs(job)
    if not found:
        raise FileNotFoundError(
            f"no images, expected e.g. {os.path.normpath(job.series.images[0])}"
        )
    if load(job.result, fingerprint) is not None:
        return

    def read(path: Path) -> tuple[torch.Tensor, float]:
        with mrcfile.open(path, permissive=True) as mrc:
            # Warp writes half precision, which is kept to save memory
            data = np.array(mrc.data, dtype=mrc.data.dtype.newbyteorder("="))
            return torch.from_numpy(data), float(mrc.voxel_size.x)

    def stack(files: list[Path]) -> tuple[torch.Tensor, float]:
        images, pixel_spacings = zip(*threads.map(read, [files[i] for i in found]), strict=True)
        return torch.stack(images), pixel_spacings[0]

    with ThreadPoolExecutor(READ_THREADS) as threads:
        images, pixel_spacing = stack(job.series.images)
        halves = None
        if use_halves:
            halves = tuple(stack(half)[0] for half in job.series.half_images)
    pixel_spacing = job.pixel_spacing or pixel_spacing
    if pixel_spacing <= 0:
        raise ValueError("the images have no pixel size in their header, so give --angpix")
    measurements = measure_tilts(
        images,
        torch.tensor([job.series.angles[i] for i in found]),
        job.series.axis_angles[found[0]],
        pixel_spacing,
        half_images=halves,
        device=device,
        **vars(job.optics),
    )
    save(job.result, [job.series.movies[i] for i in found], measurements, fingerprint)


_device = "cpu"


def _start_worker(devices) -> None:
    global _device
    _device = devices.get()


def _work(job: Job) -> str | None:
    """Measure one tilt series; returns what went wrong, if anything did."""
    try:
        measure(job, _device)
    except Exception as e:  # one bad tilt series must not stop the others
        return f"{type(e).__name__}: {e}"
    return None


def run(jobs: list[Job], devices: list[str]) -> Iterator[tuple[Job, str | None]]:
    """Measure all tilt series, one worker per entry of `devices`, as they finish."""
    global _device
    devices = devices[: len(jobs)]
    if len(devices) == 1:
        _device = devices[0]
        for job in jobs:
            yield job, _work(job)
        return
    context = multiprocessing.get_context("spawn")  # CUDA does not work in forked processes
    queue = context.Queue()
    for device in devices:
        queue.put(device)
    with ProcessPoolExecutor(
        len(devices), mp_context=context, initializer=_start_worker, initargs=(queue,)
    ) as pool:
        futures = {pool.submit(_work, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                yield futures[future], future.result()
            except BrokenProcessPool:
                yield futures[future], "a worker was killed, perhaps because memory ran out"
