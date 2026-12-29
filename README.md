# tiltsieve

Find bad images in cryo-ET tilt series. In a [Warp](https://github.com/warpem/warp) project it can
also switch them off, so that WarpTools leaves them out of alignment and reconstruction. Without
Warp, it needs the motion-corrected images and the `.mdoc` files.

This is a command line for
[`torch-tilt-selection`](https://github.com/teamtomo/teamtomo/pull/507), which compares each
image with what its tilt angle and the rest of the data predict. Nothing is trained.

## Install

Needs Linux, Python 3.12 or newer, git and preferably an NVIDIA GPU.

```bash
uv tool install git+https://github.com/shahpnmlab/tiltsieve      # as a command of its own
uv pip install git+https://github.com/shahpnmlab/tiltsieve       # into the current environment
```

The TeamTomo packages use [Mojo](https://www.modular.com/mojo) to speed up some steps, and it needs
glibc 2.34. On older systems, such as RHEL 8 and many clusters, leave it out; the results are the
same:

```bash
printf "mojo; sys_platform == 'never'\nmax; sys_platform == 'never'\n" > no-mojo.txt
uv pip install --overrides no-mojo.txt git+https://github.com/shahpnmlab/tiltsieve
```

## Use with Warp

Run it after `fs_motion` or `fs_motion_and_ctf` with `--out_averages` and `ts_import`, and before
`ts_stack`. It takes the settings file of the *tilt series*:

```bash
tiltsieve check --settings ts.settings     # find bad tilts; changes nothing in Warp
tiltsieve apply --settings ts.settings     # switch them off
tiltsieve undo  --settings ts.settings     # switch them on again
```

`check --apply` does the first two at once. Add `--out_average_halves` in Warp if you can: without
the averages of even and odd frames, blur and loss of signal are not checked.

The results are in `tiltsieve/` in the processing folder:

| file | content |
|---|---|
| `tilts.csv` | every tilt, with the checks it fails and how severe they are (1 or more fails) |
| `series.csv` | every tilt series, with the number of bad tilts and a verdict |
| `exclude.txt` | tilt series that are mostly bad |
| `measurements/` | measurements, so that running `check` again takes seconds |
| `switched_off.json` | what `apply` changed, for `undo` |

To overrule it, edit the `keep` column of `tilts.csv` before `apply`. To leave out mostly bad tilt
series, use

```bash
WarpTools change_selection --settings ts.settings --deselect --input_data tiltseries/tiltsieve/exclude.txt
```

## Use without Warp

```bash
tiltsieve check --mdocs mdocs/ --images motion_corrected/
```

There must be an image `movie_name.mrc` for each movie that the `.mdoc` files list, not
dose-weighted, filtered or normalized. Use `--suffix _MC` if the images are called
`movie_name_MC.mrc`. Averages of the even and odd frames are found if they are next to the images
as `movie_name_EVN.mrc` and `movie_name_ODD.mrc`, or in folders given with `--even` and `--odd`.

The same tables are written to `tiltsieve/` in the current folder, or to `--output`. There is nothing
to switch off here, so take the tilts to leave out from the `keep` column of `tilts.csv`.

## The checks

| check | a tilt fails if |
|---|---|
| `dark` | it is darker than the path length through the tilted specimen explains |
| `occluded` | something dense, not seen in the low tilts, covers over 5% of it |
| `contaminated` | over 10% of it has a much higher contrast than the rest |
| `icy` | over 12% of it looks like crystalline ice |
| `moved` | it is shifted by over 10% of its size from all neighbouring tilts |
| `weak` | its half averages share too little signal |
| `blurred` | they share too little signal along one direction |
| `ctf` | its CTF fit is poor or unlikely |
| `astigmatic` | its astigmatism is unlike that of the rest of the tilt series |

`--ignore icy moved` keeps the tilts that only fail those checks.

Look at the results before you use them, at least once per kind of specimen:

- `blurred` can fail sharp images of **ordered arrays**, such as protein crystals, because their
  signal is stronger along some directions. Use `--ignore blurred` for those.
- Ice that is in every tilt of a series is not found, because tilts are compared with each other.
- How much signal to expect is learned from all tilt series in the run. Check a whole session at
  once, at least 10 tilt series, and do not mix sessions. With very few, one bad tilt series can
  change the calls of the others.

## In scripts and Relay

`--settings`, `--input_data`, `--input_processing`, `--output_processing`, `--device_list` and
`--perdevice` mean the same as in WarpTools. All GPUs are used by default, with one tilt series
per GPU at a time. Each needs about 6 GB of memory for 40 tilts of 4096 x 4096 pixels.

With a separate output folder, the `.xml` files of the input folder are left alone and changed
copies are written, which is how the jobs of [Relay](https://github.com/warpem/relay) work:

```bash
tiltsieve check --apply --settings 12/processing.settings \
    --input_processing 11 --output_processing 12
```

There is no Relay job for it yet. The exit code is 0 if everything went well, 1 if some tilt series
failed (the others are still done), and 2 if nothing could be done.

Only the `UseTilt` values of the `.xml` files are changed. Tilts that were off already stay off.
Tilt series without an `.xml` file get a minimal one, which WarpTools completes.
