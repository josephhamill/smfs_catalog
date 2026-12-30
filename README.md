# SMFS Catalog

A desktop application for cataloguing and analysing single-molecule force
spectroscopy (SMFS) AFM force curves.

It registers Igor Binary Wave (`.ibw`) force curves into a searchable SQLite
catalog, decides which curves contain rupture events, locates the ruptures,
fits worm-like-chain (WLC) models to them, and provides interactive tools for
exploring the resulting population — 2-D histograms, distribution fitting,
PCA and clustering — over whatever cohort you select.

It is built for the working pattern of a lab: point it at a directory of
curves, let it work through them, then spend your time on the curves and the
statistics rather than on bookkeeping.

**[Watch a walkthrough](https://github.com/josephhamill/smfs_catalog/releases/download/v1.3.0/smfs_catalog_walkthrough_v1-3-0.mp4)**
(~30 min, ~490 MB). Recorded on v1.3.0, so some windows have changed since.

## What it does

- **Catalogues curves.** Registers `.ibw` files with their metadata, tracks
  which are readable, which failed qualification, and which have been analysed.
- **Classifies automatically.** Baseline correction, deflection-sensitivity
  handling and landmark detection decide event from non-event; results are
  cached against the exact parameter set and code version that produced them.
- **Finds and fits ruptures.** Detection regions within each curve, ruptures
  within those, and a WLC fit per segment — with contour length, persistence
  length and honest uncertainty rather than a single unqualified number.
- **Explores the population.** 2-D histograms, distribution fitting with
  bootstrapped confidence intervals, Gaussian mixture models, PCA, and
  per-class overlays.
- **Exports reproducibly.** Every export carries a manifest recording the
  contributing files, the settings in force, the app version and the code
  version — so a figure can be traced back to what produced it.

## Installing

Requires [conda](https://docs.conda.io/) (Miniconda is enough). Two
environment files hold the dependencies; there is no `requirements.txt`:

- `environment.yml` (`smfs-catalog`): running and building the app.
- `environment-dev.yml` (`smfs-catalog-dev`): development, tests, studies and
  reports.

```bash
conda env create -f environment.yml
conda activate smfs-catalog
python run_dashboard.py
```

Pass a path to use a specific catalog database:

```bash
python run_dashboard.py /path/to/smfs_catalog.db
```

With no argument it uses a per-user default location, which `$SMFS_DB_PATH`
overrides.

It's possible to connect to the app headless via xpra, with the following:

    # Start an xpra display on the machine with the app
    xpra start :100

    # start the app on that display
    DISPLAY=:100 python run_dashboard.py

    # connect to that display on your local machine
    Xpra attach ssh://[user]@[hostname]/100

    # when you are finished, stop the session
    xpra stop :100

Detaching the viewer does **not** end the session — an xpra server is meant to
survive a client disconnect, so it keeps running (along with its Xvfb) until it
is stopped explicitly.  Left overnight it costs several hundred MB of RAM and
can push a busy machine into swap.

Because the recipe above sets `DISPLAY` itself, `run_dashboard.py` treats the
session as yours and will not stop it for you.  Launching without a `DISPLAY`
instead lets the script start `:100` on your behalf, and it then stops that
session when the app exits.

### Prebuilt applications

Standalone builds for Windows and Linux are attached to the
[releases](../../releases) — no Python or conda needed. They are unsigned, so
Windows shows a SmartScreen prompt on first launch. The release notes give the
details per platform.

## Documentation

- [`docs/ONBOARDING.md`](docs/ONBOARDING.md) — getting the code and a
  glossary, for teams building on this application
- [`docs/INVOLS.md`](docs/INVOLS.md) — setting one InvOLS for many traces
- [`docs/UNCERTAINTY.md`](docs/UNCERTAINTY.md) — how uncertainties are computed
  and what they do and do not mean

## Tests

```bash
conda env create -f environment-dev.yml    # once
conda activate smfs-catalog-dev
python -m pytest -q
```

The suite is the specification: each test's docstring states the behaviour it
protects. [tests/README.md](tests/README.md) maps it file by file. GitHub runs
it on every pull request, on Linux and Windows
([.github/workflows/tests.yml](.github/workflows/tests.yml)).

## Built with

Python, PyQt6, pyqtgraph, NumPy, SciPy, scikit-learn and
[igor2](https://pypi.org/project/igor2/) for reading Igor waves. SQLite for
the catalog.

## License

Copyright (C) 2026 Joseph Hamill

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. See [`LICENSE`](LICENSE) for the full text.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE.
