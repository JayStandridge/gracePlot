# gracePlot

A lightweight plotting helper that can:

- Build line plots with Matplotlib for quick interactive viewing.
- Export plots as XMGrace `.agr` files.
- Render `.agr` files to PNG if `gracebat` is available.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```bash
python examples/basic_plot.py
```

This writes `examples/output/basic.agr` and attempts `examples/output/basic.png`.

## Repository layout

- `gracePlot.py`: Main library and script entrypoint.
- `examples/`: Runnable examples.
- `data/`: Small datasets used by examples/tests.
- `tests/`: Basic unit tests.
