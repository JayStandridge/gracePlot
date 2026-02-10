from pathlib import Path

import numpy as np

from gracePlot import GracePlot


out_dir = Path("examples/output")
out_dir.mkdir(parents=True, exist_ok=True)

x = np.linspace(0, 4 * np.pi, 400)

gp = GracePlot()
gp.title = "Basic trigonometric plot"
gp.xlabel = "x"
gp.ylabel = "value"
gp.add_xy(x, np.sin(x), label="sin(x)", color="red")
gp.add_xy(x, np.cos(x), label="cos(x)", color="blue", linestyle="--")
gp.set_ticks("x", major=np.pi, minor_ticks=4)
gp.set_ticklabel_format("y", fmt="decimal", prec=2)
gp.set_legend(0.7, 0.8)

gp.write_agr(out_dir / "basic.agr")

try:
    gp.to_png(out_dir / "basic.png")
except FileNotFoundError as exc:
    print(f"Skipping PNG render: {exc}")
