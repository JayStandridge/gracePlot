from pathlib import Path

from gracePlot import GracePlot


input_path = Path("data/sample_signal.dat")
out_dir = Path("examples/output")
out_dir.mkdir(parents=True, exist_ok=True)

gp = GracePlot()
gp.title = "Plot loaded from .dat"
gp.xlabel = "time"
gp.ylabel = "signal"
gp.add_dat_file(input_path, label="signal", color="magenta", marker="o", markersize=4)
gp.set_font_sizes(title=1.1, axis_labels=1.0, ticks=0.8, legend=0.9)

gp.write_agr(out_dir / "from_data.agr")
