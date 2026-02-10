from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union, List, Tuple

import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np


Number = Union[int, float]
ArrayLike = Union[Sequence[Number], np.ndarray]


@dataclass
class CurveStyle:
    color: Optional[str] = None
    linewidth: float = 2.0
    linestyle: str = "-"
    marker: Optional[str] = None
    markersize: float = 5.0

    grace_color: Optional[int] = None
    grace_linewidth: Optional[float] = None
    grace_linestyle: Optional[int] = None


@dataclass
class Curve:
    x: np.ndarray
    y: np.ndarray
    label: str = ""
    style: CurveStyle = field(default_factory=CurveStyle)


class GracePlot:
    def __init__(self):
        self.curves: List[Curve] = []

        self.title: str = ""
        self.xlabel: str = "x"
        self.ylabel: str = "y"
        self.xlim: Optional[Tuple[float, float]] = None
        self.ylim: Optional[Tuple[float, float]] = None
        self.xlog: bool = False
        self.ylog: bool = False
        self.figsize: Tuple[float, float] = (6.5, 4.0)

        self.grace_version: str = "50125"
        self.page_size: Tuple[int, int] = (792, 612)
        self.legend: bool = True
        self.legend_loctype: str = "view"
        self.legend_pos: Tuple[float, float] = (0.7325, 0.85)

        self.title_char_size: float = 1.0
        self.axis_label_char_size: float = 1.0
        self.tick_label_char_size: float = 0.8
        self.legend_char_size: float = 1.0

        self.x_major_tick = None
        self.y_major_tick = None
        self.x_minor_ticks = 1
        self.y_minor_ticks = 1

        self.x_ticklabel_format = "decimal"
        self.y_ticklabel_format = "decimal"
        self.x_ticklabel_prec = 1
        self.y_ticklabel_prec = 1

        self.colormap = False
        self.colormap_ch = [33, 102, 172]
        self.colormap_cl = [253, 231, 37]
        self.colormap_n = 10

    def add_xy(
        self,
        x: ArrayLike,
        y: ArrayLike,
        label: str = "",
        *,
        color: Optional[str] = None,
        linewidth: float = 2.0,
        linestyle: str = "-",
        marker: Optional[str] = None,
        markersize: float = 5.0,
    ):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if x_arr.shape != y_arr.shape:
            raise ValueError("x and y must have the same shape")

        style = CurveStyle(
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            marker=marker,
            markersize=markersize,
        )
        self.curves.append(Curve(x=x_arr, y=y_arr, label=label, style=style))

    def set_font_sizes(
        self,
        *,
        title: float | None = None,
        axis_labels: float | None = None,
        ticks: float | None = None,
        legend: float | None = None,
    ) -> "GracePlot":
        if title is not None:
            self.title_char_size = float(title)
        if axis_labels is not None:
            self.axis_label_char_size = float(axis_labels)
        if ticks is not None:
            self.tick_label_char_size = float(ticks)
        if legend is not None:
            self.legend_char_size = float(legend)
        return self

    def add_dat_file(
        self,
        dat_path: Union[str, Path],
        *,
        label: Optional[str] = None,
        comment_prefix: str = "#",
        columns: Tuple[int, int] = (0, 1),
        **style_kwargs,
    ):
        dat_path = Path(dat_path)
        xs, ys = [], []
        for line in dat_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith(comment_prefix):
                continue
            parts = s.split()
            if len(parts) <= max(columns):
                continue
            xs.append(float(parts[columns[0]]))
            ys.append(float(parts[columns[1]]))
        if not xs:
            raise ValueError(f"No data found in {dat_path}")
        if label is None:
            label = dat_path.stem
        self.add_xy(xs, ys, label=label, **style_kwargs)

    def set_ticklabel_format(
        self,
        axis: str = "both",
        fmt: str = "decimal",
        prec: int = 1,
    ) -> "GracePlot":
        fmt = fmt.lower()
        if fmt not in {"decimal", "scientific"}:
            raise ValueError("fmt must be 'decimal' or 'scientific'")
        if prec < 0:
            raise ValueError("prec must be >= 0")
        if axis not in {"x", "y", "both"}:
            raise ValueError("axis must be 'x', 'y', or 'both'")

        if axis in {"x", "both"}:
            self.x_ticklabel_format = fmt
            self.x_ticklabel_prec = int(prec)
        if axis in {"y", "both"}:
            self.y_ticklabel_format = fmt
            self.y_ticklabel_prec = int(prec)

        return self

    def set_page_size(self, width: int, height: int) -> "GracePlot":
        if width <= 0 or height <= 0:
            raise ValueError("page size must be positive")
        self.page_size = (int(width), int(height))
        return self

    def set_legend(
        self,
        x: float,
        y: float,
        *,
        on: Optional[bool] = None,
        loctype: str = "view",
    ) -> "GracePlot":
        self.legend_pos = (float(x), float(y))
        self.legend_loctype = str(loctype)
        if on is not None:
            self.legend = bool(on)
        return self

    def set_colormap(self, num=10, cl=None, ch=None):
        self.colormap = True
        if cl is not None:
            self.colormap_cl = cl
        if ch is not None:
            self.colormap_ch = ch
        self.colormap_n = num

    def set_ticks(self, axis: str, major: float | None, minor_ticks: int = 1) -> "GracePlot":
        if axis not in {"x", "y", "both"}:
            raise ValueError("axis must be 'x', 'y', or 'both'")
        if minor_ticks < 1:
            raise ValueError("minor_ticks must be >= 1")

        if axis in {"x", "both"}:
            self.x_major_tick = major
            self.x_minor_ticks = int(minor_ticks)
        if axis in {"y", "both"}:
            self.y_major_tick = major
            self.y_minor_ticks = int(minor_ticks)

        return self

    def show(self):
        fig, ax = plt.subplots(figsize=self.figsize)
        for c in self.curves:
            ax.plot(
                c.x,
                c.y,
                label=c.label if c.label else None,
                color=c.style.color,
                linewidth=c.style.linewidth,
                linestyle=c.style.linestyle,
                marker=c.style.marker,
                markersize=c.style.markersize,
            )

        ax.set_title(self.title)
        ax.set_xlabel(self.xlabel)
        ax.set_ylabel(self.ylabel)

        if self.xlog:
            ax.set_xscale("log")
        if self.ylog:
            ax.set_yscale("log")

        if self.xlim is not None:
            ax.set_xlim(*self.xlim)
        if self.ylim is not None:
            ax.set_ylim(*self.ylim)

        if self.legend and any(c.label for c in self.curves):
            ax.legend()

        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        plt.show()

    def write_agr(self, path: Union[str, Path]):
        tmp = str(path)
        path = Path(path)
        path.write_text(self._to_agr())
        print("Wrote " + tmp)

    def _to_agr(self) -> str:
        if not self.curves:
            raise ValueError("No curves added")

        xmin = min(c.x.min() for c in self.curves)
        xmax = max(c.x.max() for c in self.curves)
        ymin = min(c.y.min() for c in self.curves)
        ymax = max(c.y.max() for c in self.curves)

        if self.xlim is not None:
            xmin, xmax = self.xlim
        if self.ylim is not None:
            ymin, ymax = self.ylim

        xscale = "Logarithmic" if self.xlog else "Normal"
        yscale = "Logarithmic" if self.ylog else "Normal"

        lines = []
        lines.append(f"@version {self.grace_version}")

        if self.colormap:
            cl = self.colormap_cl
            ch = self.colormap_ch
            for i in range(self.colormap_n):
                ind = i / (self.colormap_n - 1)
                color = [int(round(cl[j] + ind * (ch[j] - cl[j]))) for j in range(3)]
                lines.append(f"@map color {16 + i} to ({color[0]}, {color[1]}, {color[2]}), \"blue\" ")

        page_w, page_h = self.page_size
        lines.append(f"@page size {page_w}, {page_h}")

        lines.append("@with g0")
        lines.append(f"@    world {xmin}, {ymin}, {xmax}, {ymax}")
        lines.append("@    view 0.150000, 0.150000, 1.250000, 0.850000")

        lines.append(f'@    title "{self.title}"')
        lines.append(f"@    title size {self.title_char_size}")
        lines.append(f'@    xaxis  label "{self.xlabel}"')
        lines.append(f"@    xaxis  label char size {self.axis_label_char_size}")
        lines.append(f'@    yaxis  label "{self.ylabel}"')
        lines.append(f"@    yaxis  label char size {self.axis_label_char_size}")

        lines.append(f"@    xaxes scale {xscale}")
        lines.append(f"@    yaxes scale {yscale}")

        lines.append("@    frame on")
        lines.append("@    xaxis  on")
        lines.append("@    yaxis  on")
        lines.append("@    xaxis  bar on")
        lines.append("@    yaxis  bar on")
        lines.append("@    xaxis  tick on")
        lines.append("@    yaxis  tick on")

        lines.append(f"@    xaxis  ticklabel format {self.x_ticklabel_format}")
        lines.append(f"@    yaxis  ticklabel format {self.y_ticklabel_format}")
        lines.append(f"@    xaxis  ticklabel prec {self.x_ticklabel_prec}")
        lines.append(f"@    yaxis  ticklabel prec {self.y_ticklabel_prec}")
        lines.append(f"@    xaxis  ticklabel char size {self.tick_label_char_size}")
        lines.append(f"@    yaxis  ticklabel char size {self.tick_label_char_size}")

        if self.x_major_tick is not None:
            lines.append(f"@    xaxis  tick major {self.x_major_tick}")
        lines.append(f"@    xaxis  tick minor ticks {self.x_minor_ticks}")

        if self.y_major_tick is not None:
            lines.append(f"@    yaxis  tick major {self.y_major_tick}")
        lines.append(f"@    yaxis  tick minor ticks {self.y_minor_ticks}")

        if self.legend:
            lines.append("@    legend on")
            lines.append(f"@    legend loctype {self.legend_loctype}")
            lx, ly = self.legend_pos
            lines.append(f"@    legend {lx}, {ly}")
            lines.append(f"@    legend char size {self.legend_char_size}")
        else:
            lines.append("@    legend off")

        for i, c in enumerate(self.curves):
            ls = self._grace_linestyle(c.style.linestyle)
            col = self._grace_color(c.style.color)
            lw = float(c.style.linewidth)

            sym = self._grace_symbol(c.style.marker)
            sym_size = float(c.style.markersize / 10)

            lines.append(f"@    s{i} on")
            lines.append(f"@    s{i} type xy")
            lines.append(f"@    s{i} line type {1}")
            lines.append(f"@    s{i} line linestyle {ls}")
            lines.append(f"@    s{i} line linewidth {lw}")
            lines.append(f"@    s{i} line color {col}")

            if sym != 0:
                lines.append(f"@    s{i} symbol {sym}")
                lines.append(f"@    s{i} symbol size {sym_size}")
                lines.append(f"@    s{i} symbol color {col}")
                lines.append(f"@    s{i} symbol fill color {col}")
                lines.append(f"@    s{i} symbol fill pattern 1")
            else:
                lines.append(f"@    s{i} symbol 0")

            if c.label:
                lines.append(f'@    s{i} legend "{c.label}"')

        for i, c in enumerate(self.curves):
            lines.append(f"@target G0.S{i}")
            lines.append("@type xy")
            for x, y in zip(c.x, c.y):
                lines.append(f"{x:.16g}\t{y:.16g}")
            lines.append("&")

        return "\n".join(lines) + "\n"

    def to_png(
        self,
        png_path: str | Path,
        *,
        agr_path: Optional[str | Path] = None,
        xmgrace: str = "gracebat",
        overwrite: bool = True,
    ) -> Path:
        tmp = str(png_path)

        png_path = Path(png_path).expanduser().resolve()
        png_path.parent.mkdir(parents=True, exist_ok=True)

        if png_path.exists() and not overwrite:
            raise FileExistsError(f"PNG already exists: {png_path}")

        if agr_path is None:
            agr_path = png_path.with_suffix(".agr")
        agr_path = Path(agr_path).expanduser().resolve()

        self.write_agr(agr_path)

        exe = shutil.which(xmgrace) if Path(xmgrace).name == xmgrace else str(Path(xmgrace))
        if not exe or (Path(exe).name == exe and shutil.which(exe) is None):
            raise FileNotFoundError(
                f"Could not find '{xmgrace}' on PATH. Try `sudo apt install grace` "
                f"or set xmgrace='/full/path/to/xmgrace'."
            )

        cmd = [
            exe,
            "-hardcopy",
            "-hdevice",
            "PNG",
            "-printfile",
            str(png_path),
            str(agr_path),
        ]

        subprocess.run(cmd, check=True)

        if not png_path.exists():
            raise RuntimeError(f"xmgrace reported success but PNG not found: {png_path}")

        print("Wrote " + tmp)

        return png_path

    def _grace_linestyle(self, ls: str) -> int:
        mapping = {
            "-": 1,
            "solid": 1,
            ":": 2,
            "dotted": 2,
            "--": 3,
            "dashed": 3,
            "-.": 5,
            "dashdot": 5,
        }
        return mapping.get(ls, 1)

    def _grace_symbol(self, marker: Optional[str]) -> int:
        if marker is None or marker in ("", "None", "none"):
            return 0
        mapping = {
            "o": 1,
            "s": 2,
            "D": 3,
            "^": 4,
            "v": 5,
            "+": 6,
            "x": 7,
            "*": 8,
            ".": 1,
        }
        return mapping.get(marker, 1)

    def _grace_color(self, color: Optional[str]) -> int | str:
        if color is None:
            return 1

        if isinstance(color, int):
            return color

        c = color.strip().lower()
        mapping = {
            "black": 1,
            "red": 2,
            "green": 15,
            "blue": 4,
            "yellow": 5,
            "gray": 7,
            "grey": 7,
            "violet": 8,
            "purple": 8,
            "cyan": 9,
            "magenta": 10,
            "orange": 11,
            "brown": 6,
            "white": 0,
        }
        if c in mapping:
            return mapping[c]

        return c


def read_ode_file(filename: str, n_ode: int):
    data = np.loadtxt(filename)
    tau = data[:, 0]
    true = data[:, 1 : 1 + n_ode]
    pred = data[:, 1 + n_ode : 1 + 2 * n_ode]
    return tau, true, pred


if __name__ == "__main__":
    gp = GracePlot()
    gp.title = "Example Plot"
    gp.xlabel = "t"
    gp.ylabel = "y(t)"
    gp.xlim = (0.0, 10.0)

    t = np.linspace(0, 10, 200)
    gp.add_xy(t, np.sin(t), label="sin(t)", linewidth=3, color="red")
    gp.add_xy(t, np.cos(t), label="cos(t)", linestyle="--", color="blue")
    gp.add_xy(t, np.cos(t + 1), label="cos(t+1)", marker="o", color="green")
    gp.add_xy(
        t,
        np.cos(t + 1) ** 2,
        label="cos(t+1)^2",
        marker="s",
        color="purple",
        markersize=7,
    )

    gp.xlim = (3, 7)
    gp.ylim = (0, 1)
    gp.show()
    gp.write_agr("example.agr")
