from pathlib import Path

import numpy as np

from gracePlot import GracePlot, read_ode_file


def test_to_agr_contains_basic_headers():
    gp = GracePlot()
    x = np.linspace(0, 1, 5)
    gp.add_xy(x, x**2, label="quad", color="blue")
    text = gp._to_agr()

    assert "@version" in text
    assert "@target G0.S0" in text
    assert 's0 legend "quad"' in text


def test_add_dat_file(tmp_path: Path):
    dat = tmp_path / "small.dat"
    dat.write_text("# x y\n0 1\n1 2\n")

    gp = GracePlot()
    gp.add_dat_file(dat)

    assert len(gp.curves) == 1
    assert gp.curves[0].x.tolist() == [0.0, 1.0]
    assert gp.curves[0].y.tolist() == [1.0, 2.0]


def test_read_ode_file(tmp_path: Path):
    f = tmp_path / "ode.txt"
    f.write_text("0.0 1 2 1.1 2.1\n1.0 3 4 3.1 4.1\n")
    tau, true, pred = read_ode_file(str(f), n_ode=2)

    assert tau.shape == (2,)
    assert true.shape == (2, 2)
    assert pred.shape == (2, 2)
