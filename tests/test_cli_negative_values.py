"""負の数で始まる引数の値（z が負から始まる形の場の書き出し。4.0.3）.

argparse は ``-0.0355,0.0355`` をオプション名と読むので、``--z-range -0.0355,0.0355`` が「値がない」で止まった。
"""

from __future__ import annotations

import pytest

from axicavity_fem.cli.main import build_parser

EXPORT = ["export", "-i", "a.h5", "-o", "b"]
SOLVE = ["solve", "--type", "hom", "-m", "m.msh"]


@pytest.mark.parametrize("argv, name, value", [
    (EXPORT + ["--z-range", "-0.0355,0.0355", "--r-range", "0,0.02705"], "z_range", "-0.0355,0.0355"),
    (EXPORT + ["--z-range=-0.0355,0.0355"], "z_range", "-0.0355,0.0355"),
    (EXPORT + ["--z-range", "-.5,-.1"], "z_range", "-.5,-.1"),
    (EXPORT + ["--z-range", "-1e-05,0.1"], "z_range", "-1e-05,0.1"),
    (EXPORT + ["--shape", "line", "--p1", "-0.5,0", "--p2", "-0.1,0.02"], "p2", "-0.1,0.02"),
    (EXPORT + ["--time-phase", "-1e-05"], "time_phase", -1e-5),
    (EXPORT + ["--phase", "-120"], "phase", -120.0),
    (EXPORT + ["--scale", "-2e-07", "--instant"], "scale", -2e-7),
    (SOLVE + ["-p", "-60,60"], "phase", "-60,60"),
    (SOLVE + ["-p", "-120"], "phase", "-120"),
    (SOLVE + ["--phase", "-60:60:20", "--az-order", "0", "1", "2"], "phase", "-60:60:20"),
])
def test_values_that_begin_with_a_negative_number(argv, name, value):
    assert getattr(build_parser().parse_args(argv), name) == value


def test_the_process_arguments_are_read_the_same_way(monkeypatch):
    """``axicavity-fem`` として呼ばれたとき（argv を渡さない）."""
    monkeypatch.setattr("sys.argv", ["axicavity-fem", *EXPORT, "--z-range", "-1,1"])
    assert build_parser().parse_args().z_range == "-1,1"


def test_other_arguments_are_not_touched():
    args = build_parser().parse_args(SOLVE + ["--az-order", "0", "1", "-p", "0:180:20", "--num-modes", "5"])
    assert (args.az_order, args.phase, args.num_modes) == ([0, 1], "0:180:20", 5)
    for bad in (EXPORT + ["--z-range"], EXPORT + ["--z-range", "--nz", "5"], EXPORT + ["--instant", "-1"],
                EXPORT + ["--no-such", "-1,1"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(bad)
