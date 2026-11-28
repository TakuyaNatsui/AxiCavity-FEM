"""近い位相の保存（3.0.2）.

3.0.1 までは HDF5 のグループ名が位相を 0.1° に丸めた ``phase_{θ×10}`` だけだったので、1 回の solve に 0.1° より近い位相が
あると、解き終わってから保存で止まった（``Unable to synchronously create group (name already exists)``）。
0.1° の倍数の名前は変えずに、それ以外は 1e-6° 単位の値を足して区別する。読む側は属性 ``theta_deg`` を使う。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")
h5py = pytest.importorskip("h5py")

from axicavity_fem.cli.main import cli_main  # noqa: E402
from axicavity_fem.gui.jobs.commands import export_argv  # noqa: E402
from axicavity_fem.shared.cli_common import parse_phase_list  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.hdf5_io import _check_phase_keys, _phase_key, read_results  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

LENGTH_MM, RADIUS_MM = 35.0, 40.0


@pytest.mark.parametrize("theta", [0.0, 30.0, 120.0, 120.1, 179.9, 359.9, -60.0, -0.1, 0.1 + 0.2, 1e-9])
def test_names_of_tenths_are_unchanged(theta):
    assert _phase_key(theta) == f"phase_{int(round(theta * 10)):05d}"


def test_close_phases_get_distinct_names():
    phases = [120.0, 120.04, 120.08, 120.0001, 119.99999, -60.04, -60.0]
    keys = [_phase_key(p) for p in phases]
    assert len(set(keys)) == len(phases)
    assert _phase_key(120.04) == "phase_01200_120040000"
    _check_phase_keys(phases)


def test_phases_closer_than_a_microdegree_are_refused():
    with pytest.raises(ValueError, match="近すぎ"):
        _check_phase_keys([120.0, 120.0 + 1e-8])


def test_phase_list_is_rounded_to_a_microdegree():
    assert parse_phase_list("0:0.5:0.1") == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    assert parse_phase_list("120,120.0000001,120.04") == [120.0, 120.04]
    assert parse_phase_list("-0") == [0.0] and math.copysign(1.0, parse_phase_list("-0")[0]) == 1.0


def test_export_argv_keeps_the_exact_phase():
    def phase_of(value):
        argv = export_argv("tm0", "a.h5", "out.csv", "axis", 0, phase=value)
        return argv[argv.index("--phase") + 1]

    assert phase_of(120.0) == "120"
    assert float(phase_of(120.0001)) == 120.0001
    assert float(phase_of(-60.04)) == -60.04


@pytest.fixture(scope="module")
def close_phase_result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("close_phases")
    pts = [(0.0, 0.0), (LENGTH_MM, 0.0), (LENGTH_MM, RADIUS_MM), (0.0, RADIUS_MM)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name="None"),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name="None")]
    geom = MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                               regions=[Region(id=0, name="Cell", outer_loop_id=0)], unit="mm", mesh_size=5.0)
    msh = folder / "wg.msh"
    export_msh_multi_region(geom, msh, mesh_order=2, verbose=0)
    raw = folder / "wg_TW_TM0.h5"
    assert cli_main(["solve", "--type", "tm0", "-m", str(msh), "--elem-order", "2", "--num-modes", "1",
                     "-p", "120,120.04", "-o", str(raw)]) == 0
    processed = folder / "wg_TW_TM0_processed.h5"
    assert cli_main(["post", "--type", "tm0", "-i", str(raw), "-o", str(processed)]) == 0
    return processed


def test_solve_and_post_keep_both_close_phases(close_phase_result):
    data = read_results(close_phase_result)
    trav = data["results_by_n"][0]["traveling"]
    assert sorted(trav) == [120.0, 120.04]
    post = data["post_process"][0]["traveling"]
    assert sorted(post) == [120.0, 120.04]
    with h5py.File(close_phase_result, "r") as f:
        assert sorted(f["results/n0/traveling"]) == ["phase_01200", "phase_01200_120040000"]
    # 2 つの位相は別の解: 前進波の TM01 は θ とともに f が上がり、差分 L dω/dθ が post の v_g と合う
    f1, f2 = (float(trav[p]["frequencies"][0]) for p in (120.0, 120.04))
    assert f2 > f1
    v_fd = (LENGTH_MM * 1e-3) * 2 * np.pi * (f2 - f1) * 1e9 / np.deg2rad(0.04)
    v_post = float(post[120.0][0]["group_velocity"])
    assert v_post == pytest.approx(v_fd, rel=0.02)


def test_report_names_close_phases_apart(close_phase_result, tmp_path):
    pytest.importorskip("matplotlib")
    from axicavity_fem.reports.report_builder import build_report

    index = Path(build_report(str(close_phase_result), str(tmp_path / "report")))
    pngs = sorted(p.name for p in index.parent.glob("n0_traveling_*_mode0.png"))
    assert pngs == ["n0_traveling_ph120.04_mode0.png", "n0_traveling_ph120_mode0.png"]
    assert "phase=120.04deg" in index.read_text(encoding="utf-8")
