"""進行波の周期面の PEC は壁損失に入れない（4.0.1）.

ソルバは z_min と z_max の端面の同じ r の範囲を周期条件でつなぐので、そこは壁ではない（PEC のラベルがあっても）。
4.0.0 までは post の壁損失に PEC のラベルの辺をそのまま足していた（S バンドの 1 セルの端面のビームの穴を PEC にすると
P_loss が TM0 で +1.5%、HOM の n = 1 で +1.0%。周波数は同じ）。

- 進行波: 端面を PEC にしても、ラベル無しと同じ P_loss・Q（TM0 と HOM）
- 定在波: 端面は本物の壁なので、今までどおり数える
- 片方の端面にしか無い壁（反対の端面の範囲の外。TM0）は本物の壁なので数える
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.post_process import compute_hom_parameters  # noqa: E402
from axicavity_fem.fem_hom.solver import solve_hom_standing, solve_hom_traveling  # noqa: E402
from axicavity_fem.fem_tm0.post_process import compute_tm0_parameters  # noqa: E402
from axicavity_fem.fem_tm0.solver import solve_tm0_standing, solve_tm0_traveling  # noqa: E402
from axicavity_fem.shared.boundary_groups import classify_boundaries, periodic_plane_edges  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh, load_mesh_hom  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
ENDS = (1, 7)          # s-band_1cell の端面（ビームの穴）のセグメント


@pytest.fixture(scope="module")
def sband(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pec_ends")
    out = {}
    for label in ("None", "PEC"):
        geom = MultiRegionGeometry.load_json(SAMPLES / "s-band_1cell.gmshproj")
        geom.mesh_size = 2.5
        assert sum(seg.id in ENDS for seg in geom.segments) == len(ENDS)
        for seg in geom.segments:
            if seg.id in ENDS:
                seg.bc_name = label
        path = folder / f"sband_{label}.msh"
        export_msh_multi_region(geom, str(path), mesh_order=2, verbose=0)
        out[label] = str(path)
    return out


def _tm0(path, traveling):
    mesh = load_mesh(path, element_order=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if traveling:
            res = solve_tm0_traveling(mesh, num_modes=1, phase_shifts=(120.0,))
        else:
            res = solve_tm0_standing(mesh, num_modes=1)
        params = compute_tm0_parameters(res, classify_boundaries(mesh.physical_groups, mesh.nodes))
    return next(iter(params.per_phase.values()))[0]


def _hom(path, traveling, n=1):
    mesh = load_mesh_hom(path, n, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = (solve_hom_traveling(mesh, num_modes=1, phase_shifts=(120.0,)) if traveling
               else solve_hom_standing(mesh, num_modes=1))
        params = compute_hom_parameters(res)
    return next(iter(params.per_phase.values()))[0]


@pytest.mark.parametrize("solve", [_tm0, _hom], ids=["TM0", "HOM"])
def test_traveling_ignores_pec_on_the_periodic_planes(sband, solve):
    plain, pec = solve(sband["None"], True), solve(sband["PEC"], True)
    assert pec.frequency_ghz == pytest.approx(plain.frequency_ghz, rel=1e-9)
    # 固有値の解き直しの丸め（~1e-9）より大きく、直した誤り（~1e-2）より十分小さい許容
    assert pec.p_loss == pytest.approx(plain.p_loss, rel=1e-6)          # 4.0.0 までは TM0 +1.5%、HOM +1.0%
    assert pec.q_factor == pytest.approx(plain.q_factor, rel=1e-6)


@pytest.mark.parametrize("solve", [_tm0, _hom], ids=["TM0", "HOM"])
def test_standing_still_counts_pec_on_the_end_planes(sband, solve):
    """定在波の端面は本物の壁（周期条件は無い）."""
    plain, pec = solve(sband["None"], False), solve(sband["PEC"], False)
    assert pec.p_loss > plain.p_loss * 1.001


def _one_sided(folder, label):
    """z_min の端面は r ∈ [0, 20] mm、z_max は r ∈ [0, 10] mm. z_min の r ∈ [10, 20] は片方の端面だけの壁（``label``）."""
    length, a, big = 30.0, 10.0, 20.0
    pts = [(0.0, 0.0), (length, 0.0), (length, a), (length / 2, a), (length / 2, big), (0.0, big), (0.0, a)]
    bcs = ["None", "None", "PEC", "PEC", "PEC", label, "None"]
    segs = [Segment(id=i, type="line", point_indices=[i, (i + 1) % len(pts)], bc_name=bc) for i, bc in enumerate(bcs)]
    geom = MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=list(range(len(segs))))],
                               regions=[Region(id=0, name="Cell", outer_loop_id=0, material_tag="vacuum")],
                               unit="mm", mesh_size=2.0)
    path = folder / f"one_sided_{label}.msh"
    export_msh_multi_region(geom, str(path), mesh_order=2, verbose=0)
    return str(path)


def test_tm0_wall_on_one_end_plane_only_still_counts(tmp_path):
    plain, wall = (_tm0(_one_sided(tmp_path, label), True) for label in ("None", "PEC"))
    assert wall.frequency_ghz == pytest.approx(plain.frequency_ghz, rel=1e-9)    # TM0 の PEC は自然境界
    assert wall.p_loss > plain.p_loss * 1.001


def test_periodic_plane_edges_needs_the_same_edge_on_the_other_plane():
    """節点が両方の端面にそろっていても、反対の端面に同じ r の範囲の辺が無ければ周期面ではない."""
    nodes = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0],        # z_min: 0–1–3（1–3 は 1 本の辺）
                      [5.0, 0.0], [5.0, 1.0], [5.0, 3.0],        # z_max: 0–1 と 3 だけ（1–3 の辺は無い）
                      [2.0, 2.0]])
    edges = [(0, 1), (1, 2), (3, 4), (4, 6), (6, 5), (0, 3)]
    assert periodic_plane_edges(nodes, edges, 1e-9) == {(0, 1), (3, 4)}
