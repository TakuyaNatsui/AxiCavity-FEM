"""TM0 の軸と周期面の許容が形の大きさに追従すること（3.0.2）.

3.0.1 までは r < 1 µm の節点を軸（H_φ = 0）とみなしていたので、約 3 µm より細かいメッシュでは軸のそばの節点まで
固定し、周波数がずれた（R = 40 µm、h = 2 µm で +9.4×10⁻⁴、R = 4 µm で +10%）。許容は節点どうしの最短距離の
1e-2 倍（上限 1 µm。周期面は 10 nm）になった。同じ形を縮めると、f は 1/s、R/Q は不変、Q は √s に比例する（スケール則）。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jn_zeros

pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.solver import solve_hom_standing  # noqa: E402
from axicavity_fem.fem_tm0.boundary import (  # noqa: E402
    find_nodes_on_r0_boundary,
    identify_periodic_boundaries,
    periodic_plane_tolerance,
)
from axicavity_fem.fem_tm0.post_process import compute_tm0_parameters  # noqa: E402
from axicavity_fem.fem_tm0.solver import solve_tm0_standing, solve_tm0_traveling  # noqa: E402
from axicavity_fem.shared.boundary_groups import axis_tolerance, classify_boundaries  # noqa: E402
from axicavity_fem.shared.constants import C0  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh, load_mesh_hom  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

R_MM, L_MM, H_MM = 40.0, 35.0, 5.0
SCALES = (1.0, 1e-4)          # 1e-4: R = 4 µm、h = 0.5 µm（中点の節点が r = 0.25 µm にあり、1 µm の許容では軸に入った）


def _geom(s, end_bc):
    pts = [(0.0, 0.0), (L_MM * s, 0.0), (L_MM * s, R_MM * s), (0.0, R_MM * s)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name=end_bc),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name=end_bc)]
    return MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                               regions=[Region(id=0, name="Cell", outer_loop_id=0)], unit="mm", mesh_size=H_MM * s)


def _scaled_copy(src, dst, s):
    """同じメッシュの座標を s 倍した .msh（gmsh に作り直させるとメッシュが少し変わるので）."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(src))
        gmsh.model.mesh.affineTransform([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0])
        gmsh.write(str(dst))
    finally:
        gmsh.finalize()


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("small_scale")
    out = {}
    for end_bc in ("PEC", "None"):
        base = folder / f"cell_1_{end_bc}.msh"
        export_msh_multi_region(_geom(1.0, end_bc), base, mesh_order=2, verbose=0)
        for s in SCALES:
            path = base if s == 1.0 else folder / f"cell_{s:g}_{end_bc}.msh"
            if s != 1.0:
                _scaled_copy(base, path, s)
            out[s, end_bc] = path
    return out


def _post(mesh, result, phase):
    cls = classify_boundaries(mesh.physical_groups, mesh.nodes)
    return compute_tm0_parameters(result, cls, 5.8e7, 1.0, n_scan=400).per_phase[phase][0]


@pytest.mark.parametrize("s", SCALES)
def test_only_nodes_on_the_axis_are_axis_nodes(meshes, s):
    mesh = load_mesh(str(meshes[s, "PEC"]), 2)
    on_axis = np.nonzero(np.abs(mesh.nodes[:, 1]) <= 1e-12 * s)[0]
    assert sorted(find_nodes_on_r0_boundary(mesh.nodes)) == sorted(int(i) for i in on_axis)
    assert sorted(classify_boundaries(mesh.physical_groups, mesh.nodes).axis_nodes) == sorted(int(i) for i in on_axis)


# 注: R/Q（と U・P_loss の絶対値）は軸上の |E_z| の最大で規格化する。走査点が要素の境界に乗ると、どちらの要素で
# E_z（要素の境目で不連続）を測るかが丸めで入れ替わり、倍率 0.01 のように許容と関係のない倍率でも R/Q が 5e-6 程度
# 動く。f・Q・v_g は規格化によらないので厳しく比べる。


def test_standing_mode_follows_the_scaling_laws(meshes):
    ref = None
    f_analytic = jn_zeros(0, 1)[0] * C0 / (2 * np.pi * R_MM * 1e-3) / 1e9
    for s in SCALES:
        mesh = load_mesh(str(meshes[s, "PEC"]), 2)
        res = solve_tm0_standing(mesh, num_modes=2)
        mp = _post(mesh, res, 0.0)
        got = (float(res.frequencies[0]) * s, mp.rq_eff, mp.q_factor / np.sqrt(s))
        assert got[0] == pytest.approx(f_analytic, rel=1e-6)
        if ref is None:
            ref = got
        else:
            assert got[0] == pytest.approx(ref[0], rel=1e-8)        # 1 µm の許容では s = 1e-4 で +10%
            assert got[1] == pytest.approx(ref[1], rel=1e-3)        # 注
            assert got[2] == pytest.approx(ref[2], rel=1e-8)


def test_traveling_mode_follows_the_scaling_laws(meshes):
    ref = None
    for s in SCALES:
        mesh = load_mesh(str(meshes[s, "None"]), 2)
        assert len(identify_periodic_boundaries(mesh.nodes)) > 0
        res = solve_tm0_traveling(mesh, num_modes=1, phase_shifts=(120.0,))
        mp = _post(mesh, res, 120.0)
        got = (float(res.phase_results[120.0]["frequencies"][0]) * s, mp.rq_eff, mp.v_group_c)
        if ref is None:
            ref = got
        else:
            assert got[0] == pytest.approx(ref[0], rel=1e-8)        # 1 µm の許容では +5%
            assert got[1] == pytest.approx(ref[1], rel=1e-3)        # 注
            assert got[2] == pytest.approx(ref[2], rel=1e-6)


def test_hom_is_not_affected_by_scale(meshes):
    f = []
    for s in SCALES:
        mesh = load_mesh_hom(str(meshes[s, "PEC"]), 1, 2)
        f.append(float(solve_hom_standing(mesh, num_modes=1).normal.frequencies[0]) * s)
    assert f[1] == pytest.approx(f[0], rel=1e-8)


def test_tolerances_follow_the_node_spacing():
    rng = np.random.default_rng(0)
    z, r = np.meshgrid(np.arange(20) * 1e-3, np.arange(15) * 1e-3)
    nodes = np.column_stack([z.ravel(), r.ravel()]) + rng.uniform(-1e-4, 1e-4, (z.size, 2))
    # 普通の大きさのメッシュ（間隔 0.1 mm 以上）では 3.0.1 と同じ 1 µm / 10 nm
    assert axis_tolerance(nodes) == 1e-6 and periodic_plane_tolerance(nodes) == 1e-8
    for s in (1e-2, 1e-4):
        small = nodes * s
        gap = np.min(np.linalg.norm(small[:, None] - small[None], axis=2) + np.eye(len(small)))
        assert axis_tolerance(small) == pytest.approx(min(1e-6, 1e-2 * gap))
        assert periodic_plane_tolerance(small) == pytest.approx(min(1e-8, 1e-2 * gap))
    # 同じ座標の節点（距離 0）は数えない
    small = nodes * 1e-4
    assert axis_tolerance(np.vstack([small, small[:1]])) == axis_tolerance(small)
