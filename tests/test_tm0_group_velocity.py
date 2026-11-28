"""TM0 の P_flow・v_g をセル全体の平均で求める（3.0.2）.

3.0.1 までは P_flow を z_min の断面のラインインテグラルで求めていたので、周期面が壁の鋭い先端を通ると先端の特異点の
そばの ∂ψ/∂z を使い、v_g・α が −15〜−30% ずれ、メッシュを細かくしても h^0.5 でしか縮まなかった（刃型アイリス 5°、
厚さ 0.04 mm の箔）。P_flow = (1/L)∫_V S_z dV にしたので、v_g = P_flow·L/U は分散関係の微分 L dω/dθ と一致する。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jn_zeros

pytest.importorskip("gmsh")

from axicavity_fem.fem_tm0.post_process import compute_tm0_parameters, tm0_p_flow_volume, tm0_p_flow_zmin  # noqa: E402
from axicavity_fem.fem_tm0.solver import solve_tm0_traveling  # noqa: E402
from axicavity_fem.shared.boundary_groups import classify_boundaries  # noqa: E402
from axicavity_fem.shared.constants import C0  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

L_MM, R_MM, A_MM = 35.0, 40.0, 12.0
W_MM = (R_MM - A_MM) * np.tan(np.deg2rad(2.5))       # 全角 5° の刃型アイリスの半分の厚さ（外壁で）
T_MM = 0.02                                           # 厚さ 0.04 mm の箔の半分
THETA, DELTA = 120.0, 0.5


def _polygon(pts, bcs, h, regions=None, loops=None, segs=None):
    segs = segs or [Segment(id=i, type="line", point_indices=[i, (i + 1) % len(pts)], bc_name=b) for i, b in enumerate(bcs)]
    loops = loops or [Loop(id=0, segment_ids=list(range(len(pts))))]
    regions = regions or [Region(id=0, name="Cell", outer_loop_id=0)]
    return MultiRegionGeometry(points=pts, segments=segs, loops=loops, regions=regions, unit="mm", mesh_size=h)


def _shape(name, h=2.5):
    m = L_MM / 2
    shapes = {
        "plain": ([(0, 0), (L_MM, 0), (L_MM, R_MM), (0, R_MM)], ["None", "None", "PEC", "None"]),
        # 周期面が刃の先端を通る（両端面に半分ずつ）／同じ構造をセルの中央で切った形
        "knife": ([(0, 0), (L_MM, 0), (L_MM, A_MM), (L_MM - W_MM, R_MM), (W_MM, R_MM), (0, A_MM)],
                  ["None", "None", "PEC", "PEC", "PEC", "None"]),
        "knife_mid": ([(0, 0), (L_MM, 0), (L_MM, R_MM), (m + W_MM, R_MM), (m, A_MM), (m - W_MM, R_MM), (0, R_MM)],
                      ["None", "None", "PEC", "PEC", "PEC", "PEC", "None"]),
        "foil": ([(0, 0), (L_MM, 0), (L_MM, A_MM), (L_MM - T_MM, A_MM), (L_MM - T_MM, R_MM), (T_MM, R_MM),
                  (T_MM, A_MM), (0, A_MM)], ["None", "None", "PEC", "PEC", "PEC", "PEC", "PEC", "None"]),
    }
    pts, bcs = shapes[name]
    return _polygon([(float(z), float(r)) for z, r in pts], bcs, h)


def _sleeve(h=2.5):
    """軸側が真空、外側が ε_r = 2.5 の 2 領域の導波管セル（P_flow の 1/ε_r の重み）."""
    a, b = 30.0, R_MM
    pts = [(0.0, 0.0), (L_MM, 0.0), (L_MM, a), (0.0, a), (L_MM, b), (0.0, b)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name="None"),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="None"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name="None"),
            Segment(id=4, type="line", point_indices=[2, 4], bc_name="None"),
            Segment(id=5, type="line", point_indices=[4, 5], bc_name="PEC"),
            Segment(id=6, type="line", point_indices=[5, 3], bc_name="None")]
    loops = [Loop(id=0, segment_ids=[0, 1, 2, 3]), Loop(id=1, segment_ids=[4, 5, 6, 2])]
    regions = [Region(id=0, name="Vac", outer_loop_id=0, material_tag="vacuum"),
               Region(id=1, name="Sleeve", outer_loop_id=1, material_tag="diel", eps_r=2.5)]
    return _polygon(pts, None, h, regions=regions, loops=loops, segs=segs)


@pytest.fixture(scope="module")
def mesh_of(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tm0_vg")
    cache = {}

    def make(name, order=2):
        if (name, order) not in cache:
            path = folder / f"{name}_{order}.msh"
            export_msh_multi_region(_sleeve() if name == "sleeve" else _shape(name), path, mesh_order=order, verbose=0)
            cache[name, order] = load_mesh(str(path), order)
        return cache[name, order]

    return make


def _solve(mesh, phases, eps_r=None, modes=2):
    table = None if eps_r is None else {"vacuum": {"eps_r": 1.0, "mu_r": 1.0}, "diel": {"eps_r": 2.5, "mu_r": 1.0}}
    res = solve_tm0_traveling(mesh, num_modes=modes, phase_shifts=phases, material_table=table)
    cls = classify_boundaries(mesh.physical_groups, mesh.nodes)
    eps_elem = None
    if eps_r is not None:
        from axicavity_fem.shared.material_resolver import build_eps_r_per_element
        eps_elem = build_eps_r_per_element(mesh, table)
    return res, compute_tm0_parameters(res, cls, 5.8e7, 1.0, n_scan=400, eps_r_per_element=eps_elem), eps_elem


def _vg_and_derivative(mesh, eps_r=None, modes=2):
    """(post の v_g/c, L dω/dθ/c) をモードごとに."""
    phases = (THETA - DELTA, THETA, THETA + DELTA)
    res, post, _ = _solve(mesh, phases, eps_r, modes)
    out = []
    for m in range(modes):
        f = [res.phase_results[p]["frequencies"][m] for p in phases]
        fd = (L_MM * 1e-3) * 2 * np.pi * (f[2] - f[0]) * 1e9 / np.deg2rad(2 * DELTA) / C0
        out.append((post.per_phase[THETA][m].v_group_c, fd))
    return out


@pytest.mark.parametrize("name", ["knife", "foil"])
def test_plane_through_a_sharp_tip_gives_d_omega_d_theta(mesh_of, name):
    for vg, fd in _vg_and_derivative(mesh_of(name)):
        assert vg == pytest.approx(fd, rel=2e-4)          # 3.0.1: −29%（刃型）、−25%（箔）on 2.5 mm


def test_tip_on_the_plane_agrees_with_the_same_structure_cut_at_mid_cell(mesh_of):
    on_plane = _vg_and_derivative(mesh_of("knife"))
    mid = _vg_and_derivative(mesh_of("knife_mid"))
    for (vg_a, _), (vg_b, _) in zip(on_plane, mid):
        assert vg_a == pytest.approx(vg_b, rel=0.01)      # メッシュが違うだけ（実測 0.3%）


def test_uniform_waveguide_matches_analytic(mesh_of):
    mesh = mesh_of("plain")
    beta = np.deg2rad(THETA) / (L_MM * 1e-3)
    kc = jn_zeros(0, 1)[0] / (R_MM * 1e-3)
    (vg, fd), _ = _vg_and_derivative(mesh)
    assert vg == pytest.approx(beta / np.hypot(kc, beta), rel=1e-4)   # TM01: v_g = cβ/k（3.0.1 の線積分は +1.0e-3）


def test_volume_and_line_agree_where_the_line_is_accurate(mesh_of):
    mesh = mesh_of("knife_mid")
    res, post, _ = _solve(mesh, (THETA,), modes=1)
    u = post.normalized_eigenvectors[THETA][0]
    omega = 2 * np.pi * res.phase_results[THETA]["frequencies"][0] * 1e9
    volume = tm0_p_flow_volume(u, mesh.nodes, mesh.elements, 2, omega)
    line = tm0_p_flow_zmin(u, mesh.nodes, mesh.elements, 2, omega)
    assert volume == pytest.approx(line, rel=1e-3)
    assert post.per_phase[THETA][0].p_flow == pytest.approx(volume, rel=1e-12)


def test_dielectric_regions_are_weighted_by_one_over_eps_r(mesh_of):
    for vg, fd in _vg_and_derivative(mesh_of("sleeve"), eps_r=2.5):
        assert vg == pytest.approx(fd, rel=2e-4)


def test_first_order_elements(mesh_of):
    # 1 次要素では L dω/dθ との一致は 2 次ほど良くない（h² で縮む。2.5 mm で +1.5e-3・−4.4e-3、3.0.1 は −52%・−56%。
    # 一様な導波管では −2.8e-3・−1.1e-2 で、こちらは線積分の方が近い）
    for vg, fd in _vg_and_derivative(mesh_of("knife", order=1)):
        assert vg == pytest.approx(fd, rel=1.2e-2)


@pytest.mark.parametrize("theta", [0.0, 180.0])
def test_zero_and_pi_have_no_power_flow(mesh_of, theta):
    res, post, _ = _solve(mesh_of("knife"), (theta,), modes=2)
    for mp in post.per_phase[theta]:
        assert abs(mp.v_group_c) < 1e-8
