"""HOM の低いモード（3.0.2）.

3.0.1 までは、定在波で c/(20 r_max)、進行波で c/(2√1000 r_max) より低いモードを偽モードとして捨てていたので、
予測周波数を与えても出なかった（誘電体を多く含む空洞、リエントラント空洞）。偽モード（E 場の定式化の勾配場、k² = 0）の
固有値は丸め誤差の大きさなので、閾値を自動シフトの 1e-6 倍に下げた。また予測周波数が最低次よりずっと低いと σ の近くが
勾配場で埋まり、実モードが 1 本も返らないことがあった（真空のピルボックスの n = 1 に 0.2 GHz）。そのときは σ/2 より上を
解き直して足す。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jn_zeros, jnp_zeros

pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.solver import _spurious_threshold, solve_hom_standing, solve_hom_traveling  # noqa: E402
from axicavity_fem.fem_tm0.solver import solve_tm0_standing  # noqa: E402
from axicavity_fem.shared.constants import C0  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh, load_mesh_hom  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

R_MM, L_MM, H_MM, EPS = 40.0, 35.0, 4.0, 400.0
R, L = R_MM * 1e-3, L_MM * 1e-3
OLD_STANDING = C0 / (20 * R) / 1e9              # 3.0.1 の定在波の閾値 0.375 GHz
OLD_TRAVELING = C0 / (2 * np.sqrt(1000) * R) / 1e9


def _rect(end_bc, eps_r):
    pts = [(0.0, 0.0), (L_MM, 0.0), (L_MM, R_MM), (0.0, R_MM)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name=end_bc),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name=end_bc)]
    material = "vacuum" if eps_r == 1.0 else "diel"
    return MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                               regions=[Region(id=0, name="Cell", outer_loop_id=0, material_tag=material, eps_r=eps_r)],
                               unit="mm", mesh_size=H_MM)


def _reentrant(gap_mm, post_mm=10.0, h_mm=2.0):
    """軸の上の柱（半径 post_mm）と端面の隙間 gap_mm. 最低次は隙間の容量で決まる低いモード."""
    pts = [(0.0, post_mm), (40.0 - gap_mm, post_mm), (40.0 - gap_mm, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]
    bcs = ["PEC", "PEC", "None", "PEC", "PEC", "PEC"]
    segs = [Segment(id=i, type="line", point_indices=[i, (i + 1) % 6], bc_name=b) for i, b in enumerate(bcs)]
    return MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=list(range(6)))],
                               regions=[Region(id=0, name="Cav", outer_loop_id=0)], unit="mm", mesh_size=h_mm)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hom_low_modes")
    out = {}
    for key, geom in {("PEC", EPS): _rect("PEC", EPS), ("None", EPS): _rect("None", EPS),
                      ("PEC", 1.0): _rect("PEC", 1.0), "reentrant": _reentrant(0.1)}.items():
        path = folder / f"{'_'.join(map(str, key)) if isinstance(key, tuple) else key}.msh"
        export_msh_multi_region(geom, path, mesh_order=2, verbose=0)
        out[key] = path
    return out


def _table(eps_r):
    return None if eps_r == 1.0 else {"diel": {"eps_r": eps_r, "mu_r": 1.0, "tan_delta": 0.0}}


def _pillbox(n, eps_r, count):
    """ピルボックスの n の TM_nmp・TE_nmp（n = 0 の HOM は TM 型だけ）の低い順 [GHz]."""
    out = []
    for m in (1, 2):
        for p in (0, 1, 2):
            out.append(np.hypot(jn_zeros(n, m)[-1] / R, p * np.pi / L))
            if n > 0 and p > 0:
                out.append(np.hypot(jnp_zeros(n, m)[-1] / R, p * np.pi / L))
    return np.sort(np.asarray(out) * C0 / (2 * np.pi * np.sqrt(eps_r)) / 1e9)[:count]


def _waveguide(n, eps_r, theta_deg, count):
    """導波管の周期セル（長さ L、位相 θ と空間高調波 θ − 360°）の TM_nm・TE_nm [GHz]."""
    out = []
    for beta in (np.deg2rad(theta_deg) / L, np.deg2rad(theta_deg - 360.0) / L):
        for m in (1, 2):
            out.append(np.hypot(jn_zeros(n, m)[-1] / R, beta))
            if n > 0:
                out.append(np.hypot(jnp_zeros(n, m)[-1] / R, beta))
    return np.sort(np.asarray(out) * C0 / (2 * np.pi * np.sqrt(eps_r)) / 1e9)[:count]


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("target", [0.2, 0.01])       # 0.01: 最低次の 1/14。σ の近くは勾配場だけ（解き直しの経路）
def test_dielectric_pillbox_returns_modes_below_the_old_threshold(meshes, n, target):
    mesh = load_mesh_hom(str(meshes["PEC", EPS]), n, 2)
    f = solve_hom_standing(mesh, num_modes=4, material_table=_table(EPS), target_freq_ghz=target).normal.frequencies
    ref = _pillbox(n, EPS, 4)
    assert ref[0] < OLD_STANDING                          # 3.0.1 では出なかったモード
    np.testing.assert_allclose(f, ref, rtol=2e-3)


@pytest.mark.parametrize("target", [0.1, 0.01])
def test_dielectric_waveguide_cell_returns_low_traveling_modes(meshes, target):
    mesh = load_mesh_hom(str(meshes["None", EPS]), 1, 2)
    res = solve_hom_traveling(mesh, num_modes=4, phase_shifts=(120.0,), material_table=_table(EPS),
                              target_freq_ghz=target)
    np.testing.assert_allclose(res.periodic[120.0].frequencies, _waveguide(1, EPS, 120.0, 4), rtol=2e-3)


def test_low_target_in_vacuum_returns_the_lowest_modes_and_no_spurious_ones(meshes):
    """予測周波数が最低次の 1/20 でも、周波数 0 の偽モードではなく最低次から返る（3.0.1 は 0 GHz の解を返した）."""
    mesh = load_mesh_hom(str(meshes["PEC", 1.0]), 1, 2)
    res = solve_hom_standing(mesh, num_modes=4, target_freq_ghz=0.2)
    np.testing.assert_allclose(res.normal.frequencies, _pillbox(1, 1.0, 4), rtol=2e-3)
    assert np.all(res.normal.eigenvalues > _spurious_threshold(mesh.vertices))


def test_without_target_the_usual_modes_are_unchanged(meshes):
    mesh = load_mesh_hom(str(meshes["PEC", 1.0]), 1, 2)
    f = solve_hom_standing(mesh, num_modes=4).normal.frequencies
    assert np.all(f > OLD_STANDING)                       # 閾値の変更は普通の空洞の結果に効かない
    np.testing.assert_allclose(f, _pillbox(1, 1.0, 4), rtol=2e-3)


def test_reentrant_cavity_fundamental_agrees_with_tm0(meshes):
    f_tm0 = solve_tm0_standing(load_mesh(str(meshes["reentrant"]), 2), num_modes=2, target_freq_ghz=0.05).frequencies[0]
    assert f_tm0 < OLD_STANDING
    mesh = load_mesh_hom(str(meshes["reentrant"]), 0, 2)
    for target in (None, 0.05):
        f = solve_hom_standing(mesh, num_modes=2, target_freq_ghz=target).normal.frequencies
        assert f[0] == pytest.approx(f_tm0, rel=0.04)     # 隙間が 1 要素なので 2 つの定式化の差（h = 1 mm で 1.1%）
