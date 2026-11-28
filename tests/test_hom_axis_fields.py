"""HOM の軸のそばの場（3.0.2）: 書き出し・場の図・ダブルクリックの値.

- 要素の中の E_θ は rE_θ の補間/r。軸の両端の節点は固定しないことがあり、その DOF の丸めの値で E_θ が軸のそばで 1/r で
  大きくなった（r = 10 nm で最大値の 19 倍）→ 表示では軸上の rE_θ を 0 にする。
- 軸に接する要素の H_z（n ≥ 1）と H_r（n ≥ 2）は正則性 H_z ∝ rⁿ、H_r ∝ rⁿ⁻¹ で縮め、n = 1 の H_r は軸上の値と r² で結ぶ。

解析解: 一様な導波管の周期セル（R 40、L 35 mm、θ = 120°、2 mm メッシュ）。各成分の r の形（定数倍を除く）を、軸から離れた r0 での値で
合わせ、複素数の差を最大の |E|・|H| に対する比で見る。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.field_recon import HOMFieldReconstructor  # noqa: E402
from axicavity_fem.fem_hom.solver import solve_hom_traveling  # noqa: E402
from axicavity_fem.shared.constants import C0  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh_hom  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

L_MM, R_MM, THETA = 35.0, 40.0, 120.0
R0 = 12e-3
ZS = np.linspace(0.3e-3, 34.7e-3, 41)


def _profiles(kind, n):
    if kind == "TM":
        return {"Hz": lambda x: 0.0 * x, "Hr": lambda x: n * jv(n, x) / x, "E_theta": lambda x: n * jv(n, x) / x}
    return {"Hz": lambda x: jv(n, x), "Hr": lambda x: jvp(n, x), "E_theta": lambda x: jvp(n, x)}


@pytest.fixture(scope="module")
def waveguide(tmp_path_factory):
    pts = [(0.0, 0.0), (L_MM, 0.0), (L_MM, R_MM), (0.0, R_MM)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name="None"),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name="None")]
    geom = MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                               regions=[Region(id=0, name="Cell", outer_loop_id=0)], unit="mm", mesh_size=2.0)
    path = tmp_path_factory.mktemp("axis_fields") / "wg.msh"
    export_msh_multi_region(geom, path, mesh_order=2, verbose=0)
    return str(path)


def _recon(path, kind, n):
    x = float(jn_zeros(n, 1)[0] if kind == "TM" else jnp_zeros(n, 1)[0])
    kc, beta = x / (R_MM * 1e-3), np.deg2rad(THETA) / (L_MM * 1e-3)
    f_ref = np.hypot(kc, beta) * C0 / (2e9 * np.pi)
    res = solve_hom_traveling(load_mesh_hom(path, n, 2), num_modes=3, phase_shifts=(THETA,), target_freq_ghz=f_ref)
    modes = res.periodic[THETA]
    i = int(np.argmin(np.abs(modes.frequencies - f_ref)))
    recon = HOMFieldReconstructor(res.simplices, res.vertices, res.edge_index_map, 2, n, "traveling")
    return recon.load_mode(modes.eigenvectors[i], modes.frequencies[i]), kc


def _errors(recon, kc, kind, n, key, radii):
    """r ごとの、z 全体での最大の複素数の差（最大の |E| か |H| に対する比）."""
    prof = _profiles(kind, n)[key]
    ref = [recon._complex_fields(z, R0) for z in ZS]
    group = ("Er", "E_theta", "Ez") if key.startswith("E") else ("Hr", "H_theta", "Hz")
    peak = max(max(abs(c[k]) for k in group) for c in ref)
    out = []
    for r in radii:
        worst = 0.0
        for z, c0 in zip(ZS, ref):
            want = c0[key] * prof(kc * r) / prof(kc * R0) if key != "Hz" or kind == "TE" else 0.0
            worst = max(worst, abs(recon._complex_fields(z, r)[key] - want) / peak)
        out.append(worst)
    return np.array(out)


@pytest.mark.parametrize("kind, n", [("TM", 1), ("TE", 1), ("TM", 2)], ids=["TM11", "TE11", "TM21"])
def test_e_theta_does_not_blow_up_next_to_the_axis(waveguide, kind, n):
    recon, kc = _recon(waveguide, kind, n)
    errors = _errors(recon, kc, kind, n, "E_theta", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    assert np.all(errors < 0.01), errors          # 実測 0.2% 以下（軸上の rE_θ を 0 にしないと r = 10 nm で 19 倍）


@pytest.mark.parametrize("kind", ["TM", "TE"])
def test_n1_hr_next_to_the_axis(waveguide, kind):
    recon, kc = _recon(waveguide, kind, 1)
    errors = _errors(recon, kc, kind, 1, "Hr", [1e-4, 2e-4, 3e-4, 5e-4])
    assert np.all(errors < 0.03), errors          # 実測 2.0%（TM11）・1.5%（TE11）。r² で結ばないと 4.7%・4.5%（3.0.1 は 2.9%）


@pytest.mark.parametrize("kind, n", [("TE", 1), ("TE", 2), ("TM", 2)], ids=["TE11", "TE21", "TM21"])
def test_hz_next_to_the_axis_follows_regularity(waveguide, kind, n):
    recon, kc = _recon(waveguide, kind, n)
    errors = _errors(recon, kc, kind, n, "Hz", [5e-5, 1e-4, 2e-4, 5e-4, 1e-3])
    assert np.all(errors < 0.02), errors          # 実測 1.8% 以下（縮めないと TE21 で 9%、3.0.1 は 52%）
