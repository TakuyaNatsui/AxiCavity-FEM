"""細い内導体の HOM の壁損失（3.0.2）.

FEM の節点の未知数は rE_θ で、要素の中では rE_θ が形状関数で補間される。3.0.1 までの post と場の再構成は、節点で
E_θ = rE_θ/r に直してから補間していたので、要素の中で r が大きく変わる所（半径が要素の大きさより小さい内導体の上の要素）で
FEM の場と違い、壁損失が大きく出た（a = 2 mm、外半径 40 mm、h = 5 mm の同軸セルの TE11 で Q −49%）。

解析解: 同軸導波管の TE_n1・TM_n1（ベッセル関数の交差積の根 k_c）。一様な導波管の周期セルの Q = ωU/P_loss は
単位長あたりの ωW'/P' に等しい（W' = (μ0/2)∫|H|² dA、P' = (R_s/2)∮|H_t|² dl）。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import jv, jvp, yv, yvp

pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.field_recon import HOMFieldReconstructor  # noqa: E402
from axicavity_fem.fem_hom.post_process import compute_hom_parameters, get_pec_edges  # noqa: E402
from axicavity_fem.fem_hom.solver import solve_hom_traveling  # noqa: E402
from axicavity_fem.shared.constants import C0, EPS0, MU0  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh_hom  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

A_MM, B_MM, L_MM, THETA, SIGMA = 2.0, 40.0, 35.0, 120.0, 5.8e7
A, B, L = A_MM * 1e-3, B_MM * 1e-3, L_MM * 1e-3
BETA = np.deg2rad(THETA) / L
MODES = [("TE", 1), ("TM", 1), ("TE", 2)]


def _kc(kind, n):
    if kind == "TM":
        f = lambda k: jv(n, k * A) * yv(n, k * B) - jv(n, k * B) * yv(n, k * A)  # noqa: E731
    else:
        f = lambda k: jvp(n, k * A) * yvp(n, k * B) - jvp(n, k * B) * yvp(n, k * A)  # noqa: E731
    ks = np.linspace(0.05 / B, 40.0 / (B - A), 40000)
    v = f(ks)
    i = np.nonzero(v[:-1] * v[1:] < 0)[0][0]
    return brentq(f, ks[i], ks[i + 1])


def _analytic(kind, n):
    """(f [GHz], Q) of the TE_n1 / TM_n1 coaxial mode at β = θ/L."""
    kc = _kc(kind, n)
    k = np.hypot(kc, BETA)
    omega = k * C0
    rs = np.sqrt(omega * MU0 / (2 * SIGMA))
    if kind == "TE":
        Z = lambda r: jv(n, kc * r) * yvp(n, kc * A) - yv(n, kc * r) * jvp(n, kc * A)  # noqa: E731
        dZ = lambda r: kc * (jvp(n, kc * r) * yvp(n, kc * A) - yvp(n, kc * r) * jvp(n, kc * A))  # noqa: E731
        h2 = lambda r: Z(r) ** 2 + (BETA / kc ** 2) ** 2 * dZ(r) ** 2 + (BETA * n / (kc ** 2 * r)) ** 2 * Z(r) ** 2  # noqa: E731
        wall = lambda r: Z(r) ** 2 * (1 + (BETA * n / (kc ** 2 * r)) ** 2)  # noqa: E731
    else:
        W = lambda r: jv(n, kc * r) * yv(n, kc * A) - yv(n, kc * r) * jv(n, kc * A)  # noqa: E731
        dW = lambda r: kc * (jvp(n, kc * r) * yv(n, kc * A) - yvp(n, kc * r) * jv(n, kc * A))  # noqa: E731
        c = omega * EPS0 / kc ** 2
        h2 = lambda r: c ** 2 * (dW(r) ** 2 + (n / r) ** 2 * W(r) ** 2)  # noqa: E731
        wall = lambda r: c ** 2 * dW(r) ** 2  # noqa: E731
    energy = 0.5 * MU0 * np.pi * quad(lambda r: h2(r) * r, A, B, limit=400, epsrel=1e-12)[0]
    loss = 0.5 * rs * np.pi * (wall(A) * A + wall(B) * B)
    return omega / (2e9 * np.pi), omega * energy / loss


@pytest.fixture(scope="module")
def coax(tmp_path_factory):
    folder = tmp_path_factory.mktemp("thin_coax")
    out = {}
    for h in (5.0, 2.0):
        pts = [(0.0, A_MM), (L_MM, A_MM), (L_MM, B_MM), (0.0, B_MM)]
        segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="PEC"),
                Segment(id=1, type="line", point_indices=[1, 2], bc_name="None"),
                Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
                Segment(id=3, type="line", point_indices=[3, 0], bc_name="None")]
        geom = MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                                   regions=[Region(id=0, name="Cell", outer_loop_id=0)], unit="mm", mesh_size=h)
        path = folder / f"coax_h{h:g}.msh"
        export_msh_multi_region(geom, path, mesh_order=2, verbose=0)
        out[h] = path
    return out


def _mode(coax, h, kind, n):
    f_ref, q_ref = _analytic(kind, n)
    res = solve_hom_traveling(load_mesh_hom(str(coax[h]), n, 2), num_modes=4, phase_shifts=(THETA,),
                              target_freq_ghz=f_ref)
    modes = res.periodic[THETA]
    m = int(np.argmin(np.abs(modes.frequencies - f_ref)))
    assert modes.frequencies[m] == pytest.approx(f_ref, rel=1e-4)
    return res, m, q_ref


# 実測（Q/解析解 − 1）: h = 5 mm で TE11 +3.8%、TM11 +4.8%、TE21 −0.55%、h = 2 mm で +1.2%、+1.7%、−0.09%
# （3.0.1: −49%、−7.1%、−1.5% と −17%、−0.6%、−0.3%）。誤差はどれも h とともに縮む。
LIMITS = {5.0: {("TE", 1): 0.06, ("TM", 1): 0.07, ("TE", 2): 0.012},
          2.0: {("TE", 1): 0.025, ("TM", 1): 0.03, ("TE", 2): 0.003}}


@pytest.mark.parametrize("h", [5.0, 2.0])
@pytest.mark.parametrize("kind, n", MODES, ids=["TE11", "TM11", "TE21"])
def test_q_of_a_thin_inner_conductor_matches_analytic(coax, h, kind, n):
    res, m, q_ref = _mode(coax, h, kind, n)
    q = compute_hom_parameters(res, conductivity=SIGMA).per_phase[THETA][m].q_factor
    assert abs(q / q_ref - 1) < LIMITS[h][kind, n]


@pytest.mark.parametrize("kind, n", MODES, ids=["TE11", "TM11", "TE21"])
def test_stored_energy_is_the_energy_of_the_fem_field(coax, kind, n):
    """直線の要素だけのメッシュでは ½ε₀·2π∫|E|² r dA は M 行列そのもの（xᴴMx）. 3.0.1 は TE11 で 3.9e-4 ずれた."""
    res, m, _ = _mode(coax, 5.0, kind, n)
    vec = res.periodic[THETA].eigenvectors[m]
    u_m = 0.5 * EPS0 * 2 * np.pi * np.real(np.vdot(vec, res.M_global @ vec))
    u = compute_hom_parameters(res, conductivity=SIGMA).per_phase[THETA][m].stored_energy
    assert u == pytest.approx(u_m, rel=1e-12)


@pytest.mark.parametrize("kind, n", [("TE", 1), ("TM", 1)], ids=["TE11", "TM11"])
def test_wall_loss_equals_the_wall_integral_of_the_reconstructed_h(coax, kind, n):
    """場の再構成（書き出し・図・3D）の H も同じ補間: 壁の上の |H_t|² の 3 点 Gauss 積分が post の P_loss と一致する."""
    res, m, _ = _mode(coax, 5.0, kind, n)
    modes = res.periodic[THETA]
    omega = 2 * np.pi * modes.frequencies[m] * 1e9
    recon = HOMFieldReconstructor(res.simplices, res.vertices, res.edge_index_map, 2, n, "traveling")
    recon.load_mode(modes.eigenvectors[m], modes.frequencies[m])
    total = 0.0
    for elem, k in get_pec_edges(res.simplices, res.edge_index_map, res.pec_loss_edge_indices):
        corner = res.simplices[elem][:3]
        p1, p2 = res.vertices[corner[k]], res.vertices[corner[(k + 1) % 3]]
        length = np.linalg.norm(p2 - p1)
        t = (p2 - p1) / length
        for xi, w in ((-np.sqrt(0.6), 5 / 9), (0.0, 8 / 9), (np.sqrt(0.6), 5 / 9)):
            z, r = p1 + (xi + 1) / 2 * (p2 - p1)
            a, b = (recon.calculate_fields(z, r, ph, elem_idx=elem) for ph in (0.0, 90.0))
            amp = {key: a[key] - 1j * b[key] for key in ("Hz", "Hr", "H_theta")}
            h_t2 = abs(amp["Hz"] * t[0] + amp["Hr"] * t[1]) ** 2 + abs(amp["H_theta"]) ** 2
            total += h_t2 * r * 0.5 * w * length
    direct = np.pi * np.sqrt(omega * MU0 / (2 * SIGMA)) * total
    p_loss = compute_hom_parameters(res, conductivity=SIGMA).per_phase[THETA][m].p_loss
    assert p_loss == pytest.approx(direct, rel=1e-9)
