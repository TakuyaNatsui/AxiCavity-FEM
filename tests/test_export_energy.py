"""書き出した場の規格化がファイルから分かること: 蓄積エネルギーと損失（4.0.2）.

4.0.1 まではファイルに倍率（``scale_factor``）しか無く、倍率 1 の固有ベクトルの大きさが分からないので規格化が読めなかった。

照合は書き出した場の積分と解析解だけで行い、post の値は使わない:
- U = ½ε₀ε_r∫|E|²dV（書き出した面内の場）
- P_wall = π Rs ∫|H_tan|² r dl（書き出した壁の上の場）
- P_diel = ωU·tanδ（一様な誘電体）、P_total = P_wall + P_diel
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

pytest.importorskip("gmsh")
h5py = pytest.importorskip("h5py")

from export_helpers import (  # noqa: E402
    EPS, PILL_L_MM, PILL_R_MM, TARGET, THETA, WG_L_MM, WG_R_MM, X01, X11, _closest_mode, _edit_h5, _energies, _line,
    _rect_geom, _rs, _solve_post, _wall_power)

from axicavity_fem.cli.main import cli_main  # noqa: E402
from axicavity_fem.reports.export_fields import export_fields  # noqa: E402
from axicavity_fem.shared.constants import C0, EPS0, MU0  # noqa: E402

KEYS = ("stored_energy_J", "wall_loss_W", "dielectric_loss_W", "total_loss_W")
R, L = PILL_R_MM * 1e-3, PILL_L_MM * 1e-3


@pytest.fixture(scope="module")
def pillbox(tmp_path_factory):
    return _solve_post(tmp_path_factory.mktemp("pillbox"), _rect_geom(PILL_L_MM, PILL_R_MM, "PEC", 4.0))


@pytest.fixture(scope="module")
def waveguide(tmp_path_factory):
    return _solve_post(tmp_path_factory.mktemp("waveguide"), _rect_geom(WG_L_MM, WG_R_MM, "None", 2.0),
                       extra=("-p", f"{THETA:g}"))


def _area(proc, tmp_path, mode, length=L, radius=R, **kw):
    return export_fields(str(proc), str(tmp_path / "area"), mode=mode, shape="area", z_range=(0.0, length),
                         r_range=(0.0, radius), nz=201, nr=101, fmt="h5", **kw)


def _txt_header(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line[2:].split(" = ", 1) for line in lines if line.startswith("# ") and " = " in line)


@pytest.mark.parametrize("scaling", [{"scale_to_power": TARGET}, {"scale": 2.0}, {}], ids=["power", "scale", "raw"])
def test_tm0_standing_energy_and_loss_of_the_written_field(pillbox, tmp_path, scaling):
    k, omega = _closest_mode(pillbox, X01 * C0 / R)
    area = _area(pillbox, tmp_path, k, **scaling)
    meta = area["_meta"]
    u_e, u_h = _energies(area)
    assert meta["stored_energy_J"] == pytest.approx(u_e, rel=1e-3, abs=0)
    assert meta["stored_energy_J"] == pytest.approx(u_h, rel=1e-3, abs=0)
    walls = _pill_walls_with(pillbox, tmp_path, k, scaling)
    assert meta["wall_loss_W"] == pytest.approx(sum(_wall_power(d, omega) for d in walls), rel=1e-3, abs=0)
    q = omega * MU0 * R * L / (2 * _rs(omega) * (R + L))
    assert omega * meta["stored_energy_J"] / meta["total_loss_W"] == pytest.approx(q, rel=1e-3)
    assert meta["dielectric_loss_W"] == 0.0
    if "scale_to_power" in scaling:
        assert meta["wall_loss_W"] == pytest.approx(TARGET, rel=1e-12)
        assert meta["scale_to_power_W"] == TARGET and "wall loss" in meta["normalization"]
    else:
        assert "scale_to_power_W" not in meta and "scale_factor" in meta["normalization"]


def _pill_walls_with(proc, tmp_path, k, scaling):
    kw = {"scale_to_power": None, **scaling}
    return [_line(proc, tmp_path, p1, p2, k, **kw)
            for p1, p2 in (((0.0, R), (L, R)), ((0.0, 0.0), (0.0, R)), ((L, 0.0), (L, R)))]


def test_both_files_hold_the_same_values(pillbox, tmp_path, capsys):
    """h5 の属性と txt のヘッダ（CLI から）。どの形状（area / line / axis）でも値は同じ（点の取り方によらない）."""
    seen = []
    for shape, extra in (("area", ["--nz", "3", "--nr", "3"]), ("axis", ["--npts", "3"]),
                         ("line", ["--p1", "0,0", "--p2", f"0,{R}", "--npts", "3"])):
        out = tmp_path / shape
        assert cli_main(["export", "--type", "tm0", "-i", str(pillbox), "-o", str(out), "--shape", shape,
                         "--scale-to-power", "250", "--format", "both", *extra]) == 0
        with h5py.File(str(out) + ".h5", "r") as f:
            attrs = {key: float(f.attrs[key]) for key in KEYS}
            assert f.attrs["energy_note"].isascii() and float(f.attrs["scale_to_power_W"]) == 250.0
        header = _txt_header(out.with_suffix(".txt"))
        assert {key: float(header[key]) for key in KEYS} == pytest.approx(attrs, rel=1e-12)
        assert header["normalization"] and header["energy_note"]
        np.loadtxt(out.with_suffix(".txt"))                       # ヘッダが増えても数値の表として読める
        seen.append(attrs)
    assert seen[0] == seen[1] == seen[2]
    assert seen[0]["wall_loss_W"] == pytest.approx(250.0, rel=1e-12)
    assert "P_total=" in capsys.readouterr().out


def test_tm0_traveling(waveguide, tmp_path):
    """進行波: U は複素振幅の時間平均。瞬時値で書いても U と損失は変わらない."""
    radius, length = WG_R_MM * 1e-3, WG_L_MM * 1e-3
    k, omega = _closest_mode(waveguide, np.hypot(X01 / radius, np.radians(THETA) / length) * C0, theta=THETA)
    kw = dict(length=length, radius=radius, phase=THETA, scale=3.0)
    area = _area(waveguide, tmp_path, k, **kw)
    u_e, u_h = _energies(area)
    assert area["_meta"]["stored_energy_J"] == pytest.approx(u_e, rel=1e-3, abs=0)
    assert area["_meta"]["stored_energy_J"] == pytest.approx(u_h, rel=1e-3, abs=0)
    side = _line(waveguide, tmp_path, (0.0, radius), (length, radius), k, phase=THETA, scale_to_power=None, scale=3.0)
    assert side["_meta"]["wall_loss_W"] == pytest.approx(_wall_power(side, omega), rel=1e-3, abs=0)
    instant = _line(waveguide, tmp_path, (0.0, radius), (length, radius), k, phase=THETA, scale_to_power=None,
                    scale=3.0, instant=True, time_phase=40.0)
    assert {key: instant["_meta"][key] for key in KEYS} == {key: side["_meta"][key] for key in KEYS}


def test_hom_tm110(tmp_path):
    """HOM の n = 1: 値は e^{jnφ} の場（全周で一様な |E|、|H|）のもの。TM110 で場の積分と Q の解析解に照らす."""
    proc = _solve_post(tmp_path / "m", _rect_geom(PILL_L_MM, PILL_R_MM, "PEC", 4.0), solver="hom",
                       extra=("--az-order", "1"))
    k, omega = _closest_mode(proc, X11 * C0 / R, n=1)
    kw = dict(solver_type="hom", n=1, npts=2001, scale_to_power=None, scale=2.0)
    side = _line(proc, tmp_path, (EPS, R - EPS), (L - EPS, R - EPS), k, **kw)
    ends = [_line(proc, tmp_path, (z, 1e-5), (z, R - EPS), k, **kw) for z in (EPS, L - EPS)]
    meta = side["_meta"]
    power = (_wall_power(side, omega, ("Hz", "H_theta"))
             + sum(_wall_power(d, omega, ("Hr", "H_theta")) for d in ends))
    assert meta["wall_loss_W"] == pytest.approx(power, rel=1e-3, abs=0)
    area = export_fields(str(proc), str(tmp_path / "area"), solver_type="hom", n=1, mode=k, shape="area", scale=2.0,
                         z_range=(EPS, L - EPS), r_range=(1e-6, R - EPS), nz=61, nr=121, fmt="h5")
    r, z = area["r_vec"], area["z_vec"]
    e2 = area["Ez"] ** 2 + area["Er"] ** 2 + area["E_theta"] ** 2
    u_e = 0.5 * EPS0 * trapezoid(trapezoid(e2 * 2 * np.pi * r, x=r, axis=1), x=z)
    assert meta["stored_energy_J"] == pytest.approx(u_e, rel=1e-3, abs=0)
    # Q の差は壁損失のメッシュの誤差（h = 4 / 2.5 / 1.5 mm で −0.35 / −0.15 / −0.05%）
    q = omega * MU0 * R * L / (2 * _rs(omega) * (R + L))
    assert omega * meta["stored_energy_J"] / meta["wall_loss_W"] == pytest.approx(q, rel=5e-3)
    assert "cos(n*phi)" in meta["energy_note"]


@pytest.mark.parametrize("solver", ["tm0", "hom"])
def test_dielectric_loss(tmp_path, solver):
    """一様な誘電体: P_diel = ωU·tanδ。目標壁損失は壁だけの値なので、合計はそれより大きい."""
    eps_r, tand = 4.0, 1e-3
    geom = _rect_geom(PILL_L_MM, PILL_R_MM, "PEC", 5.0, eps_r=eps_r, material="diel")
    geom.regions[0].tan_delta = tand
    n, zero = (0, X01) if solver == "tm0" else (1, X11)
    extra = ("--target-freq", f"{zero * C0 / (R * 2) / (2e9 * np.pi):.4f}")
    proc = _solve_post(tmp_path / "m", geom, solver=solver, extra=extra + (("--az-order", "1") if n else ()))
    k, omega = _closest_mode(proc, zero * C0 / (R * np.sqrt(eps_r)), n=n)
    meta = export_fields(str(proc), str(tmp_path / "x"), mode=k, n=n, shape="axis", npts=3, scale_to_power=TARGET,
                         fmt="h5")["_meta"]
    assert meta["wall_loss_W"] == pytest.approx(TARGET, rel=1e-9)
    assert meta["dielectric_loss_W"] == pytest.approx(omega * meta["stored_energy_J"] * tand, rel=1e-6)
    assert meta["total_loss_W"] == pytest.approx(meta["wall_loss_W"] + meta["dielectric_loss_W"], rel=1e-12)


def test_without_post_only_the_energy_is_known(pillbox, tmp_path):
    """post をしていない h5: U は書き、損失（導電率が要る）は nan."""
    bare = _edit_h5(pillbox, tmp_path / "np.h5", lambda f: f.__delitem__("post_process"))
    kw = dict(shape="axis", npts=3, fmt="both")
    without = export_fields(str(bare), str(tmp_path / "a"), **kw)["_meta"]
    with_post = export_fields(str(pillbox), str(tmp_path / "b"), **kw)["_meta"]
    assert without["stored_energy_J"] == with_post["stored_energy_J"] > 0
    assert all(np.isnan(without[key]) for key in KEYS[1:]) and not np.isnan(with_post["total_loss_W"])
    assert _txt_header(tmp_path / "a.txt")["wall_loss_W"] == "nan"
