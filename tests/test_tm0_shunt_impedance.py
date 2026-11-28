"""TM0 の post の R/Q（走行時間因子なし）・R/Q_eff・T・Z・Z_eff と、3.0.1 までの結果の読み替え.

定義（PHYSICS_AND_CONVENTIONS.md「シャントインピーダンス」）:
    R/Q = V_acc²/(ωU) [Ω]、T = V_eff/V_acc、R/Q_eff = (R/Q)·T²
    Z = V_acc²/(P_loss·L) [Ω/m]、Z_eff = Z·T²（L はメッシュの z の長さ、P_loss は壁損失）
進行波は T を含む R/Q_eff・Z_eff だけを出す。

解析解: ピルボックス TM010（samples/cylinder100mm: 半径 a = 50 mm、長さ L = 100 mm、σ = 5.8e7 S/m）
    E_z = E0 J0(x01 r/a)、V_acc = E0 L、T = |sin(x)/x|（x = ωL/(2βc)）
    U = (ε0/2) E0² π a² L J1(x01)²、Q = (a/δ)/(1 + a/L)
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.special import j1, jn_zeros

from axicavity_fem.cli.summary_txt import render_post_summary
from axicavity_fem.shared.constants import C0, EPS0, MU0
from axicavity_fem.shared.hdf5_io import append_post_process, read_results, upgrade_legacy_post

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SIGMA = 5.8e7


def test_old_r_over_q_is_read_as_the_effective_one():
    old = {"Q": 1e4, "R_over_Q": 100.0, "V_eff": 1.0, "V_acc": 1.2}
    assert upgrade_legacy_post(dict(old)) == {"Q": 1e4, "R_over_Q_eff": 100.0, "V_eff": 1.0, "V_acc": 1.2}
    new = {"R_over_Q": 144.0, "R_over_Q_eff": 100.0, "V_eff": 1.0, "T": 0.83}
    assert upgrade_legacy_post(dict(new)) == new                         # 今の post はそのまま
    hom = {"Q": 1e4, "U_stored": 1e-11}
    assert upgrade_legacy_post(dict(hom)) == hom


def test_old_files_show_the_old_r_over_q_as_r_over_q_eff(tmp_path):
    path = tmp_path / "old.h5"
    with h5py.File(path, "w"):
        pass
    append_post_process(path, {0: {"standing": [{"Q": 1e4, "R_over_Q": 100.0, "V_eff": 1.0, "V_acc": 1.2}],
                                   "traveling": {120.0: [{"Q": 1e4, "R_over_Q": 50.0, "V_eff": 1.0}]}}})
    with h5py.File(path, "r") as f:
        pp = {0: {"standing": [dict(f["post_process/n0/standing/mode_0"].attrs)]}}
    assert "R_over_Q" in pp[0]["standing"][0]                            # ファイルはそのまま
    from axicavity_fem.shared.hdf5_io import _read_post
    with h5py.File(path, "r") as f:
        post = _read_post(f["post_process"])
    assert post[0]["standing"][0]["R_over_Q_eff"] == 100.0 and "R_over_Q" not in post[0]["standing"][0]
    assert post[0]["traveling"][120.0][0]["R_over_Q_eff"] == 50.0


def test_project_results_from_3_0_1_read_the_old_r_over_q_as_r_over_q_eff(tmp_path):
    import json

    from axicavity_fem.gui.io.axiproj import read_result
    folder = tmp_path / "001_tm0-sw"
    folder.mkdir()
    (folder / "job.json").write_text(json.dumps({"kind": "tm0-sw"}), encoding="utf-8")
    (folder / "result.json").write_text(json.dumps({"status": "done", "summary": {"modes": [
        {"n": 0, "phase": None, "index": 0, "f_GHz": 2.3, "Q": 1e4, "R_over_Q": 100.0, "V_eff": 1.0}]}}),
        encoding="utf-8")
    mode = read_result(folder).summary["modes"][0]
    assert mode["R_over_Q_eff"] == 100.0 and "R_over_Q" not in mode


def test_summary_text_lists_the_new_quantities():
    text = render_post_summary({"solver_type": "tm0"}, {0: {"standing": [
        {"frequency_GHz": 2.4, "R_over_Q": 144.0, "R_over_Q_eff": 100.0, "T": 0.8333, "Z": 5e7, "Z_eff": 3.5e7,
         "V_acc": 1.2, "V_eff": 1.0}]}})
    for label in ("R/Q     =", "R/Q_eff =", "T       =", "Z       =", "Z_eff   =", "V_acc   ="):
        assert label in text, label
    assert "ohm/m" in text


@pytest.fixture(scope="module")
def pillbox_post(tmp_path_factory):
    pytest.importorskip("gmsh")
    from axicavity_fem.cli.main import cli_main
    from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region
    from axicavity_fem.shared.multi_region_model import MultiRegionGeometry

    tmp = tmp_path_factory.mktemp("pillbox")
    geom = MultiRegionGeometry.load_json(SAMPLES / "cylinder100mm.gmshproj")
    geom.mesh_size = geom.mesh_size * 0.6
    msh = tmp / "pillbox.msh"
    export_msh_multi_region(geom, msh, mesh_order=2, verbose=0)
    raw, proc = tmp / "raw.h5", tmp / "proc.h5"
    assert cli_main(["solve", "--type", "tm0", "-m", str(msh), "--elem-order", "2", "--num-modes", "4",
                     "-o", str(raw)]) == 0
    assert cli_main(["post", "--type", "tm0", "-i", str(raw), "-o", str(proc), "--cond", str(SIGMA)]) == 0
    data = read_results(proc)
    x01 = jn_zeros(0, 1)[0]
    omega = x01 * C0 / 0.05
    freqs = data["results_by_n"][0]["standing"]["frequencies"]
    k = int(np.argmin(np.abs(np.asarray(freqs) * 2e9 * np.pi - omega)))
    return data["post_process"][0]["standing"][k]


def test_standing_pillbox_matches_analytic(pillbox_post):
    m = pillbox_post
    a, length = 0.05, 0.1
    x01 = jn_zeros(0, 1)[0]
    omega = x01 * C0 / a
    u = (EPS0 / 2) * np.pi * a ** 2 * length * j1(x01) ** 2                # E0 = 1 V/m
    rq = length ** 2 / (omega * u)
    t = abs(np.sinc(omega * length / C0 / (2 * np.pi)))                    # np.sinc(x) = sin(πx)/(πx)
    delta = np.sqrt(2 / (omega * MU0 * SIGMA))
    q = (a / delta) / (1 + a / length)
    assert m["R_over_Q"] == pytest.approx(rq, rel=0.01)
    assert m["T"] == pytest.approx(t, rel=0.005)
    assert m["R_over_Q_eff"] == pytest.approx(rq * t ** 2, rel=0.01)
    assert m["Q_wall"] == pytest.approx(q, rel=0.01)
    assert m["Z"] == pytest.approx(rq * q / length, rel=0.02)
    assert m["Z_eff"] == pytest.approx(rq * q / length * t ** 2, rel=0.02)


def test_standing_identities_hold_exactly(pillbox_post):
    m = pillbox_post
    assert m["T"] == pytest.approx(m["V_eff"] / m["V_acc"], rel=1e-12)
    assert m["R_over_Q_eff"] == pytest.approx(m["R_over_Q"] * m["T"] ** 2, rel=1e-12)
    assert m["Z_eff"] == pytest.approx(m["Z"] * m["T"] ** 2, rel=1e-12)
    assert m["Z"] == pytest.approx(m["R_over_Q"] * m["Q_wall"] / 0.1, rel=1e-9)     # 壁損失ベース・L で割る
