"""場の書き出しの試験（``test_export_scale_to_power.py``・``test_export_energy.py``）で共用する、解析の実行と場の積分.

GUI に依らない（``test_export_energy.py`` は公開ツリーにも入る）。
"""

from __future__ import annotations

import shutil

import h5py
import numpy as np
from conftest import write_materials_json
from scipy.integrate import trapezoid
from scipy.special import jn_zeros

from axicavity_fem.cli.main import cli_main
from axicavity_fem.reports.export_fields import export_fields
from axicavity_fem.shared.constants import EPS0, MU0
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region
from axicavity_fem.shared.hdf5_io import read_results
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment

SIGMA = 5.8e7
TARGET = 1000.0
X01, X02 = jn_zeros(0, 2)
X11 = jn_zeros(1, 1)[0]
ETA0 = np.sqrt(MU0 / EPS0)
PILL_R_MM, PILL_L_MM = 50.0, 100.0
WG_R_MM, WG_L_MM, THETA = 40.0, 35.0, 120.0
OTHER_THETA = 60.0                 # 導波管の解では先頭の位相（THETA は 2 番目）
EPS = 1e-8  # HOM の点探索（trifinder）が壁の上を外さないよう、ごくわずか内側を通る


def _rs(omega):
    return np.sqrt(omega * MU0 / (2 * SIGMA))


# ---------------------------------------------------------------------------
# メッシュ・解析（test_tm0_traveling_phase_invariance.py と同じ作り方）
# ---------------------------------------------------------------------------
def _rect_geom(length_mm, radius_mm, end_bc, mesh_size, inner_mm=0.0, eps_r=1.0, material="vacuum"):
    pts = [(0.0, inner_mm), (length_mm, inner_mm), (length_mm, radius_mm), (0.0, radius_mm)]
    segs = [Segment(id=0, type="line", point_indices=[0, 1], bc_name="PEC" if inner_mm > 0 else "None"),
            Segment(id=1, type="line", point_indices=[1, 2], bc_name=end_bc),
            Segment(id=2, type="line", point_indices=[2, 3], bc_name="PEC"),
            Segment(id=3, type="line", point_indices=[3, 0], bc_name=end_bc)]
    region = Region(id=0, name="Cell", outer_loop_id=0, material_tag=material, eps_r=eps_r)
    return MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=[0, 1, 2, 3])],
                               regions=[region], unit="mm", mesh_size=mesh_size)


def _solve_post(folder, geom, order=2, solver="tm0", extra=()):
    folder.mkdir(parents=True, exist_ok=True)
    msh, raw, proc = folder / "m.msh", folder / "raw.h5", folder / "proc.h5"
    export_msh_multi_region(geom, msh, mesh_order=order, verbose=0)
    write_materials_json(geom, msh)
    assert cli_main(["solve", "--type", solver, "-m", str(msh), "--elem-order", str(order), "--num-modes", "4",
                     *extra, "-o", str(raw)]) == 0
    assert cli_main(["post", "--type", solver, "-i", str(raw), "-o", str(proc), "--cond", str(SIGMA)]) == 0
    return proc


def _closest_mode(proc, omega, n=0, theta=None):
    """解析解の周波数に最も近いモード (index, ω)."""
    rec = read_results(proc)["results_by_n"][n]
    freqs = rec["standing"]["frequencies"] if theta is None else rec["traveling"][theta]["frequencies"]
    k = int(np.argmin(np.abs(np.asarray(freqs) * 2e9 * np.pi - omega)))
    return k, float(freqs[k]) * 2e9 * np.pi


def _line(proc, tmp_path, p1, p2, mode, npts=1001, **kw):
    kw.setdefault("scale_to_power", TARGET)
    return export_fields(str(proc), str(tmp_path / "line"), mode=mode, shape="line", p1=p1, p2=p2, npts=npts,
                         fmt="h5", **kw)


def _wall_power(data, omega, comps=("H_theta",)):
    assert data["mask"].all()
    h2 = sum(np.abs(data[c]) ** 2 for c in comps)
    return np.pi * _rs(omega) * trapezoid(h2 * data["r"], x=data["distance"])


def _energies(data):
    """書き出した面内の場から (U_E, U_H) = ½ε₀∫|E|²dV, ½μ₀∫|H|²dV."""
    assert data["mask"].all()
    r, z = data["r_vec"], data["z_vec"]
    w = 2 * np.pi * r
    u_e = 0.5 * EPS0 * trapezoid(trapezoid(np.abs(data["E_abs"]) ** 2 * w, x=r, axis=1), x=z)
    u_h = 0.5 * MU0 * trapezoid(trapezoid(np.abs(data["H_theta"]) ** 2 * w, x=r, axis=1), x=z)
    return u_e, u_h


def _pill_walls(proc, tmp_path, k):
    R, L = PILL_R_MM * 1e-3, PILL_L_MM * 1e-3
    return (_line(proc, tmp_path, (0.0, R), (L, R), k), _line(proc, tmp_path, (0.0, 0.0), (0.0, R), k),
            _line(proc, tmp_path, (L, 0.0), (L, R), k))


def _edit_h5(src, dst, edit):
    shutil.copy2(src, dst)
    with h5py.File(dst, "a") as f:
        edit(f)
    return dst
