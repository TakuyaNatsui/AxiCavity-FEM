"""境界の名前と壁の警告（3.0.2）.

3.0.1 までは、外部メッシュの境界の名前が PEC / E-short / M-short / None のどれでもないと黙って無視し（TM0 では損失のない
電気壁、HOM では磁気壁）、PEC の壁が 1 本も無いと Q を 0 と表示するだけだった。
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from axicavity_fem.fem_hom.post_process import compute_hom_parameters  # noqa: E402
from axicavity_fem.fem_hom.solver import solve_hom_standing  # noqa: E402
from axicavity_fem.fem_tm0.post_process import compute_tm0_parameters  # noqa: E402
from axicavity_fem.fem_tm0.solver import solve_tm0_standing  # noqa: E402
from axicavity_fem.shared.boundary_groups import classify_boundaries, unknown_boundary_names  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh, load_mesh_hom  # noqa: E402


def _external_mesh(path, names):
    """外部メッシュ: 長方形（z 0..35 mm、r 0..40 mm）の 4 辺に名前を付ける（軸・右端・外周・左端の順。None は付けない）."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("ext")
        gmsh.model.occ.addRectangle(0, 0, 0, 0.035, 0.040)
        gmsh.model.occ.synchronize()
        curves = sorted(gmsh.model.getEntities(1), key=lambda dt: gmsh.model.occ.getCenterOfMass(*dt)[1] * 10
                        + gmsh.model.occ.getCenterOfMass(*dt)[0])
        by_side = {"axis": curves[0], "left": curves[1], "right": curves[2], "outer": curves[3]}
        for side, name in names.items():
            if name is not None:
                tag = gmsh.model.addPhysicalGroup(1, [by_side[side][1]])
                gmsh.model.setPhysicalName(1, tag, name)
        tag = gmsh.model.addPhysicalGroup(2, [1])
        gmsh.model.setPhysicalName(2, tag, "vacuum")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.005)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _caught(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught]


def test_unknown_boundary_names():
    assert unknown_boundary_names(["PEC", "E-short", "M-short", "Dirichlet", "None"]) == []
    assert unknown_boundary_names(["PEC", "Wall", "pec", "PhysicalGroup_1D_3"]) == ["PhysicalGroup_1D_3", "Wall", "pec"]


def test_unknown_names_in_an_external_mesh_are_reported(tmp_path):
    path = _external_mesh(tmp_path / "m.msh", {"axis": None, "left": "PEC", "right": "PEC", "outer": "Wall"})
    _, messages = _caught(lambda: load_mesh(str(path), 2))
    assert any("'Wall'" in m and "境界条件として使いません" in m for m in messages)
    _, messages = _caught(lambda: load_mesh_hom(str(path), 1, 2))
    assert any("'Wall'" in m for m in messages)


def test_known_names_give_no_boundary_warning(tmp_path):
    path = _external_mesh(tmp_path / "m.msh", {"axis": None, "left": "E-short", "right": "M-short", "outer": "PEC"})
    _, messages = _caught(lambda: load_mesh(str(path), 2))
    assert not any("境界の物理グループ" in m for m in messages)


def test_no_pec_wall_is_reported_by_post(tmp_path):
    path = _external_mesh(tmp_path / "m.msh", {"axis": None, "left": "E-short", "right": "E-short", "outer": "Wall"})
    mesh = load_mesh(str(path), 2)
    res = solve_tm0_standing(mesh, num_modes=1)
    params, messages = _caught(lambda: compute_tm0_parameters(res, classify_boundaries(mesh.physical_groups, mesh.nodes)))
    assert any("[TM0] PEC の壁が無い" in m for m in messages)
    assert params.per_phase[0.0][0].q_factor == 0.0
    hom = solve_hom_standing(load_mesh_hom(str(path), 1, 2), num_modes=1)
    params, messages = _caught(lambda: compute_hom_parameters(hom))
    assert any("[HOM] n = 1: PEC の壁が無い" in m for m in messages)


def test_pec_walls_give_no_post_warning(tmp_path):
    path = _external_mesh(tmp_path / "m.msh", {"axis": None, "left": "PEC", "right": "PEC", "outer": "PEC"})
    mesh = load_mesh(str(path), 2)
    res = solve_tm0_standing(mesh, num_modes=1)
    params, messages = _caught(lambda: compute_tm0_parameters(res, classify_boundaries(mesh.physical_groups, mesh.nodes)))
    assert not any("PEC の壁が無い" in m for m in messages)
    assert params.per_phase[0.0][0].q_factor > 0
    assert np.isfinite(params.per_phase[0.0][0].q_factor)
