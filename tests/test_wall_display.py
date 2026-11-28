"""メッシュ概要図と場の図の壁の線（3.0.2）.

3.0.1 までは外周の辺の両端が PEC の節点なら PEC として描いたので、PEC の間を要素 1 つで渡る辺（短い開口）も壁に見えた。
解析の壁の判定（2 次要素は中点の節点、1 次要素はメッシュの線要素。3.0.1）と同じ規則で描く。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh")

from axicavity_fem.shared.boundary_groups import bc_boundary_segments, pec_boundary_geometry  # noqa: E402
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region  # noqa: E402
from axicavity_fem.shared.mesh_loader import load_mesh  # noqa: E402
from axicavity_fem.shared.multi_region_model import Loop, MultiRegionGeometry, Region, Segment  # noqa: E402

L_MM, R_MM, GAP = 35.0, 40.0, (20.0, 20.5)       # 右の端面の r = 20〜20.5 mm だけ開口（None）。メッシュは 4 mm


def _geom():
    pts = [(0.0, 0.0), (L_MM, 0.0), (L_MM, GAP[0]), (L_MM, GAP[1]), (L_MM, R_MM), (0.0, R_MM)]
    bcs = ["None", "PEC", "None", "PEC", "PEC", "PEC"]
    segs = [Segment(id=i, type="line", point_indices=[i, (i + 1) % 6], bc_name=b) for i, b in enumerate(bcs)]
    return MultiRegionGeometry(points=pts, segments=segs, loops=[Loop(id=0, segment_ids=list(range(6)))],
                               regions=[Region(id=0, name="Cav", outer_loop_id=0)], unit="mm", mesh_size=4.0)


@pytest.fixture(scope="module", params=[2, 1], ids=["order2", "order1"])
def mesh(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("wall_display") / f"gap_{request.param}.msh"
    export_msh_multi_region(_geom(), path, mesh_order=request.param, verbose=0)
    return load_mesh(str(path), request.param)


def _covers_gap(segments):
    """線のどれかが開口（z = L、20 < r < 20.5 mm）を通るか."""
    for seg in segments:
        seg = np.asarray(seg) * 1e3
        mid = 0.5 * (seg[0] + seg[-1])
        if abs(mid[0] - L_MM) < 1e-6 and GAP[0] - 1e-6 < mid[1] < GAP[1] + 1e-6:
            return True
    return False


def test_the_gap_is_one_edge_between_pec_nodes(mesh):
    """前提: 開口は要素 1 つで、その両端は PEC の節点（3.0.1 の規則では壁に見えた）."""
    pec = set(int(i) for i in mesh.physical_groups["PEC"])
    z, r = mesh.nodes[:, 0] * 1e3, mesh.nodes[:, 1] * 1e3
    ends = [i for i in pec if abs(z[i] - L_MM) < 1e-6 and (abs(r[i] - GAP[0]) < 1e-6 or abs(r[i] - GAP[1]) < 1e-6)]
    assert len(ends) == 2


def test_field_maps_do_not_draw_the_gap_as_a_wall(mesh):
    segments, edges = pec_boundary_geometry(mesh.elements, mesh.nodes, mesh.physical_groups, mesh.element_order,
                                            mesh.physical_edges)
    assert segments and not _covers_gap(segments)
    assert len(edges) == len(segments)


def test_mesh_overview_draws_the_gap_without_a_label(mesh):
    segs = bc_boundary_segments(mesh.elements, mesh.nodes, mesh.physical_groups, mesh.element_order,
                                mesh.physical_edges)
    assert not _covers_gap(segs["PEC"])
    assert _covers_gap(segs["None"])


def test_without_line_elements_first_order_falls_back_to_the_nodes(mesh):
    """1 次要素で線要素の情報が無い（3.0.1 より前の h5）ときは、両端の節点で決める（3.0.1 と同じ）."""
    segments, _ = pec_boundary_geometry(mesh.elements, mesh.nodes, mesh.physical_groups, mesh.element_order, None)
    assert _covers_gap(segments) == (mesh.element_order == 1)
