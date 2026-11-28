"""HOM エッジ DOF から E, H 場を再構成（r=0 で L'Hôpital, モード別分岐）.

ver1 ``FEM_HOM_code/field_calculator_hom.py`` の場再構成ロジックを HDF5 非依存に
移植したもの。フラットな固有ベクトルを DOF 種別（CT/LN・LT/LN・face・節点 rE_theta）に
分割し、E（エッジ + 節点）と H = (j/ωμ₀)∇×E を計算する。

節点 DOF は ``rE_theta``（r を掛けた量）。要素の中では FEM と同じく rE_θ を形状関数で補間し、E_θ = rE_θ/r とする
（:func:`theta_from_rE`。3.0.2 から。3.0.1 までは節点で E_θ に直してから補間していたので、要素の中で r が大きく
変わる所、細い内導体の上の要素で FEM の場と違い、壁損失が大きく出た）。節点の物理 ``E_theta`` が要るときは
:func:`calculate_E_theta_from_rE_theta`（n=1 は軸上を近傍平均で補間）。
"""

from __future__ import annotations

import numpy as np
from matplotlib.tri import Triangulation

from ..shared.constants import MU0
from ..shared.element_functions import (
    calculate_area_coordinates,
    calculate_curl_edge_shape_functions_2nd,
    calculate_edge_shape_functions,
    calculate_edge_shape_functions_2nd,
    calculate_quadratic_nodal_shape_functions,
    calculate_triangle_area_double,
    grad_area_coordinates,
    grad_quadratic_nodal_shape_functions,
)


# 軸に頂点が接する要素で、この距離（要素の最長の辺に対する比）より軸に近い点の H_z, H_r は、軸上と同じく正則性で決める
_AXIS_ZONE = 0.05
# 軸に接する要素で、この距離（要素の最長の辺に対する比）より軸に近い点の H_z（n ≥ 1）と H_r（n ≥ 2）は、この距離での値から
# 正則性 H_z ∝ r^n、H_r ∝ r^(n−1) で縮める。n = 1 の H_r は軸上の値とこの距離での値を r² で結ぶ（3.0.2）
_AXIS_SCALING = 0.5


def calculate_E_theta_from_rE_theta(rE_theta_values, vertices, n, simplices):
    """節点 DOF ``rE_theta`` から物理 ``E_theta`` を返す（n=1 は軸上を近傍平均で補間）.

    Args:
        rE_theta_values: 節点ごとの rE_theta 値 (num_nodes,)。None なら None を返す。
        vertices: 節点座標 (N, 2) = [z, r]。
        n: 方位角モード次数。
        simplices: 要素節点インデックス。

    Returns:
        物理 E_theta 配列 (num_nodes,)、または None。
    """
    num_nodes = len(vertices)
    if rE_theta_values is None or len(rE_theta_values) != num_nodes:
        if n > 0:
            raise ValueError("rE_theta_values size mismatch or None for n > 0.")
        return None

    dtype = float if np.isrealobj(rE_theta_values) else complex
    E_theta = np.zeros(num_nodes, dtype=dtype)
    r_coords = vertices[:, 1]
    nz = np.where(r_coords > 1e-9)[0]
    E_theta[nz] = rE_theta_values[nz] / r_coords[nz]

    if n == 1:
        axis_nodes = np.where(np.abs(r_coords) < 1e-9)[0]
        if len(axis_nodes) > 0:
            node_to_elems = [[] for _ in range(num_nodes)]
            for elem_idx, simplex in enumerate(simplices):
                for node_idx in simplex:
                    node_to_elems[node_idx].append(elem_idx)
            for i in axis_nodes:
                neighbor_vals = []
                seen = set()
                for elem_idx in node_to_elems[i]:
                    for k in simplices[elem_idx]:
                        if k != i and abs(vertices[k, 1]) > 1e-9 and k not in seen:
                            seen.add(k)
                            neighbor_vals.append(E_theta[k])
                if neighbor_vals:
                    E_theta[i] = np.mean(np.array(neighbor_vals), axis=0)
    return E_theta


def split_hom_dofs_rE(eigenvector, num_edges, num_elements, num_nodes, element_order, n):
    """フラット固有ベクトルを (CT/LN, LT/LN, face, rE_theta) に分解する（節点 DOF は FEM の未知数 rE_θ のまま）.

    Returns:
        (edge_vectors, edge_vectors_lt, face_vectors, rE_theta)。n=0 や 1 次要素では該当しない成分は None。
    """
    vec = np.asarray(eigenvector)
    if element_order == 2:
        edge_vectors = vec[0:2 * num_edges:2]
        edge_vectors_lt = vec[1:2 * num_edges:2]
        face_offset = 2 * num_edges
        node_offset = 2 * num_edges + 2 * num_elements
        face_vectors = vec[face_offset:node_offset]
        rE = vec[node_offset:node_offset + num_nodes] if n > 0 else None
    else:
        edge_vectors = vec[:num_edges]
        edge_vectors_lt = None
        face_vectors = None
        rE = vec[num_edges:num_edges + num_nodes] if n > 0 else None
    return edge_vectors, edge_vectors_lt, face_vectors, rE


def split_hom_dofs(eigenvector, num_edges, num_elements, num_nodes,
                   element_order, n, vertices, simplices):
    """フラット固有ベクトルを (CT/LN, LT/LN, face, E_theta_phys) に分解する.

    節点成分は ``rE_theta`` → 節点の物理 ``E_theta`` へ変換して返す（表示・書き出し用の節点の値。要素の中の値は
    :func:`theta_from_rE` で rE_θ から求める）。

    Returns:
        (edge_vectors, edge_vectors_lt, face_vectors, E_theta)。
        n=0 や 1 次要素では該当しない成分は None。
    """
    edge_vectors, edge_vectors_lt, face_vectors, rE = split_hom_dofs_rE(
        eigenvector, num_edges, num_elements, num_nodes, element_order, n)
    E_theta = (calculate_E_theta_from_rE_theta(rE, vertices, n, simplices)
               if (n > 0 and rE is not None) else None)
    return edge_vectors, edge_vectors_lt, face_vectors, E_theta


def theta_from_rE(rE_nodes, G, gradG, r):
    """要素の節点の rE_θ を形状関数で補間した (E_θ, ∂E_θ/∂z, ∂(rE_θ)/∂r)（r > 0 の点）.

    FEM の節点の未知数は rE_θ で、要素行列は rE_θ を形状関数で補間している（``element_matrices`` の 1/r の項）。
    E_θ = rE_θ/r、∂E_θ/∂z = (1/r)∂(rE_θ)/∂z。``curl E`` の z 成分は (1/r)∂(rE_θ)/∂r − (n/r)E_r。
    """
    rE = np.dot(rE_nodes, G)
    return rE / r, np.dot(rE_nodes, gradG[:, 0]) / r, np.dot(rE_nodes, gradG[:, 1])


class HOMFieldReconstructor:
    """HOM の固有ベクトルから (z, r) 点の E, H 場を再構成する.

    使い方::

        recon = HOMFieldReconstructor(simplices, vertices, edge_index_map,
                                      element_order, n, analysis_type)
        recon.load_mode(eigenvector, frequency_ghz)
        f = recon.calculate_fields(z, r)
    """

    def __init__(self, simplices, vertices, edge_index_map, element_order, n,
                 analysis_type, mu0=MU0):
        self.simplices = np.asarray(simplices)
        self.vertices = np.asarray(vertices)
        self.edge_index_map = edge_index_map
        self.element_order = element_order
        self.n = n
        self.analysis_type = analysis_type
        self.mu0 = mu0

        self._tri = Triangulation(self.vertices[:, 0], self.vertices[:, 1],
                                  self.simplices[:, :3])
        self._trifinder = self._tri.get_trifinder()

        self.edge_vectors = None
        self.edge_vectors_lt = None
        self.face_vectors = None
        self.rE_theta = None        # 節点 DOF（FEM の未知数）。calculate_fields はこれを補間する
        self.E_theta = None         # 節点の物理 E_θ（n = 1 の軸上は E_r）。節点の値が要る呼び出し側のため
        self._axis_elements = None
        self.freq_GHz = 0.0
        self.omega = 0.0

    @property
    def is_standing(self) -> bool:
        return self.analysis_type == "standing"

    def load_mode(self, eigenvector, frequency_ghz):
        """フラット固有ベクトルを分割して内部状態にセットする."""
        num_edges = len(self.edge_index_map)
        self.edge_vectors, self.edge_vectors_lt, self.face_vectors, self.rE_theta = \
            split_hom_dofs_rE(eigenvector, num_edges, len(self.simplices),
                              len(self.vertices), self.element_order, self.n)
        if self.rE_theta is not None:
            # 軸上では rE_θ = 0（r = 0）。軸の両端の節点は端面のラベルに従い固定しないことがあり、DOF に丸めの値が残ると
            # 要素の中の E_θ = rE_θ/r が軸のそばで 1/r で大きくなる（r = 10 nm で最大値の 19 倍）。表示用だけ 0 にする
            # （工学量は解いた DOF のまま。積分点は軸から離れているので差は無い）。
            self.rE_theta = np.array(self.rE_theta, copy=True)
            self.rE_theta[np.abs(self.vertices[:, 1]) < 1e-9] = 0.0
        self.E_theta = (calculate_E_theta_from_rE_theta(self.rE_theta, self.vertices, self.n, self.simplices)
                        if self.n > 0 and self.rE_theta is not None else None)
        if self.n == 1 and self.E_theta is not None:
            self._apply_axis_regularity()
        self.freq_GHz = float(frequency_ghz)
        self.omega = 2.0 * np.pi * self.freq_GHz * 1e9
        return self

    def _apply_axis_regularity(self):
        """n = 1 の軸上の節点の E_θ を E_r にする（節点 DOF は rE_θ = 0 なので E_θ は決まらない）.

        n = 1 の軸上の場は一様な横向きの場なので E_φ = jE_r（コアの変数 E_θ = E_φ/j で E_θ = E_r）。
        E_r は軸上の節点を囲む要素の平均。工学量は :func:`split_hom_dofs` の値を使うのでこの処理を通らない。
        """
        axis_nodes = np.nonzero(np.abs(self.vertices[:, 1]) < 1e-9)[0]
        if len(axis_nodes) == 0:
            return
        if self._axis_elements is None:
            wanted = set(int(i) for i in axis_nodes)
            self._axis_elements = {i: [] for i in wanted}
            for elem_idx, simplex in enumerate(self.simplices):
                for node in simplex:
                    if int(node) in wanted:
                        self._axis_elements[int(node)].append(elem_idx)
        for node in axis_nodes:
            pt = self.vertices[node]
            values = [self._edge_vector(elem_idx, pt)[1] for elem_idx in self._axis_elements[int(node)]]
            if values:
                self.E_theta[node] = np.mean(values)

    def _edge_dofs(self, elem_idx):
        """要素のエッジ・面 DOF（要素の向きに合わせた符号付き）を返す."""
        corners = self.simplices[elem_idx][:3]
        local_edges = [(corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[0])]
        dtype = complex if np.iscomplexobj(self.edge_vectors) else float
        ct_dofs = np.zeros(3, dtype=dtype)
        lt_dofs = np.zeros(3, dtype=dtype)
        for k, (n1, n2) in enumerate(local_edges):
            edge_idx = self.edge_index_map[tuple(sorted((n1, n2)))]
            sign = 1 if n1 < n2 else -1
            ct_dofs[k] = sign * self.edge_vectors[edge_idx]
            if self.element_order == 2 and self.edge_vectors_lt is not None:
                lt_dofs[k] = self.edge_vectors_lt[edge_idx]
        if self.element_order == 2 and self.face_vectors is not None:
            f0 = self.face_vectors[2 * elem_idx]
            f1 = self.face_vectors[2 * elem_idx + 1]
        else:
            f0 = f1 = 0.0
        return ct_dofs, lt_dofs, f0, f1

    def _edge_vector(self, elem_idx, pt):
        """要素 ``elem_idx`` の点 ``pt`` の (E_z, E_r) を返す."""
        verts = self.vertices[self.simplices[elem_idx][:3]]
        ct_dofs, lt_dofs, f0, f1 = self._edge_dofs(elem_idx)
        if self.element_order == 2:
            N = calculate_edge_shape_functions_2nd(pt, verts)
            return (ct_dofs[0] * N[0] + ct_dofs[1] * N[1] + ct_dofs[2] * N[2]
                    + lt_dofs[0] * N[3] + lt_dofs[1] * N[4] + lt_dofs[2] * N[5]
                    + f0 * N[6] + f1 * N[7])
        N = calculate_edge_shape_functions(pt, verts)
        return ct_dofs[0] * N[0] + ct_dofs[1] * N[1] + ct_dofs[2] * N[2]

    def calculate_fields(self, z, r, theta_time=0.0, elem_idx=None):
        """点 (z, r) における E, H 各成分を返す（領域外は None）.

        定在波は磁場に -j を掛けて電場と同時に最大振幅を表示する（ver1 互換）。
        進行波は指定位相 ``theta_time`` [度] の瞬時値（実部）を返す。

        ``elem_idx`` を与えると点探索（trifinder）を省略してその要素で評価する。
        曲線境界の中点ノードは直線三角形からはみ出して trifinder が領域外と
        判定するため、節点評価では含有要素を直接指定して 0 落ちを防ぐ。
        """
        c = self._complex_fields(z, r, elem_idx)
        if c is None:
            return None
        Ez_comp, Er_comp, Etheta_comp = c["Ez"], c["Er"], c["E_theta"]
        Hz_comp, Hr_comp, Htheta_comp = c["Hz"], c["Hr"], c["H_theta"]

        comp_phase = np.exp(1j * np.deg2rad(theta_time))
        if self.is_standing:
            Ez_plot = Ez_comp.real
            Er_plot = Er_comp.real
            Etheta_plot = Etheta_comp.real
            H_mod = -1j * np.array([Hz_comp, Hr_comp, Htheta_comp])
            Hz_plot, Hr_plot, Htheta_plot = (H_mod[0].real, H_mod[1].real,
                                             H_mod[2].real)
        else:
            Ez_plot = (Ez_comp * comp_phase).real
            Er_plot = (Er_comp * comp_phase).real
            Etheta_plot = (Etheta_comp * comp_phase).real
            Hz_plot = (Hz_comp * comp_phase).real
            Hr_plot = (Hr_comp * comp_phase).real
            Htheta_plot = (Htheta_comp * comp_phase).real

        return {
            "Ez": Ez_plot, "Er": Er_plot, "E_theta": Etheta_plot,
            "E_abs": np.sqrt(Ez_plot ** 2 + Er_plot ** 2 + Etheta_plot ** 2),
            "Hz": Hz_plot, "Hr": Hr_plot, "H_theta": Htheta_plot,
            "H_abs": np.sqrt(Hz_plot ** 2 + Hr_plot ** 2 + Htheta_plot ** 2),
        }

    def _complex_fields(self, z, r, elem_idx=None, near_axis_scaling=True):
        """点 (z, r) のコアの変数の複素振幅 {Ez, Er, E_theta, Hz, Hr, H_theta}（領域外は None）."""
        if elem_idx is None:
            elem_idx = self._trifinder(z, r)
            if elem_idx == -1:
                return None

        simplex = self.simplices[elem_idx]
        simplex_cnr = simplex[:3]
        verts = self.vertices[simplex_cnr]
        pt = np.array([z, r])
        n = self.n

        L = calculate_area_coordinates(pt, verts)
        gL = grad_area_coordinates(verts)

        ct_dofs, lt_dofs, f0, f1 = self._edge_dofs(elem_idx)

        vec = self._edge_vector(elem_idx, pt)
        Ez_comp, Er_comp = vec[0], vec[1]
        on_axis = abs(r) <= 1e-9
        if on_axis and n != 1:
            # 軸上の正則性: n = 0 は横向きの成分が 0、n ≥ 2 は全成分が 0（3.0.1 までは要素の値のまま、最大値の 1% 程度）
            Er_comp = 0.0 * Er_comp
            if n >= 2:
                Ez_comp = 0.0 * Ez_comp

        if self.rE_theta is not None:
            if self.element_order == 2:
                nodal_rE = self.rE_theta[simplex]
                G = calculate_quadratic_nodal_shape_functions(L)
                gradG = grad_quadratic_nodal_shape_functions(L, gL)
            else:
                nodal_rE = self.rE_theta[simplex_cnr]
                G = L
                gradG = np.array(gL)
            drEtheta_dr = np.dot(nodal_rE, gradG[:, 1])
            if on_axis:
                # rE_θ = 0 の軸上: n = 1 は一様な横向きの場なので E_φ = jE_r（コアの変数 E_θ = E_r）、n ≥ 2 は 0
                Etheta_comp = Er_comp if n == 1 else 0.0 * drEtheta_dr
                dEtheta_dz = 0.0 * drEtheta_dr
            else:
                Etheta_comp, dEtheta_dz, drEtheta_dr = theta_from_rE(nodal_rE, G, gradG, r)
        else:
            Etheta_comp = dEtheta_dz = drEtheta_dr = 0.0

        if self.element_order == 2:
            curls = calculate_curl_edge_shape_functions_2nd(pt, verts)
            curl_Ezr = (ct_dofs[0] * curls[0] + ct_dofs[1] * curls[1]
                        + ct_dofs[2] * curls[2] + lt_dofs[0] * curls[3]
                        + lt_dofs[1] * curls[4] + lt_dofs[2] * curls[5]
                        + f0 * curls[6] + f1 * curls[7])
        else:
            A2 = calculate_triangle_area_double(verts)
            curl_Ezr = (ct_dofs[0] + ct_dofs[1] + ct_dofs[2]) * (2.0 / A2)

        safe_r = r if abs(r) > 1e-9 else 1e-9

        curl_E_r = (n / safe_r) * Ez_comp - dEtheta_dz
        curl_E_theta = curl_Ezr
        curl_E_z = (1.0 / safe_r) * drEtheta_dr - (n / safe_r) * Er_comp

        coef = 1j / (self.omega * self.mu0)
        Htheta_comp = coef * curl_E_theta
        if on_axis and n != 1:
            Htheta_comp = 0.0 * Htheta_comp          # 軸上の正則性（上の E_r と同じ）
        element_size = np.max(np.linalg.norm(verts - np.roll(verts, 1, axis=0), axis=1))
        touches_axis = np.any(np.abs(verts[:, 1]) < 1e-9)       # 軸の無いメッシュ（細い内導体の壁）には効かせない
        if abs(r) > (max(1e-9, _AXIS_ZONE * element_size) if touches_axis else 1e-9):
            Hz_comp = coef * curl_E_z
            Hr_comp = coef * curl_E_r
        else:
            # 軸上とそのごく近く: (n/r)E_z と (n/r)E_r は 0/0 に近く、要素ごとにばらつくので正則性で決める。
            # n = 1 の軸上の H は一様な横向きの場なので H_φ = jH_r（コアの変数で H_r = -H_θ）。n ≥ 2 は 0。
            Hz_comp = 0.0 * Htheta_comp
            Hr_comp = -Htheta_comp if n == 1 else 0.0 * Htheta_comp

        # 軸に接する要素の中（r < r_c）: (n/r) の項は要素の値のわずかな食い違いを 1/r で大きくする（rE_θ の補間で
        # n = 1 の H_z が区域のすぐ外で H_r の軸上の値の 12%、3.0.1 の補間で n = 2 が 50%）。正則性 H_z ∝ r^n、
        # n ≥ 2 の H_r ∝ r^(n−1) を使い、r_c（要素の最長の辺の半分）での値から縮める（3.0.2。誤差 1% 程度）。
        r_c = _AXIS_SCALING * element_size
        if near_axis_scaling and touches_axis and n >= 1 and 1e-9 < abs(r) < r_c:
            ref = self._complex_fields(z, r_c, near_axis_scaling=False)
            if ref is not None:
                Hz_comp = ref["Hz"] * (abs(r) / r_c) ** n
                if n >= 2:
                    Hr_comp = ref["Hr"] * (abs(r) / r_c) ** (n - 1)
                else:
                    # n = 1 の H_r は r の偶関数: 軸上の値（−H_θ）と r_c での値を (r/r_c)² で結ぶ（(n/r)E_z − (1/r)∂(rE_θ)/∂z の打ち消しの
                    # 誤差が軸のそばで 2 mm メッシュの最大の H の 4.7% に達した。結ぶと 2%）
                    axis = self._complex_fields(z, 1e-10, near_axis_scaling=False)     # r = 0 ちょうどは点探索が領域外になることがある
                    if axis is not None:
                        Hr_comp = axis["Hr"] + (ref["Hr"] - axis["Hr"]) * (abs(r) / r_c) ** 2

        return {"Ez": Ez_comp, "Er": Er_comp, "E_theta": Etheta_comp,
                "Hz": Hz_comp, "Hr": Hr_comp, "H_theta": Htheta_comp}

    def calculate_all_node_fields(self, theta_time=0.0):
        """全節点上の E, H 場（各節点を含む 1 要素を使った擬似補間）を返す.

        曲線境界の中点ノードは直線三角形からはみ出して trifinder が領域外と
        判定するため、点探索が失敗した節点はその節点を含む要素で評価し直す
        （0 落ち防止）。
        """
        num_nodes = len(self.vertices)
        out = {k: np.zeros(num_nodes) for k in
               ("Ez", "Er", "E_theta", "Hz", "Hr", "H_theta")}
        node_to_elem = {}
        for elem_idx, simplex in enumerate(self.simplices):
            for node_idx in simplex:
                node_to_elem.setdefault(int(node_idx), elem_idx)
        for i in range(num_nodes):
            z, r = self.vertices[i]
            res = self.calculate_fields(z, max(r, 1e-10), theta_time)
            if res is None:
                res = self.calculate_fields(z, max(r, 1e-10), theta_time,
                                            elem_idx=node_to_elem.get(i))
            if res:
                for k in out:
                    out[k][i] = res[k]
        return out
