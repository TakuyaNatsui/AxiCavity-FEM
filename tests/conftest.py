"""pytest 共通 fixture.

``samples/`` には入力ファイル（``.gmshproj`` など）だけを置く（メッシュや結果は同梱しない）。メッシュが要るテストは
:func:`sample_mesh` でテストの最初に一度だけ作る（gmsh が要る）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


@pytest.fixture(scope="session")
def sample_mesh(tmp_path_factory):
    """``sample_mesh(name, order=2)`` → ``samples/<name>.gmshproj`` から作った ``.msh`` のパス（材料 JSON も隣に書く）."""
    pytest.importorskip("gmsh")
    from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region
    from axicavity_fem.shared.multi_region_model import MultiRegionGeometry

    folder = tmp_path_factory.mktemp("sample_meshes")
    made: dict[tuple[str, int], Path] = {}

    def make(name: str, order: int = 2) -> Path:
        key = (name, int(order))
        if key not in made:
            geom = MultiRegionGeometry.load_json(SAMPLES / f"{name}.gmshproj")
            out = folder / f"{name}_order{order}.msh"
            export_msh_multi_region(geom, out, mesh_order=int(order), verbose=0)
            write_materials_json(geom, out)          # solve が自動で読む材料のサイドカー
            made[key] = out
        return made[key]

    return make


def write_materials_json(geom, msh_path) -> Path:
    """材料のサイドカー ``<mesh>.materials.json``（``axicavity-fem solve`` が自動で読む）. GUI の ``gui/jobs/pipeline.py`` の
    ``write_materials_json`` と同じ中身を計算コアだけで書く（公開ツリーには GUI が無い。V4-7d。同じになることは
    ``tests/test_public_tree.py`` で確かめる）."""
    import json

    from axicavity_fem.shared.material_resolver import build_material_table_from_geometry

    msh_path = Path(msh_path)
    path = msh_path.with_name(msh_path.stem + ".materials.json")
    payload = {"schema": "axicavity-fem-v21.materials/1", "mesh_file": msh_path.name,
               "materials": build_material_table_from_geometry(geom)}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# 結果の種類 → (サンプル, solve の引数, post するか)。3.0.1 まで samples/ に置いていた結果（.gitignore で除外）と同じ解析
_SAMPLE_RESULTS = {
    "diel_simple1_SW_TM0": ("diel_simple1", ["--type", "tm0", "--num-modes", "10"], True),
    "s-band_1cell_SW_TM0": ("s-band_1cell", ["--type", "tm0", "--num-modes", "10"], False),
    "s-band_1cell_TW_TM0": ("s-band_1cell", ["--type", "tm0", "--num-modes", "10", "-p", "120"], True),
    "s-band_1cell_SW_HOM": ("s-band_1cell", ["--type", "hom", "--num-modes", "10", "--az-order", "0", "1", "2"], True),
    "s-band_1cell_TW_HOM": ("s-band_1cell", ["--type", "hom", "--num-modes", "10", "--az-order", "0", "1", "2",
                                             "-p", "120"], True),
    "sphere50mm_SW_HOM": ("sphere50mm", ["--type", "hom", "--num-modes", "10", "--az-order", "0", "1"], True),
}


@pytest.fixture(scope="session")
def sample_results(tmp_path_factory, sample_mesh):
    """``sample_results(kind, legacy=False)`` → その場で solve（と post）した結果の ``.h5``（3.0.2。公開ファイルでも走る）.

    ``kind`` は ``_SAMPLE_RESULTS`` のキー。post するものは ``*_processed.h5``、しないものは solve の出力。
    ``legacy=True`` は 3.0.1 までの post の名前（T を含む R/Q を ``R_over_Q``、``R_over_Q_eff``・``T``・``Z``・``Z_eff`` なし）に
    書き換えた写し（古い結果の読み替えの試験用）。
    """
    pytest.importorskip("h5py")
    from axicavity_fem.cli.main import cli_main

    folder = tmp_path_factory.mktemp("sample_results")
    made: dict[tuple[str, bool], Path] = {}

    def make(kind: str, legacy: bool = False) -> Path:
        key = (kind, bool(legacy))
        if key in made:
            return made[key]
        if legacy:
            import h5py
            import shutil

            src = make(kind)
            out = folder / f"{kind}_legacy_processed.h5"
            shutil.copyfile(src, out)
            with h5py.File(out, "a") as f:
                for group in _post_mode_groups(f):
                    attrs = group.attrs
                    if "R_over_Q_eff" in attrs:
                        value = attrs["R_over_Q_eff"]
                        for name in ("R_over_Q", "R_over_Q_eff", "T", "Z", "Z_eff"):
                            if name in attrs:
                                del attrs[name]
                        attrs["R_over_Q"] = value
            made[key] = out
            return out
        sample, args, post = _SAMPLE_RESULTS[kind]
        raw = folder / f"{kind}.h5"
        assert cli_main(["solve", "-m", str(sample_mesh(sample)), "--elem-order", "2", "-o", str(raw)] + args) == 0
        out = raw
        if post:
            out = folder / f"{kind}_processed.h5"
            assert cli_main(["post", "--type", args[1], "-i", str(raw), "-o", str(out)]) == 0
        made[key] = out
        return out

    return make


def _post_mode_groups(f):
    """``/post_process`` の ``mode_*`` のグループを全部."""
    out = []

    def visit(name, obj):
        if name.rsplit("/", 1)[-1].startswith("mode_") and hasattr(obj, "attrs"):
            out.append(obj)

    f["post_process"].visititems(visit)
    return out
