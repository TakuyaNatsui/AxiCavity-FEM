"""パッケージインポートのスモークテスト."""

import axicavity_fem


def test_version():
    assert axicavity_fem.__version__ == "3.0.2"


def test_versions_agree():
    """コア・GUI・pyproject・別プロセスのメッシャの版がそろっている（3.0.2 の公開前にメッシャだけ 3.0.1 のまま残っていた）."""
    import re
    from pathlib import Path

    from axicavity_fem.gui import GUI_VERSION

    root = Path(__file__).resolve().parents[1]
    project = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    mesher = re.search(r'^VERSION = "([^"]+)"', (root / "mesher" / "axicavity_mesh.py").read_text(encoding="utf-8"),
                       re.M).group(1)
    assert axicavity_fem.__version__ == GUI_VERSION == project == mesher


def test_subpackage_imports():
    import axicavity_fem.shared
    import axicavity_fem.physics_core
    import axicavity_fem.fem_tm0
    import axicavity_fem.fem_hom
    import axicavity_fem.reports
    import axicavity_fem.cli


def test_cli_entrypoint():
    from axicavity_fem.cli.main import cli_main, build_parser
    parser = build_parser()
    assert parser.prog == "axicavity-fem"


def test_constants():
    from axicavity_fem.shared.constants import C0, MU0, EPS0
    assert abs(C0 - 299_792_458.0) < 1e-6
    # MU0 * EPS0 * C0^2 = 1
    assert abs(MU0 * EPS0 * C0 ** 2 - 1.0) < 1e-12
