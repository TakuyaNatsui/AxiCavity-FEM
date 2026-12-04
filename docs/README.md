# AxiCavity-FEM documentation / ドキュメント索引

| Document | For | Contents |
|---|---|---|
| [../USER_MANUAL.md](../USER_MANUAL.md) / [../USER_MANUAL_en.md](../USER_MANUAL_en.md) | users | the Windows application (tutorials and reference), every CLI option, batch runs, the Windows executable (Japanese / English) |
| [../README.md](../README.md) / [../README.ja.md](../README.ja.md) | everyone | overview, installation, quick start |
| [../PHYSICS_AND_CONVENTIONS.md](../PHYSICS_AND_CONVENTIONS.md) | users / developers | time convention, normalization, power flow, periodic-BC sign |
| [BC_NAMING.md](BC_NAMING.md) | users / developers | what `PEC` / `E-short` / `M-short` / `None` mean physically and numerically |
| [HDF5_SCHEMA.md](HDF5_SCHEMA.md) | developers | layout of the output HDF5 files |
| [ARCHITECTURE.md](ARCHITECTURE.md) | developers | layers and their responsibilities |
| [../CHANGELOG.md](../CHANGELOG.md) | everyone | release notes |

This repository holds the solver core and the command line. The GUI of version 4 is distributed as the Windows
application only (it contains the EMRM-CAD components, whose source is not published); the GUI source of version 3
remains at tag `v3.0.2`.

開発を始めるときは [ARCHITECTURE.md](ARCHITECTURE.md) を読み、`pip install -e ".[dev]"` のあと `pytest` が通ることを
確認してください。
