# AxiCavity-FEM

**A 2-D finite-element solver for the resonant modes of axisymmetric RF cavities — with a
CAD-grade parametric sketcher (Windows application), mesh generation, post-processing, 3-D field views and reporting.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-400%20passing-brightgreen.svg)](tests/)
[![Release](https://img.shields.io/github/v/release/TakuyaNatsui/AxiCavity-FEM)](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases)

日本語版 README は [README.ja.md](README.ja.md) にあります。

YouTube videos (version 3, in Japanese; version 4 draws the shape differently):
- Example calculation of a pillbox cavity: https://youtu.be/CES028XQrA8
- Feature overview (S-band traveling wave): https://youtu.be/nNX6hxt9E4U

![Traveling-wave TM0 mode of a 5-cell S-band accelerating structure](docs/images/sband_5cell_tw_tm0.gif)

AxiCavity-FEM solves the Helmholtz equation on the (z, r) half-plane of a body of
revolution and gives you the resonant frequencies, the field distributions, and the
engineering quantities you actually design with — Q, R/Q, effective voltage, stored
energy, wall loss, power flow, group velocity and attenuation.

It covers both the **axisymmetric TM0 modes** used for acceleration and the
**higher-order azimuthal modes (HOM, n ≥ 1)** that cause beam instabilities, as
standing waves or as traveling waves with a periodic (cell-to-cell) phase advance.

**New in version 4:** modeling is now done with the sketcher of the 3D CAD **EMRM-CAD** — the same drawing
tools, geometric constraints and dimensions as a full CAD, and unit-aware parameters (`f = 2856 MHz`,
`L = c / f / 3`) that drive dimensions and material values. A model is a single file (`name.axicav`); version 3
projects, version 2 geometries and Superfish `.af` files are imported. The GUI comes as a **Windows executable**
(it contains the EMRM-CAD components, whose source is not published); this repository holds the solver core and
the command line, which are those of version 3.0.2 and give the same numbers, except that since 4.0.1 PEC on the
periodic end planes of a traveling-wave cell is not counted in the wall loss.
TM0 `R_over_Q` excludes the transit-time factor since 3.0.2 (the old value is `R_over_Q_eff`; see the
[changelog](CHANGELOG.md)).

---

## Features

**Physics**

- Axisymmetric **TM0** modes (H<sub>φ</sub> formulation, nodal elements) — standing and traveling wave
- **Higher-order modes** of any azimuthal order n ≥ 1 (E-field formulation, edge elements)
- **Periodic boundary conditions** with an arbitrary phase advance, and phase scans
  (`0:180:20`) for dispersion curves
- **Dielectrics**: relative permittivity per region, plus **loss tangent tanδ** giving
  the dielectric Q (`1/Q = 1/Q_wall + 1/Q_diel`)
- 1st and 2nd order triangular elements

**What you get out**

| Quantity | |
|---|---|
| f, Q, Q_wall, Q_diel | resonant frequency and quality factors |
| R/Q, V_eff | shunt impedance and effective accelerating voltage (with transit-time factor for a given β) |
| U, P_loss, P_diel | stored energy, wall loss, dielectric loss |
| P_flow, v_g, α | power flow through a port, group velocity, attenuation (traveling wave) |

**The Windows application (version 4)**

- **Ribbon GUI** that follows the work: sketch → physics → mesh → analysis → results, in Japanese or English
- **Sketcher of EMRM-CAD** — lines, rectangles, circles, arcs, slots, polygons, fillets, trim and patterns;
  13 kinds of geometric constraints and driving dimensions; a numeric input box (HUD) that also takes parameter names;
  degrees of freedom shown by color (black = fully determined)
- **Unit-aware parameters** — `a = 50 mm`, `f = 2856 MHz`, `c = 299792458 m/s`, `L = c / f / 3`, trigonometry in degrees;
  the same expressions in dimensions, mesh size, ε<sub>r</sub>, tanδ, predicted frequency and wall conductivity
- **Closed regions are found automatically**; boundary conditions (PEC / E-short / M-short / None)
  are assigned automatically on the axis and on internal interfaces and can be overridden per curve;
  per-region material (ε<sub>r</sub>, μ<sub>r</sub>, tanδ)
- **Models** (`.axicav`) keep the sketch, parameters, settings and every mesh and result as a history;
  version 3 projects (`.axiproj`), version 2 geometries (`.gmshproj`) and **Superfish `.af`** files are imported
  (constraints and expressions included); export to `.mcad` (EMRM-CAD), `.gmshproj`, `.af`, `.msh`, GEO and Python
- **Results**: field maps, mode tables with all engineering quantities, field values by double-click,
  animated GIFs of traveling waves, field data export (area / line / axis), self-contained HTML reports
- **3-D view** (pyvista): the revolved cavity with wall, meridian planes, cross-sections and a cutaway,
  field arrows, TM0 field lines and HOM cos(nφ) patterns, time-phase animation, PNG / GIF
- **Batch runs** — change parameters and analyse a model without the GUI (`AxiCavity-FEM.exe run`, callable from
  Python), for parameter scans and frequency tuning
- **User manual** in Japanese and English (HTML, opened from the window)

**The command line** (this repository; `pip install`) — every step of the solver:
`axicavity-fem solve | post | report | export | plot | info`.

| Sketch (constraints and dimensions) | Physics (boundary conditions and materials) |
|---|---|
| ![Sketch](docs/images/v4_tut1_sketch_en.png) | ![Physics](docs/images/v4_tut2_physics_en.png) |
| **Results** | **3-D view** |
| ![Results](docs/images/v4_tut3_results_en.png) | ![3-D view](docs/images/v4_view3d_en.png) |

| Higher-order dipole mode (n = 1) | Mesh, boundary conditions and dielectric interfaces |
|---|---|
| ![HOM n=1](docs/images/hom_dipole_n1.png) | ![Mesh overview](docs/images/mesh_overview.png) |

---

## Installation

### Windows: the application (no Python needed)

Download `AxiCavity-FEM-4.0.1-win64.zip` from
[Releases](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases), unzip it anywhere, and run
`AxiCavity-FEM.exe`. Keep the whole folder together. The executable is not code-signed, so Windows
SmartScreen may ask once ("More info" → "Run anyway"). It includes the GUI, Intel MKL PARDISO for large
meshes and the 3-D view; meshes are generated by the bundled `mesher` (Gmsh). The same executable
also runs the command line (`AxiCavity-FEM.exe solve …`) and batch runs of models (`AxiCavity-FEM.exe run …`);
see the `README.txt` in the zip. The user manual opens from "?" > "Manual".

### With pip: the solver and the command line (Windows, Linux, macOS)

Requires Python 3.10 or newer.

```bash
git clone https://github.com/TakuyaNatsui/AxiCavity-FEM.git
cd AxiCavity-FEM
pip install -e .                  # solver + command line (axicavity-fem)
```

Or straight from GitHub, without cloning:

```bash
pip install "axicavity-fem @ git+https://github.com/TakuyaNatsui/AxiCavity-FEM.git"
```

| Extra | Adds |
|---|---|
| *(none)* | solver and command line (`axicavity-fem`) |
| `accel` | Intel MKL PARDISO (`pypardiso`): large meshes (above ~20,000 degrees of freedom) solve several times faster, with identical results |
| `dev` | pytest |

Gmsh comes in as a pip dependency — no separate installation is needed. On Linux you
may also need the usual OpenGL runtime for it (`libglu1-mesa`).

Since version 4 the GUI and the batch runner (`axicavity-fem-gui`, `axicavity-fem-run`) are not part of the pip
package: they are in the Windows application. The GUI source of version 3 remains at tag
[`v3.0.2`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v3.0.2).

---

## Quick start

### The application

1. Start `AxiCavity-FEM.exe` and draw a rectangle from the origin; type `L` and `a` (parameters of 100 mm and 50 mm)
   into its width and height — the sketch becomes fully constrained.
2. **Physics** — the axis is set to `None` and the other walls to `PEC` automatically.
3. **Analysis** — press **Run**. The model is saved first; results are kept in it.
4. **Results** — the mode table shows f = 2.294851 GHz for TM<sub>010</sub>, the analytic
   `j₀₁c/2πa` to six decimals; open the **3-D view** from the same tab.

The user manual ([Japanese](USER_MANUAL.md), [English](USER_MANUAL_en.md)) walks through three tutorials; the
finished models are in the zip (`examples\models\`).

### Command line

The repository ships with sample geometries in [`samples/`](samples/). This one is a
pillbox cavity, 50 mm in radius and 100 mm long. Mesh it with the solver's Gmsh exporter:

```python
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region
from axicavity_fem.shared.multi_region_model import MultiRegionGeometry

geom = MultiRegionGeometry.load_json("samples/cylinder100mm.gmshproj")
export_msh_multi_region(geom, "pillbox.msh", mesh_order=2)
```

and run the individual steps:

```bash
axicavity-fem solve  --type tm0 -m pillbox.msh --elem-order 2 --num-modes 6 -o pillbox.h5
axicavity-fem post   --type tm0 -i pillbox.h5 --cond 5.8e7
axicavity-fem report --type tm0 -i pillbox.h5 -o pillbox_report
```

`solve` finds the modes, `post` adds the engineering parameters to the same file (here for copper
walls, σ = 5.8 × 10⁷ S/m), and `report` writes a self-contained HTML page with field maps.
Each step also writes a plain-text summary next to the HDF5 file.

For higher-order modes, name the azimuthal orders you want; for a traveling wave, give
the cell-to-cell phase advance; to search a band, give a target frequency (mesh
`samples/s-band_1cell.gmshproj` to `sband.msh` as above):

```bash
axicavity-fem solve --type hom -m sband.msh --az-order 0 1 2 -o hom.h5
axicavity-fem solve --type tm0 -m sband.msh -p 120 -o traveling.h5
axicavity-fem solve --type tm0 -m sband.msh --num-modes 4 --target-freq 2.856 -o sband.h5
```

Run `axicavity-fem <command> --help` for the full options. With the Windows application, use
`AxiCavity-FEM.exe` in place of `axicavity-fem`; `AxiCavity-FEM.exe run model.axicav --set a=45` meshes and analyses a
model with new parameter values in one step (Chapter 11 of the manual, also from Python as a child process).

---

## Accuracy

- **Spherical cavity vs. the spherical-Bessel analytic solution**: relative error down
  to ~1e-8 on the finest mesh, converging at order ≈ 4 for both TM0 and HOM
  ([`examples/accuracy_verification/`](examples/accuracy_verification/)).
- **Pillbox TM010**: agrees with `j₀₁c/2πa` to six decimal places.
- **Dielectric loss**: `Q_diel = 1/tanδ` holds to machine precision for a uniformly
  filled cavity, and the frequency matches the analytic TM010 to 1.4e-7
  ([`examples/dielectric_loss/`](examples/dielectric_loss/)).
- **Quadrature**: TM0 integrates with a 7-point (degree-5) rule by default. A
  convergence study ([`examples/quadrature_convergence/`](examples/quadrature_convergence/))
  showed the older 4-point rule under-integrates the 2nd-order mass term and injects
  spurious modes; the 7-point rule produces none at any mesh density.
- Every returned eigenpair is **residual checked**, so unconverged modes never appear
  in the results as fake resonant frequencies.

Use 2nd-order elements (`--elem-order 2`, the GUI default) for design work — they are one to two
orders of magnitude more accurate than 1st-order elements at the same mesh size.

---

## Documentation

| | |
|---|---|
| [USER_MANUAL.md](USER_MANUAL.md) / [USER_MANUAL_en.md](USER_MANUAL_en.md) | Full walkthrough of the application, every CLI option and the batch runs (Japanese / English) |
| [PHYSICS_AND_CONVENTIONS.md](PHYSICS_AND_CONVENTIONS.md) | Time convention, normalization, power flow, periodic-BC sign |
| [docs/BC_NAMING.md](docs/BC_NAMING.md) | What PEC / E-short / M-short / None mean physically |
| [docs/HDF5_SCHEMA.md](docs/HDF5_SCHEMA.md) | Layout of the output files |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers of the code (for contributors) |
| [examples/](examples/) | Runnable verification, dielectric-loss and frequency-tuning scripts |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |

---

## Earlier versions

Version 4 replaces the modeling of version 3 with the EMRM-CAD sketcher; the solver core and the command line are those
of 3.0.2 (4.0.1 corrected the wall loss of traveling waves with PEC end planes). Version 3 replaced the wxPython interface of version 2.3.0 with a new GUI.
The solver core (`shared`, `physics_core`, `fem_tm0`, `fem_hom`, `reports`, `cli`) is carried over
from 2.3.0, so for the same mesh the frequencies, the eigenmodes and the standing-wave TM0 results agree
with 2.3.0 to the last digit with SciPy 1.16. (With SciPy 1.18 ARPACK's start vector is random, so runs
differ slightly, by about 10⁻⁸ or less, and in the sign or phase of the eigenvectors.) The exceptions were wrong
in 3.0.0 and earlier and were corrected in 3.0.1: the post-processing of traveling-wave TM0 modes (U, P_loss,
P_diel, P_flow, V_eff, V_acc, R/Q) and of HOM modes (U, Q, P_loss, P_diel, P_flow, v_g, α), the frequencies
and eigenmodes of traveling HOM modes with n ≥ 1 in cells whose wall reaches the end plane below the outer radius
(iris, coaxial inner conductor) or that have a magnetic outer wall (up to 0.35% low for the S-band cell on a 2.5 mm mesh), the frequencies and eigenmodes of traveling HOM modes on cells split into regions along z (completely wrong) or on very fine meshes, and of HOM modes
on geometries with a corner below 90° or a one-element gap (and, in TM0 too, results that reused a mesh after ε_r or tanδ changed) (+0.36% in f and +4.5% in Q at a 70° corner on a 2.5 mm mesh),
the fields of HOM modes in the elements touching the axis, Q and wall loss of TM0 modes with 1st-order elements at such corners or gaps, TM0 values with
a dielectric on the axis (U, P_loss, P_diel, P_flow, V_eff, V_acc, R/Q), and the field
amplitude when exporting fields at a target wall loss (TM0: far too large; HOM with n ≥ 1: wall loss off by
tens of percent, depending on the mode). 3.0.2 corrected the HOM wall loss, stored energy and fields with n ≥ 1 (a thin
inner conductor: Q of TE11 −49% on a 5 mm mesh), TM0 P_flow, v_g and α (−15 to −30% when a periodic plane passes
through a sharp tip, +2% for the S-band cell on 5 mm), HOM modes below c/(20 r_max) that were discarded, TM0 on meshes
finer than about 3 µm, and phases closer than 0.1°. See the [changelog](CHANGELOG.md). Version 3.0.2 (with its GUI source) remains
available at tag [`v3.0.2`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v3.0.2), version 2.3.0 at tag
[`v2.3.0`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v2.3.0), and version 1
at tag [`v1.0`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v1.0).

---

## Citation

If this code contributes to published work, please cite it:

```bibtex
@software{AxiCavityFEM,
  author  = {Natsui, Takuya},
  title   = {{AxiCavity-FEM}: a 2-D axisymmetric finite-element solver for RF cavity resonant modes},
  version = {4.0.1},
  year    = {2026},
  url     = {https://github.com/TakuyaNatsui/AxiCavity-FEM}
}
```

## License

MIT — see [LICENSE](LICENSE).

Runtime dependencies keep their own licenses: **Gmsh** is GPL-2.0-or-later and the optional **Intel MKL**
(through pypardiso) is under the Intel Simplified Software License. Installing them with pip does
not change the license of this code.

The **Windows application** contains, besides this code, the sketch components of **EMRM-CAD**, which are not
MIT licensed and whose source is not published: they may be used free of charge as part of the application, and the
zip may be redistributed as a whole (`EMRM-CAD_COMPONENTS.txt` in the zip). It also bundles Qt / PySide6 and planegcs
(LGPL, dynamically linked, replaceable), pyvista / VTK and Intel MKL. Meshing is done by the bundled `mesher` folder,
a separate program that contains Gmsh, is distributed under the GPL together with its source code, and only exchanges
files with the main program. The zip contains the full notices (`THIRD_PARTY_NOTICES.txt`).

## Contributing

Bug reports and pull requests are welcome through
[GitHub Issues](https://github.com/TakuyaNatsui/AxiCavity-FEM/issues).
Please run the test suite before opening a pull request:

```bash
pip install -e ".[dev]"
pytest
```

The tests of this repository cover the solver core and the command line (the GUI is developed separately).
The code is organised as described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
