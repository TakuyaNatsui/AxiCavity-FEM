# AxiCavity-FEM User Manual (Version 4)

AxiCavity-FEM analyzes the resonant modes of axisymmetric cavity resonators (accelerating cavities, pillboxes, dielectric-loaded
cavities and so on) with the 2-D finite element method. It computes axisymmetric TM0 modes and higher-order azimuthal modes (HOM),
for both standing and traveling waves, and in a single GUI gives you engineering parameters such as Q, R/Q and group velocity,
field plots, an HTML report and field-data export.

Version 4 is the release in which **modeling (drawing, constraints, dimensions and parameters) has been replaced by the sketcher of the 3D CAD "EMRM-CAD"**.
You draw the shape with the same operations as in the CAD, fix it with constraints and dimensions, and write dimensions and material
values as expressions of unit-aware parameters.
The solver core (eigenvalue analysis, post-processing, report) and the command line (`axicavity-fem`) are the same as in version 3.0.2,
so the same shape gives the same numbers (4.0.1 stopped counting PEC on the periodic planes of traveling waves in the wall loss; the history of calculation fixes is in Chapter 13).

- The GUI is distributed as the Windows version (EXE; no Python needed, Chapter 1). What you can install with pip is the solver and the command line (Chapter 10).
- A model is saved in a single file `name.axicav` (Chapter 6).
- Version 3 projects (`.axiproj`), version 2.x geometries (`.gmshproj`) and Superfish input files (`.af`) can be imported
  into a new model (Chapter 12).

> If you used version 3 or earlier, see Chapter 12, "Migrating from Earlier Versions".

---

## Contents

1. [Installation and Startup](#1-installation-and-startup)
2. [The Window](#2-the-window)
3. [Tutorial 1: Pillbox Cavity](#3-tutorial-1-pillbox-cavity)
4. [Tutorial 2: Dielectric-Loaded Cavity](#4-tutorial-2-dielectric-loaded-cavity)
5. [Tutorial 3: Traveling Wave (S-band, 1 cell)](#5-tutorial-3-traveling-wave-s-band-1-cell)
6. [Reference: Files and Models](#6-files-and-models)
7. [Reference: Sketch and Parameters](#7-sketch-and-parameters)
8. [Reference: Physics, Mesh and Analysis](#8-physics-mesh-and-analysis)
9. [Reference: Results and Display](#9-results-and-display)
10. [Command Line (CLI)](#10-command-line-cli)
11. [Analyzing Models from the Command Line and Python (batch)](#11-analyzing-models-from-the-command-line-and-python-batch)
12. [Migrating from Earlier Versions](#12-migrating-from-earlier-versions)
13. [Accuracy and Caveats](#13-accuracy-and-caveats)

---

## 1. Installation and Startup

### Windows version (EXE; no Python needed)

1. Download the Windows zip (`AxiCavity-FEM-<version>-win64.zip`) from
   [Releases](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases) on GitHub and extract it anywhere you like (for example `C:\Tools`).
2. Double-click `AxiCavity-FEM.exe` in the folder to start the GUI. If "Windows protected your PC" (SmartScreen) appears
   the first time, click "More info" and then "Run anyway" (the program is not code-signed).
3. Use the folder contents as a whole. Do not move `AxiCavity-FEM.exe` alone to another place (a shortcut is fine).

The EXE contains the GUI (including the EMRM-CAD sketcher components), Intel MKL PARDISO for faster solving of large meshes, and the 3D view.
Meshes are made by the bundled `mesher` folder (a separate program that includes gmsh). The same EXE also provides the command line
(Chapter 10) and batch runs of models (Chapter 11). Run it from the EXE folder in a Command Prompt or PowerShell:

```bat
AxiCavity-FEM.exe pillbox.axicav                                  :: start with a model opened
AxiCavity-FEM.exe run pillbox.axicav --set a=45                   :: same as axicavity-fem-run (Chapter 11)
AxiCavity-FEM.exe solve --type tm0 -m model.msh -o result.h5      :: same as axicavity-fem (Chapter 10)
AxiCavity-FEM.exe version                                         :: version and bundled parts (PARDISO, mesher, 3D view, modeling)
AxiCavity-FEM.exe selftest                                        :: self-test (solves a cylindrical cavity and compares with the analytic solution)
```

A file given at startup is opened: a model (`.axicav`) as it is; a version 3 project (`.axiproj`), a `.gmshproj` or an `.af`
is imported into a new model (Chapter 12); a result file (`.h5`) opens in the result plots.

If it does not work, and uninstalling:

- If a message such as "VCRUNTIME140.dll was not found" appears, install the Microsoft Visual C++ 2015-2022 Redistributable (x64,
  <https://aka.ms/vs/17/release/vc_redist.x64.exe>).
- Antivirus software may flag the program by mistake (it is an unsigned EXE built with Nuitka).
- Please report problems in GitHub Issues (attach the output of `AxiCavity-FEM.exe selftest` and the text from "?" > "About AxiCavity-FEM..." > "Copy details").
- To uninstall, just delete the folder. Settings (display language, recent models, window position and size) are stored in the registry under
  `HKEY_CURRENT_USER\Software\AxiCavity-FEM\v4`.

### Installing with pip (solver and command line)

Python 3.10 or later is required.

```bash
git clone https://github.com/TakuyaNatsui/AxiCavity-FEM.git
cd AxiCavity-FEM
pip install -e .
```

| extra | What it adds |
|---|---|
| (none) | Solver and command line (`axicavity-fem`; Chapter 10) |
| `accel` | Intel MKL PARDISO (`pypardiso`): solving large meshes (about 20,000 degrees of freedom or more) becomes several times faster (same results) |
| `dev` | Tests (pytest) |

The version 4 GUI (including the EMRM-CAD components) and batch runs of models (Chapter 11) are distributed only in the Windows version (the source is not published).
The GUI source up to version 3 remains in the GitHub history and tags (`v3.0.2` and others).

> The package name (`axicavity-fem`) and import name (`axicavity_fem`) are the same as in version 3, so installing replaces it.
> Only one version can be installed in a Python environment.

In a development environment (a Python with the GUI source), start the GUI with `axicavity-fem-gui [file]` or `python -m axicavity_fem.gui [file]`,
and batch runs of models with `axicavity-fem-run` (Chapter 11).

CLI examples (Chapter 10):

```bash
axicavity-fem solve --type tm0 -m mesh.msh --elem-order 2 --num-modes 10 -o result.h5
axicavity-fem post  --type tm0 -i result.h5 --cond 5.8e7 --beta 1.0
```

---

## 2. The Window

![Parts of the window](docs/images/v4_overview_en.png)

| No. | Where | What |
|---|---|---|
| 1 | **Quick Access Toolbar** | "New", "Open", "Save", "Undo", "Redo" |
| 2 | **"File"** | The file menu (New, Open, recent models, Save, Import, Export, Units and Precision, Language, Exit; Chapter 6) |
| 3 | **Tabs** | **"Sketch", "Physics", "Mesh", "Analysis", "Results"** are the stages of the work. Selecting a tab switches the stage (left to right in the order of the workflow). **"Manage"** (parameters) and **"View"** do not change the stage |
| 4 | **Ribbon** | The buttons of the selected tab. Hover over a button to see its description |
| 5 | **Center** | The sketch view (canvas). The horizontal axis is z and the vertical axis is r; the dash-dot line is the symmetry axis (r = 0), and r < 0 is hatched. In the "Physics" and "Analysis" stages the closed regions are filled and the curves are drawn in the colors of their boundary conditions. In the "Mesh" stage the mesh is overlaid. In the "Results" stage the view is replaced by the field plot (matplotlib) |
| 6 | **Panel on the right** | Settings of the stage: Physics (selection, closed regions, boundary conditions, check) / Mesh (lc, order, state, statistics) / Analysis (conditions, post, report, command preview) / Results (result history, mode, mode table, display). Not shown in the "Sketch" stage |
| 7 | **Status bar** | Hints for the next operation, z / r of the cursor |

The "?" at the top right is Help ("Manual", "About AxiCavity-FEM..."), and "^" minimizes the ribbon. The **log** (progress of mesh generation, analysis and import,
the equivalent CLI commands, errors) appears at the bottom of the window. It is hidden at first; show it with "View" > "Log" (also on the "Mesh" and "Analysis" tabs).
The positions of the panel on the right and the log are fixed. The window position and size are restored at the next startup.

### Workflow

```
Sketch (draw the shape) -> Physics (materials and boundary conditions) -> Mesh (checking is optional) -> Analysis (run) -> Results (fields, Q, R/Q)
```

- You can redraw the shape only in the "Sketch" stage. In the other stages the shape is only displayed; in the "Physics" stage you click to select closed regions and curves.
- You do not have to make a mesh in "Mesh"; it is made automatically when you run the analysis. Use "Mesh" when you want to check the number of elements,
  edge lengths and boundary-condition assignment beforehand (with the same settings, the analysis reuses the mesh).
- "Undo" (Ctrl+Z) and "Redo" (Ctrl+Y) work on everything: drawing, constraints, dimensions, parameters, physics, and the mesh and analysis settings.

---

## 3. Tutorial 1: Pillbox Cavity

We find the TM010 mode of a cylindrical cavity (pillbox) of length L = 100 mm and radius a = 50 mm (analytic solution f = c·j01/(2πa) = 2.2949 GHz).
The dimensions are made parameters so that you can change their values later. The finished model is the same as the example `examples/models/pillbox.axicav`.

1. At startup, an empty model (titled "Untitled") opens in the "Sketch" stage.
2. **Create the parameters**: Open the table with "Manage" > "Parameters". Click "Add Numeric", and enter `L` as the name and `100 mm` as the expression.
   Add `a` = `50 mm` in the same way (you can draw while the table stays open; Section 7.9).
3. **Draw the rectangle**: Choose "Sketch" > "Create" > "Corner Rectangle" (it is in the list under the ▼ of the "Rectangle" button). Click the origin
   (where the axes cross); the corner snaps to the origin (a coincident constraint, symbol C). Move the mouse to the upper right, and "Width" and "Height"
   appear in the input window (HUD) at the top left. Click the "Width" field and type `L`, press Tab to move to "Height", type `a`, and press Enter. The
   expressions you typed become dimensions, shown on the screen as `fx: 100.00 mm` and `fx: 50.00 mm` (`fx:` marks a dimension driven by an expression). Press Esc to end the tool.

   ![The rectangle tool (first point placed at the origin)](docs/images/v4_tut1_rect_en.png)

   You get the same result by clicking the second point, then adding dimensions to the bottom and left edges with "Constrain" > "Dimension" (key `D`) and entering `L` and `a` as their values (Section 7.6).
4. The line colors tell you whether the shape is fixed. Lines and points fixed by constraints and dimensions are black, lines that can still move are blue, and points that can move are orange. When everything is black,
   the shape is fully determined (fully constrained), and dragging a point does not move it.

   ![The pillbox sketch](docs/images/v4_tut1_sketch_en.png)

5. Open the **"Physics"** tab. The closed region is filled in light blue and the curves take the colors of their boundary conditions. The line on the axis (r = 0) is automatically `None` (gray);
   the others are the default `PEC` (orange). The closed-region table in the panel on the right contains `Vacuum` (ε_r = 1). In this example nothing is changed.

   ![The "Physics" stage](docs/images/v4_tut1_physics_en.png)

6. **"Mesh"** tab (optional): Enter `a / 10` in "Size lc" in the panel on the right and press Enter (`= 5 mm` is shown). When you click "Generate",
   you are asked where to save, because the model has not been saved yet (the mesh and results go into the model's data folder). Save it as `pillbox.axicav`, and
   generation starts; when it finishes, the mesh is overlaid on the view and its statistics appear in the panel on the right.

   ![The "Mesh" stage](docs/images/v4_tut1_mesh_en.png)

7. **"Analysis"** tab: In the panel on the right, set the type to `TM0 (axisymmetric)`, the wave to `standing wave` and the number of modes to `3`. Click "Run" on the ribbon; a confirmation before the run shows
   the analysis conditions, parameters, regions and materials, boundary conditions, mesh, output and commands. Click "Run". The progress flows in the log, and
   when it finishes the window switches to the "Results" stage and shows the field plot (if the model has not been saved, you are asked where to save it first).

   ![The "Analysis" stage](docs/images/v4_analysis_en.png)

   ![Confirmation before the run](docs/images/v4_run_confirm_en.png)

8. **"Results"**: In the mode table in the panel on the right, check that f of `#0` is 2.294851 GHz (analytic solution 2.294851 GHz) and Q is about 2.4e4.
   Clicking a row switches the plot to that mode. Double-clicking the plot shows H_θ, E_z and E_r at that point. The result history
   at the top of the panel on the right keeps `#1 TM0 standing wave - ...`.

   ![The "Results" stage](docs/images/v4_tut1_results_en.png)

9. Save with "Save" (Ctrl+S).
10. **Change a parameter**: In "Manage" > "Parameters", change the expression of `a` to `45 mm`; the shape follows (the dimension constraints are solved again).
    Entry `#1` in the result history is now marked "before shape change" (the result itself does not change). "Analysis" > "Run" creates `#2` (f0 ≈ 2.55 GHz).

---

## 4. Tutorial 2: Dielectric-Loaded Cavity

We place a dielectric disk of thickness t = 10 mm (ε_r = 9, tanδ = 1e-4) at the center of the cavity from Tutorial 1. The position and thickness of the disk and the material values
are also made parameters. The finished model is the same as the example `examples/models/dielectric_disk.axicav`.

1. Open the model from Tutorial 1 (`pillbox.axicav`, with `a` set back to `50 mm`) and save it as `dielectric_disk.axicav` with File > "Save As...".
2. **Parameters**: In "Manage" > "Parameters", add `zc` = `L / 2`, `t` = `10 mm`, `eps_c` = `9` and `tand` = `1e-4`.
   A row made with "Add Numeric" is a length (mm), so for `eps_c` and `tand` choose `ul` (no unit) in "Unit/Type" before entering the expression.
3. **Dividing lines**: Choose "Sketch" > "Line" (key `L`) and click on the bottom edge (z ≈ 45 mm) (the point snaps onto the line and gets the "Point on Object"
   constraint On). Click on the top edge directly above; Vertical (V) and On are added. Double-click or press Enter to end the polyline.
   Draw another line at z ≈ 55 mm. There are now three closed regions.
4. **Position dimensions**: With "Dimension", click the origin and then the lower end point of the first line, place the dimension horizontally (horizontal distance), enter `zc - t / 2` as the value and press
   Enter. For the second line it is `zc + t / 2`. The line positions are now driven by the parameters, and the shape is fully constrained.

   ![The disk's dividing lines and position dimensions](docs/images/v4_tut2_sketch_en.png)

5. **"Physics"**: Click the middle closed region to select it (orange outline) and click "Region" > "Material" on the ribbon. In the panel on the right, enter the name `Ceramic`,
   the material tag `ceramic`, ε_r `eps_c` and tanδ `tand` (press Enter in each field; the value, such as `= 9`, appears under the expression). A closed region with a material is filled
   in yellow. The lines between regions automatically become `None` (internal interfaces); they do not become walls.

   ![Material set on the disk](docs/images/v4_tut2_physics_en.png)

6. Click "Physics" > "Check"; any problems are shown in the panel on the right and in the log.
7. Run "Analysis" > "Run" (the mesh is regenerated because the shape has changed). The mode table gets the extra columns `Q_wall`, `Q_diel` and `P_diel`
   (1/Q = 1/Q_wall + 1/Q_diel). #0 is at 2.1564 GHz, lower than the empty cavity (2.2949 GHz). Because the disk fills only part of the cavity,
   Q_diel (about 2.3e5) is larger than 1/tanδ = 1e4. In the plot the dielectric interfaces are drawn as magenta dashed lines.

   ![Result of the dielectric-loaded cavity](docs/images/v4_tut2_results_en.png)

> tanδ is written into the mesh materials (`materials.json`) at solve time. If you change tanδ, redo the analysis with "Run", not with
> "Post Again". If you only changed the conductivity σ or β, "Post Again" is enough.

---

## 5. Tutorial 3: Traveling Wave (S-band, 1 cell)

We analyze one cell of an S-band traveling-wave accelerating structure (2π/3 mode, f = 2856 MHz, cell length L = c/f/3) using the prepared example
`examples/models/sband_tw_cell.axicav`. The shape is the same as `samples/s-band_1cell.gmshproj` of version 3.
For how to draw it, see Tutorials 1 and 2 and Chapter 7.

1. Open `sband_tw_cell.axicav` with File > "Open..." (if you cannot write to the example folder, copy the file to another place first and open it there,
   because saving and analysis create a data folder).
2. **Parameters and shape**: "Manage" > "Parameters" contains `f` = `2856 MHz`, `c` = `299792458 m/s`, `L` = `c / f / 3`, `a` = `22 mm` (iris radius),
   `b` = `45.37 mm` (outer radius) and `t` = `5 mm` (iris thickness). The "Unit/Type" of `c` is `m/s` and that of `f` is `GHz`. `L` is a speed divided by a frequency, so it is a length (34.99 mm).
   The sketch consists of the axis line (length L), the two end faces (length a; Equal `=`), the quarter circles at the iris tip (radius t/2; center On the end-face line `On`, tangent `T` to the disk face),
   the disk faces (vertical) and the outer wall (r = b), and it is fully constrained. When you change a parameter, the shape follows.

   ![Sketch of the S-band cell](docs/images/v4_tut3_sketch_en.png)

3. **"Physics"**: The two end faces (the lines at z = 0 and z = L) are set to `E-short` (blue). To set this yourself, click one line, hold Ctrl and click
   the other to select both, and click "Boundary Condition" > "E-short". In a traveling-wave analysis the end faces are joined as a periodic boundary, so even
   if left as PEC they are counted neither as walls nor in the wall loss ("Check" tells you so; up to 4.0.0 they were counted in the wall loss).

   ![The two end faces (E-short) selected](docs/images/v4_tut3_physics_en.png)

4. **"Analysis"**: The wave is set to `traveling wave`, the phases to `120` (phase advance per cell [deg]; `60,90,120` or `0:180:20` also work) and the number of modes to `2`.
   Click "Run".

   ![Traveling-wave settings](docs/images/v4_tut3_analysis_en.png)

5. **"Results"**: f of #0 is 2.856145 GHz (design value 2856 MHz). "Time phase" in the panel on the right rotates the instantaneous field. "Save GIF" on the ribbon
   saves an animation over time phase 0-360° (you can abort it in the progress dialog). The mode table shows the group velocity v_g, the attenuation constant α and P_flow.

   ![Traveling-wave result](docs/images/v4_tut3_results_en.png)

6. "3D View" on the ribbon shows the field as a solid revolved around the axis (Chapter 9).

   ![3D view](docs/images/v4_view3d_en.png)

7. To look at HOMs, set the type to `HOM` and the azimuthal orders to `0 1 2` in the panel on the right of "Analysis", and run. A selector for `n` appears in "Results",
   and the plot becomes two panels, E_θ / H_θ.
8. To tune the frequency, change the parameter `b` and run again. You can also tune it with a script (Recipe 3 in Chapter 11).

---
## 6. Files and Models

![The File menu](docs/images/v4_menu_file_en.png)

| Item | Description |
|---|---|
| New (Ctrl+N) | A new model (an empty sketch). If there are unsaved changes, you are asked first |
| Open... (Ctrl+O) | A model `.axicav`. Choosing a version 3 `.axiproj`, `.gmshproj` or `.af` file imports it (Chapter 12); choosing a result file `.h5` opens it in the result plot |
| Recent Models | Models opened or saved recently |
| Save (Ctrl+S) / Save As... (Ctrl+Shift+S) | `name.axicav` (the first save asks where to save) |
| Import > | Version 3 Project (.axiproj)... / Version 2 Geometry (.gmshproj)... / Superfish Input (.af)... (each creates a new model; Chapter 12) |
| Export > | See "Export" below |
| Units and Precision... | Display units and number of decimals for lengths and angles (see "Units" below) |
| Language... | Japanese / English (takes effect at the next start) |
| Exit (Ctrl+Q) | Asks for confirmation if there are unsaved changes, and also while an analysis is running |

The Quick Access Toolbar has "New", "Open", "Save", "Undo" (Ctrl+Z) and "Redo" (Ctrl+Y). The "?" at the top right has "Manual"
(opens this manual) and "About AxiCavity-FEM..." (version and bundled components = PARDISO, the mesh generation method, the 3D view, the modeling components; licenses;
a link to GitHub. "Copy details" copies this so you can paste it into a bug report).

![About AxiCavity-FEM](docs/images/v4_about_en.png)

### Export

![The Export menu](docs/images/v4_menu_export_en.png)

| Item | Description |
|---|---|
| EMRM-CAD File (.mcad)... | Writes the sketch, constraints and dimensions, and parameters to a file that EMRM-CAD can open. You choose the plane for the sketch and the axis to align with the symmetry axis (z) (the radius r takes the remaining direction). AxiCavity settings (materials of closed regions, boundary conditions, mesh, analysis) are not included. A file edited in EMRM-CAD cannot be brought back into AxiCavity |
| Version 2 Geometry (.gmshproj)... | Geometry that version 2.3 / 3 can open (the shape is written as numbers; constraints, dimensions and parameters are not included) |
| Superfish Input (.af)... | Only when there is one closed region with no holes and a closed outline (`.af` does not include boundary conditions) |
| Mesh (.msh + materials.json)... | Builds the mesh with gmsh and exports it (usable as is with the CLI in Chapter 10) |
| gmsh GEO (.geo)... | A gmsh .geo script (OpenCASCADE; the shape as numbers) |
| gmsh Python (.py)... | A script for the gmsh Python API (`build_model()`; the shape as numbers) |

Exported lengths are always in mm. To sweep parameters, vary them in the model (`--set` in Chapter 11), not in the exported file.

![Exporting a .mcad file](docs/images/v4_export_mcad_en.png)

### Units

![Units and Precision](docs/images/v4_units_en.png)

Use File > "Units and Precision..." to choose the length unit (mm, cm, m, in, etc.) and the number of decimals. This changes only how dimensions, coordinates and lc are displayed
and how numbers typed without a unit are read; the shape of the model does not change. The solver core always receives mm (the result plots and exported fields use m).
Parameter expressions can include units (`100 mm`, `2856 MHz`; Section 7.9).

### Model file format

```
pillbox.axicav                   model (sketch, constraints and dimensions, parameters, materials, boundary conditions, mesh and analysis settings; one file)
pillbox.axicav.data\
    command.log                  the equivalent CLI commands that were run (can be re-run as is)
    mesh\<date-time>\            meshes made with "Generate" (model.msh, model.materials.json, ...)
    results\0001-tm0-sw\         analysis results (number-kind: tm0-sw / tm0-tw / hom-sw / hom-tw)
        job.json, geometry.json, model.msh, model.materials.json
        model_SW_TM0.h5 / .txt                 solve output (same format as v2.3)
        model_SW_TM0_processed.h5 / .txt       post output
        model_SW_TM0_processed_report\index.html
        exports\                               exported fields
        result.json, log.txt
    batch\                       results of batch runs in Chapter 11 (not shown in the result history)
```

All results are kept as history. When the result history shows "before shape change", "before mesh change" or "before settings change", it means the shape or
settings were changed after that result was computed (the result itself is unchanged). Copy the model file together with its data folder to open it on another PC.
One model cannot be open in two windows at the same time (the second window tells you it cannot open it).

---

## 7. Sketch and Parameters

![The Sketch ribbon](docs/images/v4_ribbon_sketch_en.png)

In the Sketch stage you draw the shape with the same drawing, constraint and dimension tools as EMRM-CAD. The horizontal axis is z and the vertical axis is r (the unit is set in "Units and Precision"; mm by default),
and the horizontal axis (r = 0) is the symmetry axis. The calculation uses lines, arcs and circles; construction lines and centerlines (dashed) are not part of closed regions. Curves the calculation cannot use
(splines, ellipses, text) and the projection tools are not provided.

### 7.1 View navigation and selection

- **View**: Use the wheel to zoom in and out, drag with the middle button to pan, and use "View" > "Fit" (key `F`) to fit the whole shape in the window.
- **Selection**: Click to select points, curves, constraint symbols and dimensions (Shift adds, Ctrl toggles). Dragging from empty space left to right selects the items entirely inside the box
  (window selection); dragging right to left selects the items the box touches (crossing selection). Double-clicking a curve selects all curves connected
  at their end points. Clicking the same place again cycles through overlapping candidates (point -> curve -> axis).
- **Move and delete**: Drag selected points and curves to move them (the shape follows while keeping its constraints). Delete removes the selected items and the
  constraints and dimensions that use them.
- **Right-click**: Shows a menu of constraints and other commands that apply to the selection.
- **Origin and axes**: The origin (0, 0), the z axis (the horizontal line r = 0) and the r axis (the vertical line z = 0) are always there and cannot be deleted or moved.
  You can pick them as targets of constraints and dimensions (an axis acts as an infinite straight line).

### 7.2 Drawing tools ("Create" panel)

A button with a ▼ opens a list of related tools when pressed (the last tool used stays on the face of the button). When you choose a tool, the next step is shown
in the status bar. Esc ends the tool and returns to selection.

| Button | Key | Operation |
|---|---|---|
| Line | `L` | Click to connect points one after another (a polyline). Double-click or press Enter to finish; clicking the first point closes the outline and finishes |
| Circle / Three Point Circle / Tangent Circle | `C` | Center and a point on the circle / three points on the circle / a circle tangent to three lines |
| Centerpoint Arc / 3 Point Arc / Tangent Arc | | Center -> start -> end (in the direction you move the cursor around) / start -> end -> a point on the arc / an arc that continues tangentially from the end point of a line or arc |
| Corner Rectangle / Three Point Rectangle / Center Rectangle / Three Point Center Rectangle / Parallelogram / Rounded Rectangle | | Two opposite corners (the others: a tilted rectangle, from the center, three corners, a rectangle with rounded corners) |
| Center to Center Slot / Overall Slot / Center Point Slot / Three Point Arc Slot / Center Point Arc Slot | | Slot shapes (both ends semicircular) |
| Polygon | | Center and radius (number of edges and inscribed / circumscribed in the HUD) |
| Fillet / Chamfer | | Click the two lines that form a corner to round it with a tangent arc / cut it off (radius and distance in the HUD; "Equal" links fillets with the same radius). Works only on corners between two lines |
| Point | | Places a point only |
| Centerline / Construction Line | | Helper lines (dashed; not part of closed regions) |

Drawn items are joined at their end points by coincident constraints, and horizontal, vertical, tangent and other constraints are added automatically to match the shape.

### 7.3 Numeric input (HUD)

While you draw, an input window (HUD) appears at the top left of the view. Instead of placing positions with the mouse, you can type numbers to define the shape; the typed values remain
as dimensions.

| Tool | Fields |
|---|---|
| Line | "Length", "Angle" (counterclockwise from the z axis) |
| Circle | "Diameter" |
| Arc (centerpoint) | "Radius", "Angle" |
| Rectangle | "Width", "Height" (plus "Radius" for a rounded rectangle) |
| Slot | "Length" and "Width" for straight slots, "Width" for arc slots |
| Polygon | "Radius", "Number of edges", "Type" |

- After clicking the first point, typing a number puts it in the first field. Tab moves to the next field (Shift+Tab to the previous one), Enter confirms (same as "Confirm"),
  and Esc discards the shape in progress (Esc again ends the tool).
- Fields also accept expressions: units (`25 mm`), arithmetic (`40 + 2 * 5`) and parameter names (`L`, `a / 2`). If the first character is a letter, click the field
  first and then type. Dimensions defined by an expression are marked `fx:`.
- You can move the HUD by dragging its top bar.

### 7.4 Automatic constraints and snapping

| Aid | Description |
|---|---|
| Constraint inference | Horizontal and vertical (within 2°), parallel and perpendicular (within 5°; relative to the line the cursor last hovered over), and tangent from the end point of an arc are shown by a symbol at the lower right of the cursor (H, V, //, ⊥, T); clicking adds the constraint |
| Snapping | Snaps to end points, points, the origin, centers, midpoints, intersections, quadrant points, tangent points, perpendicular feet, on a line and **on an axis**, and adds coincident, point on object, midpoint and similar constraints |
| Point alignment | Hover over an existing point and then move away: a dotted line appears where z or r lines up with that point, and the cursor snaps to it (no constraint is added) |

- **A point snapped onto an axis** gets "Point on Object (axis)"; after that, dragging only slides it along the axis and it never leaves the axis
  (same as "Fix to r=0" in version 3).
- Clicking with Ctrl held adds no inferred constraints for that click. Snapping to the grid is off by default.

### 7.5 Constraints ("Constrain" panel)

| Constraint | Symbol | Meaning |
|---|---|---|
| Coincident | C | Makes two points coincide (also with the origin) |
| Point on Object | On | Places a point on a line, circle, arc or axis |
| Collinear | ≡ | Places two lines on the same straight line |
| Horizontal / Vertical | H / V | Makes a line or two points horizontal (z direction) / vertical (r direction) |
| Parallel / Perpendicular | // / ⊥ | Makes two lines parallel / perpendicular |
| Tangent | T | Makes a line tangent to a circle or arc, or two circles or arcs tangent to each other |
| Concentric | ◎ | Makes the centers of two circles or arcs coincide |
| Equal | = | Makes two lines equal in length, or two circles or arcs equal in radius |
| Midpoint | M | Places a point at the midpoint of a line or arc |
| Symmetric | ][ | Makes two points, lines, circles or arcs symmetric about a line (select the line last) |
| Fix | F | Fixes a point or item at its current position |

- **How to add**: Select the items and press the constraint button, press the button and click the items in turn (Esc to finish), or select the items and right-click;
  any of these works. With three or more items selected, horizontal, vertical and fix are applied to each item, and coincident, point on object, parallel, tangent, concentric and equal
  are applied in pairs with the first selected item.
- **Display**: Toggle with "Show Constraints" (symbols), "Show Dimensions" and "Show All Degrees of Freedom" (arrows on points that can still move; no arrows appear in a sketch
  whose dimensions use parameter expressions). Lines that can still move are drawn blue, points that can move orange, and fixed lines and points black. "Select Associated Constraints"
  selects the constraints on an item, and "Select Associated Geometry" selects the items a constraint uses.
- **Conflicts**: If you try to add a constraint or dimension that contradicts existing ones, "Conflicting Constraints" appears and the shape does not change (choose from "Cancel",
  "Make the New Dimension Driven" and "Delete Checked and Add").

### 7.6 Dimensions

Press "Constrain" > "Dimension" (key `D`), click the item(s) to dimension (two in turn if needed), click where to place it, type a number (or an expression) in the HUD's "Value"
and press Enter. The kind is decided by the selected items and the placement (you can change it with "Type" in the HUD).

| Selection | Dimension |
|---|---|
| One line, or two points | Length (aligned), horizontal, vertical |
| A point and a line | Distance from the point to the line (picking a centerline gives twice the distance = the diameter of the body of revolution) |
| Two lines | Angle (distance if parallel) |
| Three points | Angle at three points |
| Circle / arc | Diameter (or radius) / radius (or diameter, central angle, arc length) |
| Circle and circle, circle and line | Center-to-center, minimum and maximum distance (version 3's "distance between circle and line" is the minimum) |
| Origin and point | Horizontal and vertical distance (= the z and r coordinates of the point) |

- Axes can also be picked as lines (distance from a point to the z axis = r coordinate, the gap between a circle and the axis, and so on).
- To change a value, double-click the dimension's number in the view (expressions are allowed). Dragging the number moves only its display position.
- Switch the display with "Format" > "Show Dimensions as Values" / "Show Dimensions as Names" (`d0` etc.) / "Show Dimensions as Expressions" (`d0 = L`).
- **Driven dimension**: A dimension that only measures the current value without defining the shape (shown in parentheses). Select the dimension and use "Format" > "Toggle Driven Dimension" to switch.
- Dimensions are named automatically (`d0`, `d1`, ...). Renaming them in the parameter table lets other expressions refer to them (Section 7.9).

### 7.7 Editing ("Modify", "Pattern" and "Format" panels)

| Button | Description |
|---|---|
| Move / Copy / Rotate / Scale / Stretch | Moves / copies / rotates / enlarges or shrinks the selected items about a base point / moves only some of the points |
| Trim Entities | Removes the part of a curve between intersections (click; drag across to trim several at once) |
| Extend | Extends the end of a curve to the nearest intersecting curve |
| Split / Divide | Splits at the nearest intersection (a circle into two arcs) / splits into a given number of equal parts |
| Offset | Creates a parallel curve (distance) |
| Mirror / Rectangular Pattern / Circular Pattern | Copies symmetrically about a line / copies in an array |
| Edit Pattern or Offset | Changes the values of a pattern or offset you created |
| Select Chain | Selects curves connected at their end points |
| Delete Sketch Items / Delete All Sketch Geometry / Delete All Sketch Constraints | Deletes the selected items (same as Delete) / everything / all constraints only |
| Repair Sketch | Fixes constraints with broken references and similar problems |
| Copy / Cut / Paste | Sketch items via the clipboard (Ctrl+C / Ctrl+X / Ctrl+V) |
| Construction | Switches the selected curves between construction lines and normal lines (construction lines are not part of closed regions) |
| Toggle Driven Dimension / Show Construction Geometry / Show Dimensions as Values, Names, Expressions | Section 7.6 |

Every edit is undone with a single "Undo".

### 7.8 Version 3 drawing operations and their v4 equivalents

| Version 3 | Version 4 |
|---|---|
| Select tool, Shift to add, Delete | Click, Shift, drag (window, crossing), Delete. There is no Select All (Ctrl+A); enclose the whole shape with a window selection |
| Line, rectangle, circle, arc, polygon, point, fillet, construction line | The related tools in "Create" (polygon = "Polygon"; construction line = "Construction Line" or "Format" > "Construction") |
| Insert point (a point at the middle of a curve) | "Modify" > "Divide" with 2 parts. To split at an intersection, use "Split" |
| Delete point (joins the neighbors with a straight line) | Delete the two curves connected to the point and reconnect the end points on both sides with "Line" (it snaps to end points, so coincident constraints are added) |
| Line -> arc / Arc -> line | Delete the curve and reconnect the same end points with "3 Point Arc" (the third point sets the bulge) or "Line" |
| Reversing the direction of an arc | Delete the arc and redraw it with "3 Point Arc", placing the third point on the opposite side |
| Close outline | Click the two end points with "Line" |
| Split at intersections | Not needed (closed regions are found without cutting curves). To change the boundary condition on only part of a curve, split it with "Split" |
| Fix to r=0 / Fix to z=0 | Select the point and the z axis (r axis) and apply "Point on Object". Points snapped onto an axis while drawing get it automatically |
| Expressions for the Z / R of a point | Write the expression in a horizontal / vertical distance dimension between the origin and the point |
| Expressions for the center and radius of an arc | Write the expressions in the dimensions for the center position and the radius |
| Degrees of freedom in the constraint list | The colors of lines and points (black when fully determined) and "Show All Degrees of Freedom". For the constraints on an item, right-click > "Select Associated Constraints" |
| The dimension "distance between circle and line" | "Minimum" for a circle-and-line dimension |
| Units... (convert values / relabel only) | File > "Units and Precision..." (display unit only; calculations use mm. There is no relabel only) |
| Axis range, grid, point numbers and layout reset in the View tab | Not provided (use Fit, the wheel and the middle button) |

When you delete a curve and redraw it, the boundary condition assigned to that curve is removed (check and reassign it in the boundary condition table on the panel on the right in "Physics").

### 7.9 Parameters ("Manage" > "Parameters")

![The parameter table](docs/images/v4_params_en.png)

The parameter table opens from any stage with "Manage" > "Parameters", and you can keep it open while drawing or changing settings.

| Column | Description |
|---|---|
| Parameter Name | The name (double-click to change; starts with a letter, then letters, digits and `_`) |
| Unit/Type | Lengths such as `mm` `cm` `m` `in`, `deg` `rad`, quantities such as `Hz` `GHz` (frequency), `m/s` (speed), `S/m` (conductivity), `ul` (unitless), integer, true/false, text |
| Equation | The expression for the value (see the table below) |
| Value | The evaluated value |
| Comment / Used In | A description / the dimensions and fields that use the parameter |

- The upper group **"Dimension Parameters"** holds the sketch dimensions (`d0`, `d1`, ...), and the lower group **"User Parameters"** holds the ones you create.
- "Add Numeric" (adds a row with a length of 1 mm), "Add Text", "Add True/False", "Delete", "Move Up", "Move Down", "Delete Unused",
  "Import CSV...", "Export CSV...", "Close". A parameter that is in use cannot be deleted (the names of the fields that use it are shown).
- For unitless values such as ε_r and tanδ, set "Unit/Type" to `ul`. For a speed such as the speed of light choose `m/s`, and for a frequency choose `Hz` or `GHz` before typing the
  expression (an expression whose unit does not match "Unit/Type" is rejected). Values are displayed in GHz for frequencies, m/s for speeds and S/m for conductivities

**Writing expressions**:

| Element | Examples |
|---|---|
| Numbers (integer, decimal, exponent) | `10`, `2.5`, `1e-3` |
| Numbers with units | `100 mm`, `30 deg`, `2856 MHz`, `299792458 m/s`, `5.8e7 S/m` |
| Arithmetic, powers, parentheses | `(L - t) / 2`, `2 ^ 3` (power is `^`) |
| Parameter and dimension names | `L / 2`, `${L} / 2`, `d0 * 2` |
| Constants | `pi` |
| Functions | `sin` `cos` `tan` (the argument is an angle; a unitless number is in degrees), `asin` `acos` `atan` `atan2` (the result is an angle), `sqrt` `abs` `min` `max` `round` `floor` `ceil` `log` `exp`, `if_(condition, value if true, value if false)` |

- **Only expressions with consistent units are accepted**: `c / f / 3` (speed / frequency) is a length; `10 mm + 5 deg` is an error. A number written without a unit is read in the unit of
  its field (for a length field, the length unit in "Units and Precision"; for an angle field, degrees).
- An expression with an error (unknown name, unit mismatch, circular reference) is rejected before it is applied, and the reason is shown below the table (the model does not change).
- **Where expressions can be used**: dimension values, HUD fields, the mesh lc, ε_r, μ_r and tanδ of closed regions, and the analysis predicted frequency (GHz), wall conductivity (S/m) and β.
- When you change a parameter, the constraints and dimensions are solved again and the shape follows. The parameters used for an analysis are shown in the confirmation before the run, and are kept in the result history (the tooltip shown
  when you hover the mouse) and in `result.json` in the result folder.
- Differences from version 3: power is `^`, not `**`; trigonometric arguments are in degrees (radians in version 3); the constant `e` is `exp(1)`. When you import a version 3
  file, its expressions are converted to this syntax (Chapter 12).

### 7.10 Closed regions

Closed regions (closed outlines) are found automatically from lines, arcs and circles (construction lines and centerlines are not used). Curves may cross; you do not need to cut them.
Material settings assigned to a closed region in "Physics" stay with the same closed region when you change the shape by drawing. When a closed region disappears, its settings are not silently
moved to another closed region; they are listed as "assignments not found" in the panel on the right in "Physics" (remove them with "Delete the Assignments Not Found").
A setting found again by its sample point shows "found again" in its status (choosing the kind again stores it for the current shape).

---
## 8. Physics, Mesh and Analysis

### Physics

![The Physics ribbon](docs/images/v4_ribbon_physics_en.png)

| Button | Description |
|---|---|
| Material | Makes the selected closed region a material region (set the name, material tag, ε_r, μ_r and tanδ in the panel on the right) |
| Not Computed | Excludes the selected closed region from the calculation (a hole such as a metal insert; its outline is PEC by default) |
| Default | Clears the settings of the selected closed region (it goes back to Vacuum) |
| PEC / E-short / M-short / None | Assigns a boundary condition to the selected curves |
| Automatic | Clears the setting of the selected curves and returns them to the automatic choice |
| Check | Checks whether the model can be computed (shape, boundary conditions, materials, end faces for traveling waves) and lists errors and warnings in the panel on the right and in the log (the same check also appears in the confirmation before an analysis run) |
| Fit | Fits the whole shape in the view |

Click a closed region or a curve to select it (Ctrl / Shift + click adds curves).

![The Physics panel on the right](docs/images/v4_panel_physics_en.png)

Panel on the right: **Selection** (the fields of the selected closed region; under each expression its evaluated value is shown, like `= 9`; for curves, the number of curves and their boundary condition), the **Regions** table (name, kind,
material tag, ε_r, tanδ, state), the **Boundary Conditions** table (curve, boundary condition, source) and the **Check** list.

Unless you set one explicitly, the boundary condition is chosen automatically: **internal interfaces** (curves shared by two closed regions) and **lines on the axis** (r = 0) get `None`, everything else gets
`PEC`. The "Source" column of the Boundary Conditions table shows where it comes from (set / auto: internal interface / auto: axis / default). The colors are the same as in version 2.3 (PEC orange / E-short blue / M-short green /
None gray). Closed regions are filled light blue for Vacuum, yellow for a material and gray hatching for Not Computed (the selected closed region has an orange outline, selected curves are thick yellow).
To see the boundary-condition colors in the Sketch stage too, use "View" > "Boundary Colors".

| Boundary condition | Meaning | Typical use |
|---|---|---|
| `PEC` | Perfectly conducting wall (tangential E = 0). Counted in the wall loss | Cavity walls |
| `E-short` | Electric-wall (tangential E = 0) symmetry plane. Not counted in the loss | End faces for traveling waves, E symmetry planes |
| `M-short` | Magnetic-wall (tangential H = 0) symmetry plane | H symmetry planes |
| `None` | Does nothing (internal interfaces, axis, openings) | Borders between regions, axis |

Closed regions: the material tag uses `[a-z0-9_]` (names that equal a boundary condition, such as `PEC`, are not allowed; if it is empty it is made from the name). A closed region without settings is `Vacuum` (ε_r = 1).
You cannot run an analysis if there is no closed region to compute.

### Mesh

![The Mesh ribbon](docs/images/v4_ribbon_mesh_en.png)

| Item | Description |
|---|---|
| Size lc (panel on the right) | Node spacing (expressions allowed; for `a / 10` it shows `= 5 mm`) |
| Order (panel on the right) | 2nd order (recommended) / 1st order. **The geometric order of the mesh = the element order of the analysis** (one setting). Order 2 is recommended for shapes with arcs and for HOM |
| State / Statistics (panel on the right) | Whether the mesh is up to date (the analysis uses it as is) or needs regeneration. Nodes, elements, mean edge length, elements per closed region, edges per boundary condition, generation time |
| Generate / Stop | Runs gmsh in a child process (the model is saved first) |
| Show Mesh | Overlays the mesh on the sketch (in boundary-condition colors; dielectric interfaces in magenta) |
| Open Folder | The folder of the generated mesh |

![The Mesh panel on the right](docs/images/v4_panel_mesh_en.png)

When you change the shape or the mesh settings, the mesh becomes "needs regeneration" and is rebuilt when you run the analysis (changing material values does not rebuild it; the analysis uses the current material
values). File > "Export" > "Mesh (.msh + materials.json)..." writes the mesh to any location (it can also be used as is with the version 2.3 CLI).

### Analysis

![The Analysis ribbon](docs/images/v4_ribbon_analysis_en.png)

![The Analysis panel on the right](docs/images/v4_panel_analysis_en.png)

| Item | Description |
|---|---|
| Type | `TM0 (axisymmetric)` / `HOM` (azimuthal orders n separated by spaces, e.g. `0 1 2`) |
| Wave | `standing wave` / `traveling wave` (phase [deg]: `120`, `60,90,120`, `0:180:20`) |
| Number of modes | The number of modes to compute |
| Predicted frequency [GHz] | If given, modes are returned starting from those closest to this frequency (the shift of shift-invert; expressions allowed: `2.856`, `f`). If empty, the search starts near an automatic shift (c/(4 r_max) for TM0, c/(2 r_max) for HOM). In reentrant cavities, long coaxial structures and cavities with a lot of dielectric, the lowest mode can be below this (TM0 warns when it may miss it; a known limitation) |
| Element order | Same as the order on the Mesh tab (display only) |
| Parameter calculation (post) | Run post after solve / wall conductivity [S/m] (expressions allowed: `5.8e7 S/m`) / β = v/c (TM0) |
| HTML report | Add a GIF for traveling waves / overlay the mesh / time phase / resolution |
| Run | Preview of the equivalent CLI command, check results, state (the "Run analysis" button in the panel on the right does the same as "Run" on the ribbon) |

| Button | Description |
|---|---|
| Run | Check -> (save location if the model is unsaved) -> confirmation before the run (figure in Section 3) -> auto-save -> in a child process (mesh ->) solve -> post |
| Cancel | Stops at the boundary between steps (mesh -> solve -> post). It does not stop in the middle of the eigenvalue calculation |
| Force Stop | Ends the child process immediately (the output of the running step is not kept; the result of a finished solve is kept and you can use Post Again; asks for confirmation) |
| Post Again | Re-runs post with new σ and β on the displayed result (if nothing is displayed, the selected result or the newest finished one); the result is updated. Also use it to fix results of TM0 traveling waves from 3.0.0 and earlier, and of TM0 and HOM with a dielectric on the axis. Results marked "run the analysis again" in the table in Chapter 13 are not fixed by post, so run the analysis again. If only the post of an analysis fails or is canceled, the stage stays the same and that result becomes the displayed one, so you can fix it from here. If Post Again fails, the result shows an error (the values of the previous post remain, but they are not for the current σ and β). After Cancel or Force Stop it shows as canceled (Cancel stops at a step boundary, so it holds either the old values or the new ones). In every case, pressing it again fixes it |
| Create Report / Open Report | `..._report/index.html` (figures, tables, GIFs for traveling waves). The target is the same as for Post Again |
| Log | Shows / hides the log |

Executed commands are kept in the log and in `command.log` in the form `[0001-tm0-sw] axicavity-fem solve ...`. You can run them again as they are in the result folder.

---

## 9. Results and Display

### Results

![The Results ribbon](docs/images/v4_ribbon_results_en.png)

| Button | Description |
|---|---|
| 3D View | Opens a 3D view of the body of revolution in a separate window (see "3D view" below) |
| Fit | Resets the plot view |
| H Color / E Lines / Vectors / Mesh / E on Walls | Display toggles (E Lines and E on Walls are TM0 only) |
| Save GIF | Animation of the time phase 0 to 360 deg for traveling waves (number of frames, fps) |
| Field in an Area (dropdown: Field in an Area / Field on a Line / Field on the Axis) | Samples on an area (grid) / a line / the axis r=0 and writes h5 / txt (same as `export` in Chapter 10: scaling to a target wall loss, instantaneous values for traveling waves, scale factor, format). The files go to `exports\` in the result folder and the command is kept in `command.log` |
| Save PNG | Saves the current plot as PNG |
| Open Result File... | Opens an h5 from outside the model (output of the CLI or version 2.3) |
| Open Folder | The folder of the displayed result |

![The Results panel on the right](docs/images/v4_panel_results_en.png)

Panel on the right:

- **Result history**: click a row to display that result. Right-click to rename, open the folder or delete. Hovering the mouse shows the
  parameters used for the calculation. For marks such as "before shape change", see Section 6.
- **Mode to show**: azimuthal order n (HOM) / phase (traveling wave) / mode / time phase (traveling wave).
- **Mode table**: the columns present in the result among # / f / Q / Q_wall / Q_diel / R/Q / R/Q_eff / T / Z / Z_eff / V_eff / V_acc / U / P_loss / P_diel / P_flow / v_g / α / v_ph.
  R/Q, T and Z are quantities without the transit-time factor and only for TM0 standing waves; _eff means the quantity includes T². Click a row to show that mode.
- **Display**: number of E lines, vector grid nz x nr, and so on. **Field values**: the values at the point you double-click in the plot.

Reading the plot (TM0): color is H_φ, the blue-violet lines are electric field lines (contours of Ψ = r·H_φ), arrows are (E_z, E_r), thick black lines are PEC, dashed magenta lines are dielectric interfaces,
and red arrows (E on Walls) are the electric field on PEC. For HOM, E is on the left (color E_θ, arrows E_z, E_r) and H on the right (color H_θ, arrows H_z, H_r). The unit is m.

When an analysis finishes, its result is displayed automatically. When you reopen the model, the result that was displayed before is shown.

### 3D view (pyvista)

![3D view](docs/images/v4_view3d_en.png)

"Results" > "3D View" opens a separate window that shows the 2D field revolved around the z axis as a solid (for TM0 / HOM and standing / traveling waves alike).
It follows the displayed result (n / phase / mode / time phase) automatically, so you can view it side by side with the 2D plot.

| Item | Description |
|---|---|
| Wall | The surface made by revolving the cavity wall (semi-transparent; opacity slider). Colored by the field on the wall |
| Meridian planes | The cross-sections at φ = 0 and 180 deg (the 2D plot placed in 3D). With a revolution angle below 360 deg they become the cutaway faces |
| Cross-section z = const | Slices the body; move z with the slider. For HOM the cos(nφ) pattern is visible |
| Revolution angle | 30 to 360 deg. Below 360 deg the body is cut away as a sector to show the inside |
| Colored quantity | \|E\| (default) / E_z / E_r / E_φ / \|H\| / H_z / H_r / H_φ. The range is fixed at the maximum of the amplitude, so it does not flicker during animation |
| Divisions in φ | Fineness of the body of revolution (default 48; increase it for large n in HOM or for a smoother look, decrease it for large meshes) |
| Arrows | Places E or H arrows at points of a rectangular grid (not at mesh nodes; the field is interpolated at the grid points). "grid on planes" uses the displayed meridian planes (z x r) and cross-section (x x y); "grid in volume" uses an x x y x z grid. The divisions are set separately for z and xy (default 30 / 30; on the meridian planes, half of that along r). The length is proportional to the magnitude |
| Field lines (TM0) | Places the 2D E lines (contours of Ψ = r·H_θ) at the given number of positions around φ. The line spacing shows the field strength |
| Iso / Front / Top / Side | Viewpoint. Left drag rotates, right drag zooms, middle drag pans, `F` fits all |
| Play / Stop | Cycles the time phase of a traveling wave from 0 to 360 deg (for HOM you can see rotating modes) |
| Save PNG... / Save GIF... | Saves the 3D view as PNG and the traveling-wave animation as GIF (number of frames and fps; keeps the current viewpoint) |

The φ dependence of HOM follows the e^{jnφ} convention: E_z, E_r and H_φ go as cos(nφ), and E_φ, H_z and H_r as sin(nφ) (for standing waves the orientation puts an antinode of E_z
at φ = 0; the orientation of degenerate modes is arbitrary).

### View

![The View ribbon](docs/images/v4_ribbon_view_en.png)

| Button | Description |
|---|---|
| Fit | Fits the whole shape in the view (in the Results stage it resets the plot; key `F`) |
| Boundary Colors | Shows the boundary-condition colors as thick lines under the curves in the Sketch stage too (in the Physics and Analysis stages they are always shown) |
| Minimize Ribbon / Full Screen / Log | Window display |

The parameter table is under "Manage" > "Parameters" (Section 7.9).

![The Manage ribbon](docs/images/v4_ribbon_manage_en.png)

---

## 10. Command Line (CLI)

The CLI is the same as in version 2.3 (command name `axicavity-fem`). In the Windows version, write the command after the EXE name, as in `AxiCavity-FEM.exe solve ...`.
The commands the GUI runs internally are in `command.log`; if you make the result folder the working folder, you can rerun them with the same commands.

```bash
# Standing-wave TM0 (2nd-order elements, 10 modes)
axicavity-fem solve --type tm0 -m model.msh --elem-order 2 --num-modes 10 -o model_SW_TM0.h5
# Starting near a predicted frequency
axicavity-fem solve --type tm0 -m model.msh --elem-order 2 --num-modes 4 --target-freq 2.856 -o band.h5
# HOM (azimuthal orders 0 / 1 / 2)
axicavity-fem solve --type hom -m model.msh --elem-order 2 --num-modes 10 --az-order 0 1 2 -o model_SW_HOM.h5
# Traveling wave (phase 120 deg; for a scan use "0:180:20")
axicavity-fem solve --type tm0 -m model.msh --elem-order 2 --num-modes 10 -o model_TW_TM0.h5 -p 120
# Post-processing (Q, R/Q, V_eff, U, P_loss, P_flow, group velocity, attenuation)
axicavity-fem post --type tm0 -i model_SW_TM0.h5 -o model_SW_TM0_processed.h5 --cond 5.8e7 --beta 1
# HTML report (add --animate for GIFs of traveling waves)
axicavity-fem report --type tm0 -i model_SW_TM0_processed.h5 -o model_SW_TM0_processed_report
# Field map (rectangular area, scaled to 1 kW wall loss)
axicavity-fem export --type tm0 -i model_SW_TM0_processed.h5 -o field_area --shape area --z-range 0,0.1 --r-range 0,0.05 --nz 200 --nr 100 --scale-to-power 1000
# On the axis (instantaneous traveling-wave values, time phase 30 deg)
axicavity-fem export --type tm0 -i model_TW_TM0_processed.h5 -o field_axis --shape axis --npts 500 --phase 120 --instant --time-phase 30
# PNG
axicavity-fem plot --type tm0 -i model_SW_TM0.h5 -m 0 -o map.png
# Structure of the HDF5 file
axicavity-fem info -i model_SW_TM0.h5
```

For a mesh with dielectrics, `solve` automatically reads the `.materials.json` with the same name as the `.msh` (made by File > "Export" > "Mesh (.msh + materials.json)...")
(you can also give it explicitly with `--materials`).

### Analyzing a model (`.axicav`) directly

To analyze a model made in the GUI with changed parameters (scans, tuning), use `axicavity-fem-run` (`AxiCavity-FEM.exe run` in the Windows version). See Chapter 11.

### Specifying phases (`-p/--phase`)

| Form | Example | Meaning |
|---|---|---|
| Single value | `-p 120` | 120 deg |
| List | `-p "60,90,120"` | 3 points |
| Range | `-p "0:180:20"` | 0 to 180 deg in 20 deg steps |

`-p 0` (or no `-p`) gives a standing wave; any other value gives a traveling wave.

### Text output

`solve` / `post` write a `.txt` with the same name next to the HDF5 file (analysis conditions and the frequency of each mode; for post also Q, R/Q, V_eff, U, P_loss, P_flow,
group velocity and attenuation constant). The same file is also placed in the result folders of the GUI.

### Exporting field data (`export`)

| `--shape` | Description | Arguments |
|---|---|---|
| `area` | Grid on a rectangular area | `--z-range`, `--r-range`, `--nz`, `--nr` |
| `line` | Straight line between 2 points | `--p1 z,r`, `--p2 z,r`, `--npts` |
| `axis` | On the axis r = 0 | `--z-range`, `--npts` |

Common options: `--scale-to-power P` (scales so that the wall loss is P [W]; requires post), `--scale` (scale factor),
`--instant` (instantaneous real values for traveling-wave TM0; the default is the complex amplitude), `--time-phase`, `--format {h5,txt,both}`.
The HDF5 `attrs` hold the metadata (frequency, phase, scale ...); the TXT file has the same content and the column names in its `#` header.

The following items tell how the field is normalized (since 4.0.2; they are the values of **the field as written**, that is, after the scale factor).

| Item | Description |
|---|---|
| `stored_energy_J` | Stored energy U [J] |
| `wall_loss_W` | Wall loss [W] (equal to the given value when `--scale-to-power` is used) |
| `dielectric_loss_W` | Dielectric loss [W] (0 without tanδ) |
| `total_loss_W` | Dissipated power = wall loss + dielectric loss [W] |
| `normalization`, `scale_to_power_W` | Whether a target wall loss or a scale factor was used; the target wall loss [W] (only when given) |
| `scale_factor` | Factor applied to the eigenvector as solved |

U and the losses are time averages for the whole mesh (one cell for traveling waves). They do not depend on the exported range or on `--instant`. The losses are for
the conductivity used in post, so they are `nan` for results without post (U is still written). To convert to another U or power, multiply the field by √(wanted value / written value).

For HOM with n >= 1, the wall loss P is the value for the e^{jnφ} field (|H| uniform around the full circumference). If you read the exported amplitude as the peak value of a mode with a cos(nφ) orientation,
the wall loss of that mode is half of P (U is also half, and Q is the same).

---
## 11. Analyzing Models from the Command Line and Python (batch)

A model made in the GUI (`.axicav`) can be analyzed from the command line or from Python without opening the GUI. When you change a
parameter value, the constraints and dimensions are solved again just as in the GUI, and then the mesh is made. This lets you write
**parameter scans** and **tuning to a target frequency** for a shape that you drew and constrained in the GUI.

| Purpose | What to use |
|---|---|
| Run one analysis with changed parameters, or call it from a script | `axicavity-fem-run` (`AxiCavity-FEM.exe run` in the Windows version; Section 11.2) |
| Write scans and optimizations in Python | `Project` in `axicavity_fem.gui.batch` (a development environment with the GUI source installed; Section 11.3 onward) |
| Solve a `.msh` you already have as it is | `axicavity-fem solve / post` in Chapter 10 |

The computation follows the same path as "Run" in the GUI (model shape -> mesh with gmsh -> `solve` -> (`post`)) and gives the same
numbers. Unlike the GUI, which uses a child process, it computes inside the process that runs the command or Python. **The original
model file is not modified** (a working copy is opened, so it also works on a model that is open in the GUI).

> The pip version (Chapter 1) does not include the features of this chapter. Use `AxiCavity-FEM.exe run` of the Windows version. From Python
> you can call it as a child process (Recipe 10 in Section 11.8).

### 11.1 A first example

```python
from axicavity_fem.gui.batch import Project

p = Project.open("cav.axicav")       # a model saved in the GUI
print(p.params)                      # {'L': '100 mm', 'a': '50 mm'}  parameter name -> expression
p.set_params(a=45)                   # set parameter a to 45 mm (a bare number uses the parameter's current unit; the shape follows)
p.analysis.numModes = 4              # analysis settings can be changed directly too
r = p.run()                          # mesh -> solve -> post
print(r.frequencies())               # [2.5498 2.9578 3.9357 5.1696]  resonant frequencies [GHz]
print(r.values("Q"))                 # Q (value from post)
print(r.dir)                         # result folder (h5 / txt)
p.close()                            # clean up the working copy (or use: with Project.open(...) as p:)
```

`p.run()` does not modify the original `.axicav`. To keep the changed state, save it under another name with `p.save_as("cav_a45.axicav")`.

### 11.2 Command line `axicavity-fem-run`

Use this to run a single analysis without writing Python. In the Windows version it is `AxiCavity-FEM.exe run ...`; in a development
environment it is `axicavity-fem-run ...` (`python -m axicavity_fem.gui.batch` is the same).

```bash
axicavity-fem-run cav.axicav                               # analyze as is (mesh -> solve -> post)
axicavity-fem-run cav.axicav --set a=45 --set t=6 --modes 4 --json out.json
axicavity-fem-run cav.axicav --type hom --az-order 0 1 --wave traveling --phases 120 --no-post
axicavity-fem-run cav.axicav --info                        # only show the parameters and settings
axicavity-fem-run cav.axicav --set a=45 --save-as cav_a45.axicav --no-run
axicavity-fem-run old.axiproj --modes 2                    # version 3 projects, .gmshproj and .af are imported first
```

| Option | Description |
|---|---|
| `--set NAME=EXPR` | Expression of a parameter (can be given several times). A bare number uses the parameter's current unit (`a=45` is 45 mm if `a` is in mm). Expressions use the syntax of Section 7.9; quote them if they contain spaces (`--set "L=c / f / 3"`) |
| `--type tm0\|hom`, `--az-order 0 1 …` | Analysis type and the HOM azimuthal orders |
| `--wave standing\|traveling`, `--phases 120` | Standing / traveling wave and phase advance [deg] (`"60,90"` and `"30:180:30"` also work) |
| `--modes N`, `--target-freq F` | Number of modes, predicted frequency [GHz] |
| `--no-post`, `--cond S`, `--beta B` | Do not run post, wall conductivity [S/m], β = v/c |
| `--lc L`, `--order 1\|2` | Mesh size (in the model's length unit; default mm), mesh order = element order |
| `--out DIR` | Output folder (default as in Section 11.6). When you run into the folder of a previous run, the previous results of the same kind (`model.msh`, `model.materials.json`, h5 and `.txt`) are replaced (they are not deleted on an input error). A folder that contains a `model.msh` not from a previous run stops the run |
| `--register` | Register the result in the GUI's result history (`results\NNNN-<kind>\`) |
| `--json FILE` | Write the result (the contents of `RunResult` in Section 11.7) as JSON |
| `--save-as FILE` | Save the changed state to a `.axicav` under another name (with `--no-run`, only save) |
| `--info` | Show the parameters (expressions and values), units and settings, then exit |
| `--quiet` / `-q` | Turn off the progress output |

Standard output shows a table of f, Q, R/Q and R/Q_eff for each mode (R/Q only for TM0 standing waves). The exit code is 0 on success
and 1 on an input or computation error (the reason goes to standard error as `error: ...`).

```
output  : D:\work\cav.axicav.data\batch\20261129-141711-tm0-sw
[n=0] standing
  mode  0: f = 2.549835 GHz  Q = 2.3713e+04  R/Q = …  R/Q_eff = 2.3799e+01
  mode  1: f = 2.957797 GHz  Q = 1.9491e+04  R/Q = …  R/Q_eff = 1.9956e+02
```

### 11.3 Opening a model (`Project`)

```python
from axicavity_fem.gui.batch import Project

p = Project.open("cav.axicav")           # a model (opens a working copy; the original is not changed)
g = Project.open("old.axiproj")          # a version 3 project (imported into a new model; .gmshproj and .af too)
n = Project.new()                        # an empty model (draw the shape with p.document; Section 11.5)
with Project.open("cav.axicav") as q:    # close() is called when the with block ends
    print(q.params)
```

| Attribute | Description |
|---|---|
| `p.path` | Path of the original `.axicav` (`None` for an import or `new`; set by `save_as`) |
| `p.source` | The file that was opened |
| `p.warnings` | Notices from the import (counts, dropped constraints, etc.) |
| `p.document` | Scripting interface to the model (mcad's `DocumentProxy`: `run(action, ...)`, `part.edit_sketch(...)`, `undo()`). `p.model` is the same |
| `p.sketch_id` | ID of the sketch (draw with `p.document.part.edit_sketch(p.sketch_id)`) |
| `p.analysis` / `p.mesh` / `p.post` / `p.report` | Settings (table in Section 11.4). Reading gives the current value; assigning changes it (one undo step) |
| `p.params` | Dictionary of parameter name -> expression (string), in table order from the top |
| `p.param_values` | Parameter name -> evaluated value (float; quantities in the display unit of their dimension: lengths in mm, etc.) |
| `p.data_dir` | Data folder (`<name>.axicav.data`; `None` if there is no `p.path`) |

`Project.from_document(doc)` creates a project by importing a version 3 document (`axicavity_fem.gui.core.document.AxiDocument`).

### 11.4 Changing parameters and settings

#### Parameters (`set_params` / `add_param`)

```python
p.set_params(a=45)                       # bare number: the parameter's current unit (45 mm if a is in mm)
p.set_params(t="a / 9", f="2.998 GHz")   # expression (string, syntax of Section 7.9); several can be changed in one call
p.add_param("gap", "12 mm")              # add a parameter at the end of the table (a bare number gives a unitless parameter)
```

- Expressions are the same as in the GUI's parameter table (with units, `^` for powers, trigonometric functions in degrees; Section 7.9).
- When you change them, the constraints and dimensions are solved again and the shape follows (the same as editing the parameter table
  in the GUI). Expressions for lc, ε_r, tanδ and so on are evaluated again as well.
- Exceptions:

  | Exception | When | Model |
  |---|---|---|
  | `KeyError` | The name is not in the parameter table (add it first with `add_param`) | Nothing changes |
  | `ValueError` | The expression cannot be evaluated (syntax, unknown name, unit mismatch, circular reference), or the shape cannot be built | **All parameters changed in this call are restored** |

  Because they are restored, a scan can catch `ValueError` with `try/except` and go on to the next value (Recipe 6 in Section 11.8).
- Values that make a shape that cannot be analyzed, such as a point with `r < 0` or a broken closed region, raise `ValueError` not in
  `set_params` but in the check of `run()` (you can check beforehand with `p.check()`).
- `add_param(name, value)` raises `ValueError` if the name already exists. If the value cannot be evaluated, the parameter is not added.

#### Settings (`set_analysis` / `set_mesh` / `set_post` / `set_report`, or direct assignment)

```python
p.set_analysis(type="hom", azOrders="0 1", numModes=6)
p.set_mesh(size=3.0)                     # fixed mesh size (in the model's length unit; default mm)
p.set_post(cond=3.0e7)
p.analysis.targetFreqGHz = 2.856         # direct assignment does the same
```

An unknown item name raises `KeyError` in `set_...` and `AttributeError` in direct assignment (so typing mistakes are caught).

| Setting | Item | Default | Description |
|---|---|---|---|
| `p.analysis` | `type` | `"tm0"` | `"tm0"` (axisymmetric) / `"hom"` (higher-order azimuthal modes) |
| | `azOrders` | `"0 1"` | HOM azimuthal orders n (a space-separated string or a list of numbers) |
| | `wave` | `"standing"` | `"standing"` (standing wave) / `"traveling"` (traveling wave) |
| | `phases` | `"120"` | Phase advance of the traveling wave [deg]. `"120"`, `"60,90,120"`, `"30:180:30"` (start:end:step) |
| | `numModes` | `10` | Number of modes to find |
| | `targetFreqGHz` | `None` | Predicted frequency [GHz]. If given, modes are returned starting near it (with `None`, near a shift set from r_max; a known limitation) |
| | `runPost` | `True` | Run post (Q, R/Q, etc.) after solve |
| `p.mesh` | `size` | `5.0` | Mesh size lc (in the model's length unit) |
| | `sizeExpr` | `None` | Expression for lc (e.g. `"a / 10"`). With an expression, `size` takes its value and follows the parameters. To use a fixed value, call `set_mesh(size=3.0)` |
| | `order` | `2` | Mesh order = element order (1 / 2) |
| `p.post` | `cond` | `5.8e7` | Wall conductivity [S/m] (copper) |
| | `beta` | `1.0` | β = v/c (V_eff and R/Q of TM0) |
| `p.report` | `animate` / `timePhase` / `showMesh` / `dpi` | `False` / `0.0` / `True` / `120` | Settings of the HTML report |

Boundary conditions and the materials of the closed regions are used as they are in the model (to change them, edit and save in the GUI,
or use the scripting interface in Section 11.5).

### 11.5 Drawing the shape in Python (`Project.new` and `p.document`)

`p.document` is the EMRM-CAD scripting interface. With it you can create parameters and a shape in a new model
(`examples/parameter_scan/scan_pillbox.py`).

```python
from axicavity_fem.gui.batch import Project

p = Project.new()
p.document.run("param.add", name="L", expr="100 mm")
p.document.run("param.add", name="a", expr="50 mm")
with p.document.part.edit_sketch(p.sketch_id) as s:
    bottom, right, top, left = s.rect(0.0, 0.0, 100.0, 50.0)     # rectangle (coordinates in mm)
    s.constrain.coincident(bottom.s, "o")                         # make the lower-left corner coincident with the origin
    s.dimension("distance", bottom.s, bottom.e, value="L")        # the dimension value is a parameter expression
    s.dimension("distance", left.s, left.e, value="a")
p.set_mesh(sizeExpr="a / 10")
p.save_as("pillbox.axicav")                                      # can be opened in the GUI
```

Materials and boundary conditions are attached with `p.document.run("axicav.item.add", type_id="axicav.region", ...)` and
`type_id="axicav.boundary"` (for usage, see how the examples are made in `tools/make_examples.py`).

### 11.6 Check, save and run (`check` / `save` / `run`)

```python
errors, warnings = p.check()             # same as "Check" in the GUI (shape and analysis settings; with errors, run() raises ValueError)
p.save_as("cav_a45.axicav")              # save under another name (p.path then points here; the data folder gets the new name too)
p.save()                                 # overwrite p.path (ValueError for an import or new -> use save_as; ValueError if open in the GUI)
```

```python
r = p.run()                                    # default
r = p.run(post=False)                          # skip post for this run only (faster; when you only need frequencies)
r = p.run(out_dir="scan/a45")                  # specify the output folder
r = p.run(register=True)                       # register in the GUI's result history
r = p.run(log=print)                           # show progress and log
r = p.run(mesh_file=r0.dir / "model.msh")      # use an existing mesh (when the shape has not changed)
```

| Argument | Default | Description |
|---|---|---|
| `out_dir` | `None` | Output folder. If omitted, the default in the table below |
| `post` | `None` | `True` / `False` switches post on or off for this run only (`p.analysis.runPost` is not changed). `None` keeps the setting |
| `register` | `False` | With `True`, the result is placed in `<name>.axicav.data\results\NNNN-<kind>\`, `result.json` is written and the result appears in the GUI's result history (only for a saved model; otherwise `ValueError`). Takes priority over `out_dir` |
| `log` | `None` | A function called for each line (`print`, etc.): the stages (`[meshing]` `[solve]` `[post]`) and the output of solve / post |
| `mesh_file` | `None` | Use an existing `.msh` and skip mesh generation. Materials use the current values in the model. Only when a material tag of the mesh is not in the model, the `.materials.json` next to it is used (if that is missing too, `ValueError`) |

**Default output folder**:

| What was opened | Default output folder |
|---|---|
| `.axicav` | `<name>.axicav.data\batch\<date-time>-<kind>\` (e.g. `20261129-141711-tm0-sw`; if two runs fall in the same second, `-2`, `-3`, ...) |
| Version 3 file (imported) | `<name>_batch\<date-time>-<kind>\` next to that file |
| `Project.new` (not saved) | `axicavity_batch\<date-time>-<kind>\` in the working directory |

`<kind>` is `tm0-sw` / `tm0-tw` / `hom-sw` / `hom-tw` (TM0 / HOM x standing / traveling wave). Results in `batch\` do not appear in the
GUI's result history (so that scans do not flood the history). To view the fields in the GUI, use `register=True`, or open the h5 of
`r.file("processed")` with "Results" > "Open Result File...".

**Contents of the output folder** (same format as the GUI's result folder):

| File | Description |
|---|---|
| `geometry.json` | The analyzed geometry (`MultiRegionGeometry` after the parameters are applied; lengths in mm) |
| `job.json` | The commands run (`argv`), the settings and the parameters at that time (`params`) |
| `model.msh`, `model.materials.json` | Mesh and materials |
| `model_SW_TM0.h5`, `.txt` | Results of solve (named `model_{SW\|TW}_{TM0\|HOM}`) |
| `model_SW_TM0_processed.h5`, `.txt` | Results of post (when post was run) |
| `result.json` | Only with `register=True` (for the GUI's history; also holds the parameters used in the computation) |

The commands that were run are appended to the model's `command.log` in the form `[batch/<folder name>] axicavity-fem solve ...` (when
opened from a `.axicav`).

**Exceptions**: if the check finds that the model cannot be analyzed (no closed region, `r < 0`, an arc crossing the axis, conductivity
0 or less, β outside 0 < β ≤ 1, all phases 0, etc.), or `mesh_file` cannot be read -> `ValueError`. If solve / post fails ->
`RuntimeError` (a gmsh failure keeps its own exception). With `register=True`, a failure is also recorded in `result.json` as
`status: error`.

**Run time**: the mesh is made again every time (because the shape changes). For about one S-band cell, one run takes 0.1 to 3 seconds.
After `p.run()`, `r.elapsed` holds the seconds for each stage (`{"meshing": …, "solve": …, "post": …}`).

### 11.7 Reading results (`RunResult`)

```python
r.frequencies()                  # np.ndarray [GHz], in mode-number order
r.frequencies(n=1)               # HOM azimuthal order n = 1
r.frequencies(phase=120)         # traveling-wave phase advance 120°
r.values("Q")                    # a post quantity (nan if missing or post was not run)
r.values("R_over_Q", n=0)
r.modes                          # list of dictionaries for all modes
r.mode_table(n=1, phase=None)    # list of mode dictionaries filtered by n and phase
r.file("processed")              # Path of an output file ("raw" / "processed" / "mesh" / "rawTxt" / "processedTxt")
r.to_dict()                      # a JSON-serializable dictionary (same as --json)
```

| Attribute | Description |
|---|---|
| `r.dir` | Output folder (`Path`) |
| `r.kind` | `tm0-sw` / `tm0-tw` / `hom-sw` / `hom-tw` |
| `r.n_orders` | List of azimuthal orders (`[0]` for TM0) |
| `r.phases` | List of traveling-wave phase advances [deg] (`[]` for standing waves) |
| `r.modes` | List of mode dictionaries (table below) |
| `r.summary` | Summary dictionary (`solverType`, `wave`, `nOrders`, `phases`, `hasPost`, `numModes`, `elemOrder`, `meshFile`, `materials`, `modes`). Same as `summary` in the GUI's `result.json` |
| `r.parameters` | Parameters used in the computation (name -> expression) |
| `r.files` | Dictionary of output file names |
| `r.elapsed` | Seconds for each stage |
| `r.warnings` | Python warnings raised during the computation |
| `r.registered` | Whether the result was registered in the result history |

**Choosing n and phase**: if you omit `n` and `phase` in `frequencies` / `values` / `mode_table`, the first azimuthal order and the
first phase are used. For standing-wave results, `phase` stays `None`.

**Mode dictionary** (elements of `r.modes`; post values are present only when post was run):

| Key | Unit | Description |
|---|---|---|
| `n` | | Azimuthal order |
| `phase` | deg | Phase advance of the traveling wave (`None` for standing waves) |
| `index` | | Mode number (from 0, in order of increasing frequency) |
| `f_GHz` | GHz | Resonant frequency |
| `Q` | | Total Q (1/Q = 1/Q_wall + 1/Q_diel) |
| `Q_wall` / `Q_diel` | | Q from wall loss / dielectric loss (`Q_diel = 0` means no dielectric loss) |
| `R_over_Q` | Ω | R/Q = V_acc²/(ωU), without the transit-time factor (TM0 standing wave) |
| `R_over_Q_eff` | Ω | R/Q_eff = V_eff²/(ωU) = R/Q·T² (TM0; β is `p.post.beta`; this was `R_over_Q` up to 3.0.1) |
| `T` | | Transit-time factor V_eff/V_acc (TM0 standing wave) |
| `Z` / `Z_eff` | Ω/m | Shunt impedance V_acc²/(P_loss·L) / Z·T² (wall loss; L is the z length of the mesh. `Z` for TM0 standing waves, `Z_eff` for TM0) |
| `V_eff` / `V_acc` | V | Effective accelerating voltage / voltage without the transit-time factor (TM0; for traveling waves `V_acc` has no meaning as an accelerating voltage) |
| `U_stored` | J | Stored energy |
| `P_loss` / `P_diel` | W | Wall loss / dielectric loss |
| `P_flow_zmin` | W | Power through a cross-section (traveling wave). For HOM at the z-minimum end; for TM0, from 3.0.2, the value averaged over the whole cell (the same quantity in a lossless periodic structure) |
| `group_velocity` | m/s | Group velocity (traveling wave) |
| `attenuation` | 1/m | Attenuation constant (traveling wave) |
| `v_phase_c` | | Phase velocity / c (HOM traveling wave) |

The absolute values of U, P and V come from the normalization of the solver core ([PHYSICS_AND_CONVENTIONS.md](PHYSICS_AND_CONVENTIONS.md));
the ratios (Q, R/Q) are the physical quantities. The same values also appear in the `.txt`, in the GUI's mode table and in the HTML report.
Read `R_over_Q` in results from 3.0.1 and earlier as the current `R_over_Q_eff` (`R_over_Q`, `T`, `Z` and `Z_eff` are filled in when you run post again).

`run_project` is a one-line version that calls `Project.open` -> `set_params` -> `set_analysis` -> `run` -> `close` in order.

```python
from axicavity_fem.gui.batch import run_project

r = run_project("cav.axicav", {"a": 45}, numModes=4)                   # params is a dictionary; the rest are p.analysis items
r = run_project("cav.axicav", {"a": 45}, out_dir="out/a45", register=False, log=print, runPost=False)
```

To change mesh or post settings, use `Project`.

### 11.8 Recipes

#### 1. Write a one-parameter scan to CSV

```python
import csv
import numpy as np
from axicavity_fem.gui.batch import Project

p = Project.open("cav.axicav")
p.set_analysis(numModes=2)
with open("scan_a.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["a_mm", "f0_GHz", "Q0", "R_over_Q0"])
    for a in np.arange(40.0, 61.0, 5.0):
        p.set_params(a=a)                      # a in mm
        r = p.run()
        w.writerow([a, r.frequencies()[0], r.values("Q")[0], r.values("R_over_Q")[0]])
p.close()
```

#### 2. Two-parameter scan

```python
import itertools

rows = []
for L, a in itertools.product([80.0, 100.0, 120.0], [45.0, 50.0]):
    p.set_params(L=L, a=a)                     # change both in one call (if either fails, both are restored)
    rows.append((L, a, p.run(post=False).frequencies()[0]))
```

#### 3. Tune to a target frequency (bisection)

```python
from scipy.optimize import brentq
from axicavity_fem.gui.batch import Project

p = Project.open("cav.axicav")
p.set_analysis(numModes=1)
p.set_mesh(size=3.0)                           # use a finer mesh for tuning


def f0(a):
    p.set_params(a=a)
    return p.run(post=False).frequencies()[0]


a_opt = brentq(lambda a: f0(a) - 2.856, 35.0, 45.0, xtol=1e-4)   # a range where f0(35) and f0(45) differ in sign
p.set_params(a=a_opt)
p.save_as("cav_2856.axicav")                   # the tuned shape can be opened in the GUI
```

With a pillbox (L = 100 mm) this gives a = 40.17596 mm, which agrees with the analytical solution j01·c/(2πf) = 40.17596 mm.

#### 4. Look at HOMs (dipole modes, n = 1)

```python
p.set_analysis(type="hom", azOrders="1", numModes=3)
r = p.run(post=False)
print(r.frequencies(n=1))
```

You can also solve several n at once, as in `azOrders="0 1 2"` (they are listed in `r.n_orders`; choose one with `r.frequencies(n=…)`).

#### 5. Dispersion curve of a traveling wave (phase scan)

```python
p = Project.open("sband_tw_cell.axicav")       # a cell with E-short on both end faces (Tutorial 3)
p.set_analysis(wave="traveling", phases="30:180:30", numModes=2)
r = p.run(post=False)
for phase in r.phases:
    print(phase, r.frequencies(phase=phase)[0])   # phase advance [deg] and frequency [GHz]
```

One solve covers all phases. Giving only phase 0 is an error, so to include 0, list several phases as in `"0:180:30"`.
Phases that start with a negative value are passed in the form `--phases=-60,30`.

#### 6. Keep going when a run fails

```python
for a in [45.0, -10.0, 50.0]:
    try:
        p.set_params(a=a)
        print(a, p.run(post=False).frequencies()[0])
    except ValueError as exc:                  # cannot evaluate, cannot build the shape, r < 0, etc.; the parameters have been restored
        print("skip", a, exc)
```

#### 7. Extract field data

The result h5 has the same format as in v2.3, so the solver core functions can read it directly.

```python
from axicavity_fem.reports.export_fields import export_fields
from axicavity_fem.shared.hdf5_io import read_results

r = p.run()
(r.dir / "exports").mkdir(exist_ok=True)
axis = export_fields(str(r.file("processed")), str(r.dir / "exports" / "axis_m0"),
                     mode=0, shape="axis", npts=500, fmt="h5")     # field on the axis (same as export in Chapter 10)
z, ez = axis["z"], axis["Ez"]                  # z [m] and E_z (points where mask is False are outside the region)
data = read_results(str(r.file("processed")))  # the whole h5 (mesh / results_by_n / post_process ...)
```

The arguments of `export_fields` are the same as the options of `export` in Chapter 10 (`shape="area"` / `"line"`, `scale_to_power`,
`phase`, `time_phase`, `instant`, etc.).

#### 8. View the results in the GUI

```python
r = p.run(register=True)                       # register in results\NNNN-<kind>\ (saved model)
```

When you open the model in the GUI, the result appears in the result history of the "Results" stage, and you can view the field plots
and the 3D view. If you did not register it, open `r.file("processed")` with "Results" > "Open Result File...".

#### 9. Change only the post conditions, not the shape

```python
r0 = p.run()
p.set_post(cond=3.0e7)
r1 = p.run(mesh_file=r0.dir / "model.msh")     # skip mesh generation (solve and post are run again)
```

#### 10. Call `run` of the Windows version from Python

```python
import json
import subprocess

exe = r"C:\Tools\AxiCavity-FEM\AxiCavity-FEM.exe"
for a in [40, 45, 50]:
    subprocess.run([exe, "run", "cav.axicav", "--set", f"a={a}", "--modes", "2", "--no-post",
                    "--json", f"out_a{a}.json", "-q"], check=True)
    with open(f"out_a{a}.json", encoding="utf-8") as fh:
        result = json.load(fh)                 # same contents as RunResult.to_dict()
    print(a, result["summary"]["modes"][0]["f_GHz"])
```

### 11.9 Notes

- **Threads**: gmsh can be initialized only in the main thread. Call `run()` from the main thread (ordinary scripts and Jupyter are fine
  as they are). To run in parallel, use separate processes instead of threads, and give each its own `out_dir`.
- **gmsh output**: during mesh generation gmsh may print messages such as `Info :` / `Warning : Failed to compute parameters of node …`
  to the terminal. These are notices about the positions of nodes on curves and do not affect the results (`log=` cannot suppress them).
- **The original file**: `set_params` and changes to the settings apply only inside the working copy. `run()` does not modify the `.axicav`
  either (it does write the `batch\` results to the data folder and append to `command.log`). To keep changes, call `save_as` / `save`.
  When you are done, call `close()` (or use `with`).
- **Using it together with the GUI**: a model that is open in the GUI can also be opened with `Project.open` (because a copy is opened).
  `save()` raises `ValueError` while the model is open in the GUI (close the GUI or save under another name with `save_as`). When you add a
  result with `run(register=True)`, it appears in the GUI the next time the model is reopened (or when the result list is rebuilt).
- **Models without parameters**: for an `.af` or any model without parameters, `set_params` raises `KeyError`. Create parameters in the
  GUI, use them as expressions in dimension values, and save (Section 7.9).
- **Length unit**: numbers in `set_params`, `p.mesh.size`, `--lc` and lengths in `param_values` are in the length unit of the model's
  "Units and Precision" (default mm). Values are always passed to the solver core in mm.
- Example: `examples/parameter_scan/scan_pillbox.py` (builds a pillbox in Python, sweeps the radius a and compares TM010 with the
  analytical solution j01·c/(2πa)).

---
## 12. Migrating from Earlier Versions

### From version 3

The solver core and the command line `axicavity-fem` are the same (3.0.2). When you choose a version 3 file with File > "Open..." or "Import",
it is **imported into a new model** (the original file is not changed). Save it as `.axicav` with File > "Save As...".

![The Import menu](docs/images/v4_menu_import_en.png)

| What is imported | Details |
|---|---|
| Parameters | The unit is decided from how each parameter is used (used in dimensions, point coordinates or lc -> length; angle dimensions -> deg; ε_r, tanδ -> unitless). Expressions are rewritten in the v4 syntax (`**` -> `^`, trigonometric arguments rewritten so that they are still read as radians, `e` -> `exp(1)`, and so on). The importer **checks that each rewritten expression gives the same value as in version 3**; if not, it replaces the expression with a number and tells you. Names that cannot be used in v4 (such as names that clash with the automatic dimension names `d0`, `d1`, ...) are renamed, and you are told |
| Shape | All points, lines, arcs and circles are copied, and shared points are joined with Coincident constraints (construction marks are kept too). For a model whose unit is not mm, the shape is converted to mm and the length unit in "Units and Precision" is set to the version 3 unit (so you see the same numbers) |
| Point coordinate expressions | They become horizontal / vertical distance dimensions from the origin (value = expression). Those that would move the shape or conflict when added are left as values, and you are told. Points on the axis are held on the axis (the same as "Fix to r=0") |
| Constraints and dimensions | They are mapped to v4 constraints and dimensions and added. Those that would move the shape or conflict when added are dropped, and you are told |
| Physics and settings | Materials of the closed regions that have settings, explicitly set boundary conditions, lc and element order, and the analysis, post and report settings |
| Not imported | Meshes and results (analyze again; version 3 result h5 files can be viewed with "Results" > "Open Result File..."), and the view range |

The import report (counts and notices) is written to the log. The numbers of imported dimensions may overlap; drag them to positions where they are easy to read.

![A version 3 shape after import (report in the log)](docs/images/v4_import_v3_en.png)

From the command line and Python, too, you can import and then analyze with `axicavity-fem-run old.axiproj ...` or `Project.open("old.axiproj")` (Chapter 11).

| Version 3 | Version 4 |
|---|---|
| File tab | The "File" menu and the Quick Access Toolbar (Chapter 6) |
| Modeling tab (drawing, constraints, dimensions) | "Sketch" tab (Chapter 7; operation mapping in Section 7.8) |
| Parameters (Modeling tab, panel on the right) | "Manage" > "Parameters" (Section 7.9) |
| Edit / validate materials on the Physics tab | "Physics" > "Material", "Check" (Chapter 8). New: "Not Computed" |
| Browser on the left (project tree) | None. The result history is in the panel on the right in the Results stage |
| Moving docks, saving the layout, resetting the layout | None (the panel on the right and the log are fixed) |
| Axis range, grid and point numbers on the View tab | None (Fit, mouse wheel) |
| Units... (m / cm / mm / inch) | File > "Units and Precision..." |
| About | "?" > "About AxiCavity-FEM..." |
| `name.axiproj` + `name.axiproj.data\` | `name.axicav` + `name.axicav.data\` (same layout inside) |
| `**`, trigonometric functions (radians) and `e` in expressions | `^`, trigonometric functions (degrees), `exp(1)`. Quantities can carry units (Section 7.9) |
| `p.document` (`AxiDocument`) in batch | The model scripting interface (Section 11.5). `Project.open` opens a working copy |

### From version 2.3

Version 2.3 shapes (`.gmshproj`) can be imported in the same way. Version 2.3 can always be obtained from the GitHub tag `v2.3.0`.

| v2.3 | v4 |
|---|---|
| Simple / Advanced mode, Edit Mode radio buttons, building loops by hand | Removed. Closed regions are detected automatically when you draw in "Sketch" |
| Click for a point + automatic line, Close Loop -> automatic Vacuum | "Line" (close it at the first point). Closed regions are Vacuum by default |
| Dragging points, Z-R numeric input, double-click on a line to insert, reconnect on point deletion | Dragging, HUD and dimensions, "Divide", Section 7.8 |
| Convert to Arc / Line, Update Center | Section 7.8 (delete and redraw), dimensions on the center position |
| BC selection and colors | Buttons in "Physics", same colors. Internal interfaces and the axis are None automatically |
| Regions (name / outer / holes / material_tag / eps_r / tan_d) | Panel on the right in "Physics" (closed regions detected automatically; name / material tag / ε_r / μ_r / tanδ) |
| Variables window | Parameter table (expressions with units; power is `^`) |
| Numeric preview `= 110.000000` | Same (`= 5 mm` and so on; lc, ε_r, tanδ, predicted frequency, σ) |
| Draw Area (Unit, range) | "Units and Precision...", Fit |
| Mesh Output (lc, 1st / 2nd, Export MSH / GEO / Python) | Panel on the right in "Mesh", File > "Export" |
| File > Load / Save Project (`.gmshproj`), Import / Export Superfish | Models are `.axicav`. `.gmshproj` and `.af` via "Import" / "Export" |
| FEM tab (mesh path, TM0/HOM, az orders, elem order, SW/TW, phase, num modes, predicted f, Run Solver, cond, beta, Run Post, Create HTML Report, Open HTML Report, Result Viewer) | "Analysis" and the panel on the right (the path is fixed to the result folder), "Results" |
| Result Viewer (n / mode / sim phase / time phase / H_theta / E lines / vectors / mesh / E-wall / Save GIF / Export Area-Line-Axis) | "Results" and the panel on the right |
| `command.log` (next to the project) | `<name>.axicav.data\command.log` |

The GUI bugs known in v2.3 (Exit does not work, Ctrl+A conflict, variables remain after Reset, unit change only changes labels, GEO export ignores the order,
mismatch between mesh order and element order, only the first phase value shown for traveling waves, R/Q and V_eff not shown, E-wall can be pressed for HOM, GIF cannot be stopped,
no instant / scale in field export, and so on) were fixed in version 3, and tests confirm that they do not occur in version 4 either
(`tests/test_known_bugs_v23.py`).

---

## 13. Accuracy and Caveats

### Element order and mesh size

Second-order elements (6-node triangles) are much more accurate than first-order elements; **second order is recommended, especially for HOM and for shapes with arcs**.
In a verification against the analytic solution (spherical Bessel functions) for a spherical cavity (radius 50 mm), the finest mesh with second-order elements gives a relative error of ~1e-8 for the lowest TM0 mode
and 1e-6 to 1e-7 for many modes, and the convergence order is ≈ 4 (O(h⁴)) as theory predicts (`examples/accuracy_verification/`).

- TM0: use 1/5 to 1/10 of the cell length as a guide.
- HOM: 1/10 of the wavelength of the highest-frequency mode or less is recommended.
- The singularity on the axis (r = 0) is handled by the solver core.

### Known limitations (solver core)

- The shift used when the predicted frequency is blank (c/(4 r_max) for TM0, c/(2 r_max) for HOM) is not always below the lowest mode (it does not follow ε_r either). HOM returns the modes closest to the shift, so when few modes are requested the lowest one can be missed (for `samples/acc2_pipe_flat`, n = 0 gives 2.90 GHz with 1 mode and 2.76 GHz with 5). In reentrant cavities, long coaxial structures and cavities with a lot of dielectric, the lowest mode can be missed. TM0 warns with the number of missed modes (it counts them without solving, so the calculation does not change). HOM gives only a general warning when there is dielectric and does not know the number. If there may be lower modes, specify a lower "Predicted frequency".
- On a coarse mesh, modes that do not converge are dropped, and fewer modes than requested may be returned. Refine the mesh. For a traveling wave with a mesh much larger than the cell length (h/L of several times), non-physical values (below the light line βc/2π) can be returned.
- Expressions refer to parameters (including dimension names). Relations between point coordinates are expressed with constraints.
- μ_r and magnetic losses are not supported.
- **The HOM Q converges slowly with the mesh when there are curved walls, and the sign of the error depends on the shape.** This is because the wall-loss evaluation converges only to first order in the mesh, even with second-order elements. For TM101 (n = 0) of a sphere of radius 50 mm, Q / analytic was
  0.904 / 0.953 / 0.975 / 0.988 at h = 8 / 4 / 2 / 1 mm. For n = 0 of the S-band cell, on the other hand, Q is higher than TM0 for many modes; for the lowest 3 modes, with PEC end faces it was up to 3% at h = 2.5 mm and up to 1% at h = 0.6 mm, and with E-short end faces 4.5% and 1.5% (with 12 modes the difference reaches 14% and 5%). The frequency is not affected (error 3×10⁻⁵ or less for the sphere).
  TM0 analysis on the sphere mesh agrees with the analytic solution within 0.1%, so get the Q for n = 0 from TM0. For n ≥ 1, check convergence by changing the mesh. Shapes with only straight walls do not have this slow convergence
  (for TE211 of a cylinder, the Q error is −0.69 / −0.18 / −0.04% at h = 4 / 2 / 1 mm).
- With first-order elements, the HOM fields on and near the axis are not reliable. H_r on the axis is obtained from H_θ, but with first-order elements H_θ is constant within an element, so it does not converge when the mesh is refined (typically 16%, up to 34% at 1 mm; worse than 3.0.0 for TE modes, better for TM modes). H_z and H_r right next to the axis can be several times the maximum H, and 40% remains even at r = 1 mm with a 1 mm mesh. Use second-order elements (the default) when looking at fields near the axis.
- With second-order elements, within elements touching the axis, H_z (n ≥ 1) and H_r (n ≥ 2) up to half the element size from the axis are replaced by values scaled down by regularity (H_z ∝ rⁿ, H_r ∝ rⁿ⁻¹) (3.0.2). In a waveguide cell with a 2 mm mesh, H_z is within 0.2% of the maximum H up to r = 0.2 mm and within 1.8% everywhere, and H_r for n ≥ 2 is within 0.6% (3.0.1 gave 30-40% of the maximum H for n ≥ 2). H_r for n = 1 joins the value on the axis (−H_θ) and the value at half the element size with r², and is within 2% of the maximum H as a complex number (3.0.1: 2.9%).
- `E_abs` and `H_abs` in exports are the square root of the sum of squares of the real parts of the components in the φ = 0 cross-section, not the physical |E|, |H|. For n ≥ 1 they mix components at different φ (at the maximum of TE111, √2 times the |E|, |H| of the 3D view), so for traveling waves they also change with the time phase. Read peak values from the 3D view or from the maxima of the components.
- A traveling wave cannot have a wall on only part of an end face. The periodic condition takes priority, so that wall is not included in the calculation (nor in the wall loss; 4.0.1). The check before analysis gives a notice, but cannot detect it when the wall and the opening have the same label. Give the wall a thickness, or cut the cell so that walls do not lie on the end faces.
- For HOM traveling waves, the z_min and z_max end faces must cover the same r range (a cell with a wall on only one end face is stopped by the check). For TM0, the overlapping range is split at the same r positions, and if all unpaired parts are walls, the frequency, Q, v_g and α are correct (otherwise a warning is given; v_g and α were off by 1-4% up to 3.0.1).
- TM0 cannot represent PEC lines inside a region (H_φ passes through the line, so the frequency is the same as without the line). HOM with n = 0 treats them as walls.
- HOM discards zero-frequency spurious modes (gradient fields of the E-field formulation) as those with k² smaller than 10⁻⁶ times the automatic shift (f < 10⁻³·c/(2 r_max)). Up to 3.0.1 it also discarded real modes below c/(20 r_max) (c/(2√1000 r_max) for traveling waves). When the predicted frequency is much lower than the lowest mode, the region near the shift fills with spurious modes, so HOM also searches above half the shift (in k²) and returns the modes closest to the predicted frequency.
- The HOM Q for a thin inner conductor (radius smaller than the element size) converges roughly in proportion to the mesh size. For TE11 of a coaxial line with radius 2 mm and outer radius 40 mm it was +3.8 / +1.2 / +0.5% at h = 5 / 2 / 1 mm (up to 3.0.1 the wall loss came out too large: −49 / −17 / −4.6%). Check convergence by changing the mesh.
- HOM v_g and α are obtained from a line integral over the z_min cross-section, so on a coarse mesh they differ from L dω/dθ by 0.1-2% (2.5 mm mesh; this does not break down even for cells whose periodic plane passes through a wall tip, and it decreases with the mesh). Since 3.0.2, TM0 uses the cross-section power averaged over the whole cell, and with second-order elements it agrees with L dω/dθ within 2×10⁻⁴ (also for cells whose periodic plane passes through a knife-edge iris or a foil; with first-order elements about 0.5% at 2.5 mm).
- For a very thin foil, the HOM Q for n ≥ 1 is not determined by the mesh (thickness 0.04 mm, h = 0.5-1 mm: 6-9% difference depending on how the mesh is cut).
- The sampling points for the on-axis voltage integral are not split at dielectric interfaces. For ordinary materials the error is below 0.5%, but it grows when ε_r is large and the gap is thin (ε_r = 100, gap 0.5 mm: −0.9%).
- For an extremely elongated mesh made externally, points on the axis may not be found and E_z may be counted as 0. This does not happen with meshes made in the GUI.
- Phases in one run are rounded to 10⁻⁶° (phases closer than that become one).
- At phase θ = 0° and 180°, P_flow is of the size of rounding errors, so v_g is almost 0 and α has no meaning (the value is rounding error and can be around 10¹⁵ /m). For a backward wave (v_g < 0), α is negative by the definition α = P_loss/(2 P_flow L).

### Post-processing fix (version 4.0.1)

PEC on the end faces (z_min, z_max) of a traveling wave is no longer counted in the wall loss. The parts on both end faces are joined as a periodic boundary and are not walls (the solver already did not treat them as walls). A wall on one end face only (TM0) is still counted. Frequencies and eigenmodes do not change.

| Target | Values that change | Error up to 4.0.0 | Example of the error |
|---|---|---|---|
| Traveling waves (TM0, HOM) with PEC on the end faces | P_loss, Q, Q_wall, α, Z | Edges of PEC on the periodic planes were added to the wall loss | With the end faces (beam aperture) of the S-band 1-cell sample set to PEC, P_loss was +1.5% for TM0 and +1.0% for HOM n = 1 (Q lower by as much). End faces cut through a wider part of the cell gave more |

For earlier results of traveling waves with PEC on the end faces, re-run post (export fields at a target wall loss again after post). Results with E-short, M-short or None end faces do not change.

### Calculation fixes (version 3.0.2)

3.0.2 fixed the following errors and changed the definition of TM0 R/Q (`R_over_Q` is V_acc²/(ωU) without T; the values up to 3.0.1 are `R_over_Q_eff`; table in Section 11.7). Frequencies and eigenmodes change only for rows 3 and 4 of the table; everything else is corrected by running post again.

| Case | What changes | Error up to 3.0.1 | Example of the error |
|---|---|---|---|
| HOM, n ≥ 1 | P_loss, Q, Q_wall, α (large for thin inner conductors), U, P_diel, Q_diel, P_flow (slightly), values in field plots, exports and the 3D view | The nodal unknown rE_θ was converted to E_θ at the nodes before interpolation (different from the solved field) | Q of TE11 of a coaxial line with radius 2 mm and outer radius 40 mm: −49 / −17 / −4.6% -> +3.8 / +1.2 / +0.5% at h = 5 / 2 / 1 mm. U differed from the energy of the solved field by 4×10⁻⁴ (now rounding error). v_g does not change |
| TM0 traveling wave | P_flow, v_g, α | P_flow was obtained from a line integral over the z_min cross-section (using derivatives next to the singularity at the wall tip) | v_g −29% (2.5 mm), −15% (0.6 mm) for a cell whose periodic plane passes through a knife-edge iris (5°); −25% / −13% for a foil 0.04 mm thick; +2.1% (5 mm), +0.2% (0.6 mm) for the S-band cell. Now within 2×10⁻⁴ of L dω/dθ |
| HOM, modes below c/(20 r_max) (c/(2√1000 r_max) for traveling waves) | Frequencies, eigenmodes (modes were missing) | Those modes were discarded as spurious. When the predicted frequency was much lower than the lowest mode, a 0 GHz solution could be returned | For n = 1 of a pillbox filled with ε_r = 400, predicted frequency 0.2 GHz: started from 0.383 GHz (correct: from 0.2285 GHz). The fundamental mode (0.27 GHz) for n = 0 of a reentrant cavity with a 0.1 mm gap did not appear |
| TM0, meshes with node spacing finer than about 3 µm | Frequencies, eigenmodes | Nodes at r < 1 µm were treated as on the axis | +9.4×10⁻⁴ for a pillbox with R = 40 µm, h = 2 µm; +10% for R = 4 µm |
| Phases closer than 0.1° in one run | — | Stopped while saving after the solve | Now they can be saved |
| HOM fields on and near the axis | Values in exports, field plots and the 3D view. Engineering quantities do not change | E_r and H_θ on the axis were not set to 0 for n ≠ 1. Near the axis for n ≥ 2, the (n/r) terms amplified noise | H_z and H_r of TE21 near the axis: 30-40% of the maximum H (2 mm) -> within 0.6% |
| Wall lines in field plots and the mesh overview, boundary names of external meshes | Display and warnings only | Edges spanning between PECs with a single element were drawn as walls. Unknown boundary names were silently ignored | — |

| Earlier results | Redo | Fields exported with a target wall loss |
|---|---|---|
| HOM, shapes likely to have modes below c/(20 r_max) (c/(2√1000 r_max) for traveling waves) (cavities with a lot of dielectric, reentrant cavities), or results with a predicted frequency set much lower than the lowest mode | **Run the analysis again** | Run the analysis again, then export again |
| TM0, results with a mesh finer than about 3 µm | **Run the analysis again** | Run the analysis again, then export again |
| HOM, n ≥ 1 | Run post again | Run post again, then export again |
| TM0 traveling wave | Run post again (v_g, α; the new R/Q definition is also included) | Not needed (P_loss does not change) |
| TM0 standing wave | Run post again only when you need the new R/Q, T, Z, Z_eff (the current values do not change; the old `R_over_Q` is read as R/Q_eff) | Not needed |
| HOM, n = 0 | Not needed | Not needed |

Exports for HOM with n ≥ 1 that include points near the axis (without a target wall loss) give the new values when exported again, regardless of post.

### Post-processing fixes (version 3.0.1)

3.0.1 fixed the following errors. The engineering quantities of standing-wave TM0 do not change if there is no dielectric on the axis and second-order elements are used. Frequencies and eigenmodes change only for rows 1-3 of the HOM table and for traveling waves on very fine meshes (separately from this, the last 3 rows of the table below, including TM0, require running the analysis again).

| Case | What changes | Error up to 3.0.0 | Example of the error |
|---|---|---|---|
| HOM traveling wave (including n = 0), cells divided into regions along z (dielectric windows and so on) | Frequencies, eigenmodes and all values derived from them | The edge signs on the periodic plane assumed matching triangle orientation (GUI regions can have the opposite orientation). No warning | n = 1 of a cell with two vacuum regions side by side (L = 30 mm, R = 40 mm, θ = 120°, h = 2.5 mm): correct 3.990 GHz, v_g 0.836c, but depending on the number of requested modes the lowest was 1.26-3.06 GHz (1.791 GHz with 3 modes), v_g 0.19-1.06c (including faster than light). n = 0: 4.396 GHz came out as 3.381 GHz. After the fix, within 2×10⁻⁵ of the single-region cell; n = 0 of `samples/diel_simple1` within 1×10⁻⁵ of TM0 |
| HOM (standing and traveling waves, including n = 0), shapes with angles smaller than 90° or gaps one element thick (depends on the mesh). Walls touching the axis partway (n = 0) | Frequencies, eigenmodes and all values derived from them | Internal edges whose both end nodes were on walls were fixed as walls and also counted in the wall loss. Edges of walls touching the axis partway were not fixed for n = 0 | Internal edges: at an 85° angle only with a 1.25 mm mesh, at 70° with any mesh, `samples/acc2_pipe_flat` 3 edges with a 5 mm mesh (+0.6% for n = 0). Angle 70°, 2.5 mm mesh: frequency +0.36%, Q +4.5% (relative to TM0). For traveling waves the frequency differed by up to 0.78% between end faces None and E-short. In a reentrant cavity with one element layer in a 2 mm gap, the fundamental mode disappeared. After the fix, at angle 70° the frequency is within 1.5×10⁻⁴ and Q within 0.6%. Walls touching the axis partway change by up to 6×10⁻⁴ at 2.5 mm. The S-band cell and the cylinder do not change with any mesh; the sphere does not change if the mesh is finer than about 1/6 of the radius (radius 50 mm, h = 10 mm: +4%) |
| HOM traveling wave, n ≥ 1, cells whose walls reaching the periodic plane are inside the outer radius (with irises, coaxial), or cells whose outer wall is M-short | Frequencies, eigenmodes and all values derived from them | E_θ = 0 was not imposed at wall points on the periodic plane (iris tips and so on). With an M-short outer wall the periodic condition at the corner was missing | S-band cell, 2.5 mm mesh, lowest 6 modes for n = 1, 2: frequency up to 0.35% low (0.18% at θ = 120°; with a 1.25 mm mesh 0.08% at θ = 0° and 0.04% at θ = 120°), Q up to 3.7% low (3.7% even at 1.25 mm, not reduced by the mesh), v_g off by up to 0.007c, α 16-22% at θ = 120-150° (even larger for modes with small v_g). After the fix, agrees with a 3-cell standing wave within 2.6×10⁻⁶ (up to 1.6×10⁻⁵ with a similar mesh) |
| Traveling-wave TM0 (meshes that include the axis) | U, P_loss, P_diel, P_flow, V_eff, V_acc, R/Q | Depended on the global phase of the eigenvector (see below) | S-band 1 cell, R/Q at phase 120°: 3.5-52.5 Ω -> always 82.9 Ω with a 5 mm mesh (sample) (83.2 Ω at 2.5 mm, converged value 83.3 Ω) |
| TM0 with dielectric on the axis (standing and traveling waves) | U, P_loss, P_diel, P_flow, V_eff, V_acc, R/Q, `r_shunt_*` in the Python API (frequency, Q, v_g, α do not change) | E_z on the axis was obtained with the vacuum formula (not divided by ε_r). The absolute values were off through the voltage and the normalization to 1 V/m on the axis | For a cavity uniformly filled with ε_r = 4, R/Q 16 times and U 1/16. After the fix, the lowest standing-wave modes of a dielectric slab crossing the axis (E_z jumps at the interface) and of a dielectric rod on the axis agree with the analytic solution within 0.3% (2 mm mesh). Refine the mesh for traveling waves and higher modes (rod, traveling wave, U of the lowest 2 modes: −1.2%, −3.2% at 2 mm; −0.3%, −0.8% at 1 mm) |
| HOM standing wave (all modes, including n = 0) | U, Q_wall, P_diel (also Q for n = 0 with tanδ = 0) | The coefficient of U was 1 instead of 1/2 | Exactly a factor of 2. The total Q with tanδ > 0 is given by 1/Q = 1/Q_wall + 1/Q_diel, and Q_diel does not change, so the difference is smaller than that |
| HOM, n ≥ 1 | P_loss, Q, Q_wall, α | An extra j in curl E for the wall loss | Waveguide Q: TE11 +38%, TE21 +63%, TM11 −2.9%, TM21 −4.6% |
| HOM traveling wave, n ≥ 1, modes with E_z | P_flow, v_g, α | The second term of P_flow was the real part instead of the imaginary part | Waveguide v_g: TM11 −25%, TM21 −41%. In periodic structures, some modes even had the opposite sign |
| Fields exported with a target wall loss | Field amplitude | TM0: the scale factor obtained from P_loss normalized to 1 V/m on the axis was applied to the eigenvector before normalization. HOM n ≥ 1: the wall-loss error above entered the scale factor | TM0: for a 1 W target, mostly 10⁹-10¹⁰ W, overall about 10⁵-3×10¹¹ W (no error for meshes without the axis). HOM: for a 1000 W target, n = 1, 2 gave 957-1633 W (pillbox and waveguide cell), TE41 gave 1789 W, one example of n = 1 in a cell without the axis gave 371 W |
| HOM H_r exactly on the axis (r = 0), n ≥ 1 | Exports on the axis (`--shape axis`) or along lines starting at r = 0, the r = 0 rows of area exports (H_r and H_abs, the square root of the sum of squares of the component amplitudes), points on the axis in field plots, the 3D view and report figures. Q, P_loss, P_flow, v_g, α do not change | The (n/r)E_z term was missing | Almost 0 for TM110 of a pillbox, about 0.3 times the true value for TM11 of a waveguide cell, and sometimes several times too high for hybrid modes. After the fix, with second-order elements (the default), within 0.35% of the analytic solution in amplitude and about 2% as a complex number (2 mm mesh). First-order elements do not converge (known limitation) |
| TM0 with first-order elements, shapes with angles smaller than 90° or gaps one element thick | Q, Q_wall, P_loss, α | The same internal edges were counted in the wall loss | Q at angle 70°, 2.5 mm mesh: −5.6% -> −0.18%. `samples/acc2_pipe_flat` with a 5 mm mesh: −4.6%, −6.1% |
| HOM traveling wave, meshes finer than about 40 µm | Frequencies, eigenmodes and all values derived from them | The periodic-plane test used an absolute 10 µm | Stopped, or without warning f +1.2×10⁻³, v_g −6.9% (34 µm). After the fix, within 3×10⁻⁷ of the analytic solution down to 20 µm |
| HOM E_θ on the axis for n = 1, and H_z, H_r within elements touching the axis (r up to about the element size; also very close to the axis for n ≥ 2) | Exports and the double-click values in field plots. Q, U, P_loss, P_flow, v_g, α do not change | E_θ on the axis was the average of the neighboring nodes (it should equal E_r). The (n/r) terms diverged near the axis | E_θ differed from E_r by 3% (2 mm) and 8% (5 mm). H_z within elements touching the axis was off by 33% of the maximum H, over 200% at r = 0.1 mm with a 2 mm mesh, and over 300 times at 1 µm. After the fix, as described in the known limitations |
| Output of `post -o` | Existing output when it fails | The input was copied to the output before being read, so a failure erased the values of the previous post | ver1-format h5, calculation failures, read-only input (the output also became read-only), output opened by another program. After the fix, the output is written to a temporary file and then replaced, so a failure leaves the output unchanged. A wrong output path stops before the calculation. When only the `.txt` cannot be written, a warning is given and the run succeeds (the h5 has the new values) |

The HOM α had both of the two errors above, and for waveguides it was off by TM11 +38%, TM21 +76%, TE11 −28%, TE21 −39%. After the fix it agrees with the analytic solution within 0.4%
(TM01, TM11, TM21, TE11, TE21 of a waveguide cell, 2 mm mesh. Higher modes are limited by the mesh accuracy: TM12 is 0.8% at 2 mm and 0.2% at 1 mm).

**Phase dependence of traveling-wave TM0**: Up to 3.0.0, post for traveling-wave TM0 normalized and integrated the voltage with the real part of E_z on the axis (the value at one instant). The global phase of the eigenvector
is set by the ARPACK starting vector, so the quantities above changed with this phase, and R/Q usually came out much too low. With SciPy 1.16 the first solve in a new process always has the same phase, so
**reproducing the same value did not mean it was correct** (solving 12 times in the same process gave anywhere from 3.5 to 49 Ω). With SciPy 1.18 the starting vector is random, and the phase changes on every run. The calculation now uses complex amplitudes, so the values do not depend on the phase.

**Values in earlier results are not corrected automatically.** For results marked "Run the analysis again" in the table below, the eigenvectors change, so run the analysis again. For all others the eigenvectors are correct, so you can run only post again without solving again
(post does not accept ver1-format h5 files, so those must be solved again). What to redo depends on the kind of result:

| Earlier results | Run post again | Fields exported with a target wall loss |
|---|---|---|
| HOM traveling wave, n ≥ 1, cells whose walls reaching the periodic plane are inside the outer radius (with irises, coaxial), or cells whose outer wall is M-short or unlabeled | **Run the analysis again** (post alone does not fix it) | Run the analysis again, then export again |
| HOM traveling wave (including n = 0), cells divided into regions along z, or cells with a mesh finer than about 40 µm | **Run the analysis again** | Run the analysis again, then export again |
| HOM (standing and traveling waves, including n = 0), shapes with angles smaller than 90° or gaps one element thick, cells with E-short / PEC end faces whose cell length is comparable to the element size, walls touching the axis partway (it depends on the mesh, so if in doubt, run again) | **Run the analysis again** | Run the analysis again, then export again |
| TM0 with first-order elements, shapes with angles smaller than 90° or gaps one element thick | Needed (first-order h5 files from before 3.0.1 have no line elements, so run the analysis again when there are internal PEC lines or gaps one element thick; `post` warns) | Run post again first, then export again |
| TM0 standing wave (no dielectric on the axis) | Not needed (same values) | Export again (post can stay as it is) |
| TM0 standing wave (dielectric on the axis) | Needed | Export again (same scale factor even before post) |
| TM0 traveling wave (meshes that include the axis) | Needed | Export again (same scale factor even before post) |
| TM0 (meshes that do not include the axis) | Not needed (same values) | Not needed |
| HOM standing wave, n = 0 | Needed | Not needed |
| HOM traveling wave, n = 0 | Not needed (same values) | Not needed |
| HOM, n ≥ 1 (other than the rows above) | Needed (with first-order elements and internal PEC lines, run the analysis again; `post` warns) | Run post again first, then export again |
| Including TM0: results where ε_r or tanδ was changed after meshing and the mesh was reused in the GUI or via `mesh_file` (solved with the old materials; check `/materials` in the h5 or `summary.materials` in `result.json`) | **Run the analysis again** | Run the analysis again, then export again |
| Including TM0: results from `axicavity-fem-run` run into the same `--out` after changing the shape or mesh size (solved with the old mesh) | **Run the analysis again** | Run the analysis again, then export again |
| Including TM0: results from external MSH 2.2 meshes with mixed labels (wall edges at corners stop being walls, Q +5-9%, spurious modes with M-short) | **Run the analysis again** | Run the analysis again, then export again |

Exports without a target wall loss (no scale factor, `--scale`) are not affected, except in the following two cases. Exports for HOM with n ≥ 1 that include points near the axis must be exported again; values within elements touching the axis (r up to about the element size) change (for n = 1, E_θ, H_z, H_r and the absolute values; for n ≥ 2, H_z, H_r). Results marked "Run the analysis again" must be analyzed again and then exported again.

- **Results in a model**: Select the result and click "Analysis" > "Post Again"; the h5, the `.txt` and the mode table get the new values. σ and (for TM0) β are taken from the current values in the Analysis panel,
  so check that they are the values of the original analysis before clicking (the original values are in `command.log`; `job.json` in the result folder is overwritten with the values of the last run, and they are not recorded in the h5 or the `.txt`; the β field is shown when the analysis type is TM0). The HTML report is not regenerated, so
  also click "Create Report" (until you do, "Open Report" opens the old report).
- **Results in `batch\` or h5 files outside the model**: Run post again from the command line ("Post Again" works only on results in the model, and the button is disabled while an external h5
  is displayed). Set `--cond` and `--beta` to the values of the original analysis (the values below are examples; if omitted, they are 5.8e7 and 1; they are not recorded in the h5). Regenerate the report after post (`report` uses the values in the file as they are).

  ```bash
  axicavity-fem post --type tm0 -i model_TW_TM0.h5 -o model_TW_TM0_processed.h5 --cond 5.8e7 --beta 1
  axicavity-fem post --type hom -i model_SW_HOM.h5 -o model_SW_HOM_processed.h5 --cond 5.8e7
  ```

- `axicavity_fem_version` in the h5 is the version that ran solve and does not change with post. Whether post was run again can be checked by comparing the `generated` date-time in the `.txt` written by post
  (for a model, `command.log`) with the date you updated to 3.0.1. For HOM standing waves, U also tells you (about 2.78×10⁻¹¹ J after the fix, about 5.56×10⁻¹¹ J before).
- The global phase itself still changes when you solve again. It does not affect engineering quantities such as U and R/Q, but the following differ from solve to solve (they are shifted in time;
  this is not a version difference): which instant the "time phase 0°" plot shows, the double-click values in the GUI, the instantaneous values and the Re / Im columns of field exports, the on-axis E_z plot in the report,
  and field exports of HOM traveling waves. With SciPy 1.18 the phase changes on every run, and standing-wave fields may change sign (frequency differences are around 10⁻¹⁴, post value differences around 10⁻⁸ or less; P_flow, v_g and α at θ = 0°, 180° are excluded because they are rounding error).

### Other

- gmsh and the eigenvalue analysis run in a **child process**, so you can use the GUI while they run (you cannot submit another job at the same time).
- Result h5 files have the same format as v2.3. h5 files made with the v2.3 GUI / CLI or with version 3 can also be displayed with "Results" > "Open Result File..." (post values from 3.0.0 and earlier are shown as they are; see "Post-processing fixes" above).
- Field plots use m as the unit (model lengths are passed to the solver core in mm).
- In synchronized folders such as OneDrive, replacing a file may occasionally fail and a retry message may appear.
