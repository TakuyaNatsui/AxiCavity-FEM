# AxiCavity-FEM

**軸対称 RF 空洞の共振モードを解く 2 次元有限要素法ソルバ — CAD と同じスケッチ（Windows 版）、メッシュ生成、
後処理、3D 表示、レポート作成まで。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-400%20passing-brightgreen.svg)](tests/)
[![Release](https://img.shields.io/github/v/release/TakuyaNatsui/AxiCavity-FEM)](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases)

English README: [README.md](README.md)

解説動画（バージョン 3。バージョン 4 は形の描き方が違います）:
- ピルボックス空洞の計算例: https://youtu.be/CES028XQrA8
- 機能紹介（S バンド進行波）: https://youtu.be/nNX6hxt9E4U

![S バンド 5 セル加速管の進行波 TM0 モード](docs/images/sband_5cell_tw_tm0.gif)

AxiCavity-FEM は回転体の (z, r) 半平面でヘルムホルツ方程式を解き、共振周波数・場の分布と、設計で実際に使う
工学量 — Q、R/Q、実効加速電圧、蓄積エネルギー、壁損失、パワーフロー、群速度、減衰定数 — を求めます。

加速に使う **軸対称 TM0 モード** と、ビーム不安定性の原因になる **高次方位角モード（HOM、n ≥ 1）** の両方を、
定在波としても、セル間の位相進みを与えた進行波としても計算できます。

**バージョン 4 の新しいところ:** 形状を 3D CAD「**EMRM-CAD**」のスケッチで描くようになりました — 本格的な CAD と同じ作図・
幾何拘束・寸法と、寸法や材料の値を動かす単位つきのパラメータ（`f = 2856 MHz`、`L = c / f / 3`）。モデルは 1 つのファイル
（`名前.axicav`）で、バージョン 3 のプロジェクト・バージョン 2 の形状・Superfish の `.af` を取り込めます。GUI は **Windows 版**
で配布します（ソースを公開していない EMRM-CAD の部品を含むため）。このリポジトリは計算コアとコマンドラインで、バージョン 3.0.2 と
同じもの（同じ形なら同じ数値。ただし 4.0.1 から、進行波の周期面の PEC は壁損失に数えません）です。TM0 の `R_over_Q` は 3.0.2 から走行時間因子を含みません（以前の値は `R_over_Q_eff`。
[CHANGELOG](CHANGELOG.md)）。

---

## 特徴

**物理**

- 軸対称 **TM0** モード（H<sub>φ</sub> 定式化、節点要素）— 定在波・進行波
- 任意の方位角次数 n ≥ 1 の **高次モード**（電場定式化、辺要素）
- 任意の位相進みの **周期境界条件** と、分散曲線のための位相スキャン（`0:180:20`）
- **誘電体**: 領域ごとの比誘電率と **誘電正接 tanδ** による誘電体の Q（`1/Q = 1/Q_wall + 1/Q_diel`）
- 1 次・2 次の三角形要素

**得られる量**

| 量 | |
|---|---|
| f, Q, Q_wall, Q_diel | 共振周波数と Q 値 |
| R/Q, V_eff | シャントインピーダンスと実効加速電圧（与えた β の走行時間因子込み） |
| U, P_loss, P_diel | 蓄積エネルギー、壁損失、誘電体損失 |
| P_flow, v_g, α | ポートを通るパワーフロー、群速度、減衰定数（進行波） |

**Windows 版（バージョン 4）**

- 作業の順に並んだ **リボン GUI**: スケッチ → 物理 → メッシュ → 解析 → 結果。日本語と英語
- **EMRM-CAD のスケッチ** — 線・長方形・円・円弧・スロット・多角形・フィレット・トリム・パターン。13 種の幾何拘束と
  駆動寸法。パラメータの名前も打てる数値入力（HUD）。自由度は色で分かる（決まると黒）
- **単位つきのパラメータ** — `a = 50 mm`、`f = 2856 MHz`、`c = 299792458 m/s`、`L = c / f / 3`、三角関数は度。同じ式を
  寸法・メッシュサイズ・ε<sub>r</sub>・tanδ・予測周波数・壁の導電率に書ける
- **閉領域は自動で見つかる**。境界条件（PEC / E-short / M-short / None）は軸と内部の界面に自動で付き、曲線ごとに変えられる。
  領域ごとの材料（ε<sub>r</sub>、μ<sub>r</sub>、tanδ）
- **モデル**（`.axicav`）にスケッチ・パラメータ・設定と、すべてのメッシュ・結果を履歴として保存。バージョン 3 のプロジェクト
  （`.axiproj`）・バージョン 2 の形状（`.gmshproj`）・**Superfish の `.af`** を取り込み（拘束と式も）、`.mcad`（EMRM-CAD）・
  `.gmshproj`・`.af`・`.msh`・GEO・Python に書き出し
- **結果**: 場の図、全工学量のモード表、ダブルクリックで場の値、進行波のアニメーション GIF、場のデータの書き出し
  （面・線・軸上）、HTML レポート
- **3D 表示**（pyvista）: 回転させた空洞の壁・子午面・横断面・切り欠き、場の矢印、TM0 の電気力線、HOM の cos(nφ) の模様、
  時間位相のアニメーション、PNG / GIF
- **バッチ実行** — GUI を使わずにパラメータを変えてモデルを解析（`AxiCavity-FEM.exe run`。Python から呼べる）。
  パラメータスキャンや周波数合わせに
- 日本語と英語の **ユーザーマニュアル**（HTML。窓から開く）

**コマンドライン**（このリポジトリ。`pip install`）— ソルバの各段階: `axicavity-fem solve | post | report | export | plot | info`

| スケッチ（拘束と寸法） | 物理（境界条件と材料） |
|---|---|
| ![スケッチ](docs/images/v4_tut1_sketch.png) | ![物理](docs/images/v4_tut2_physics.png) |
| **結果** | **3D 表示** |
| ![結果](docs/images/v4_tut3_results.png) | ![3D 表示](docs/images/v4_view3d.png) |

| 高次の双極モード（n = 1） | メッシュ・境界条件・誘電体の界面 |
|---|---|
| ![HOM n=1](docs/images/hom_dipole_n1.png) | ![メッシュ](docs/images/mesh_overview.png) |

---

## インストール

### Windows 版（Python 不要）

[Releases](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases) から `AxiCavity-FEM-4.0.1-win64.zip` を取得して
好きな場所に展開し、`AxiCavity-FEM.exe` を起動します。フォルダの中身はまとめて使ってください。コード署名をしていないので、
初回に Windows の SmartScreen が出ることがあります（「詳細情報」→「実行」）。GUI・大きなメッシュ用の Intel MKL PARDISO・
3D 表示を含み、メッシュは同梱のメッシャ（gmsh）が作ります。同じ EXE でコマンドライン（`AxiCavity-FEM.exe solve …`）と
モデルのバッチ実行（`AxiCavity-FEM.exe run …`）も使えます（zip の中の `README.txt`）。マニュアルは［?］→［マニュアル］で開きます。

### pip: ソルバとコマンドライン（Windows・Linux・macOS）

Python 3.10 以上が必要です。

```bash
git clone https://github.com/TakuyaNatsui/AxiCavity-FEM.git
cd AxiCavity-FEM
pip install -e .                  # ソルバ・コマンドライン（axicavity-fem）
```

clone せずに GitHub から直接:

```bash
pip install "axicavity-fem @ git+https://github.com/TakuyaNatsui/AxiCavity-FEM.git"
```

| extra | 追加されるもの |
|---|---|
| （なし） | ソルバとコマンドライン（`axicavity-fem`） |
| `accel` | Intel MKL PARDISO（`pypardiso`）: 大きなメッシュ（自由度約 2 万以上）の求解が数倍速くなる（結果は同じ） |
| `dev` | pytest |

Gmsh は pip の依存として入るので、別途インストールは要りません。Linux では OpenGL のランタイム（`libglu1-mesa`）が
要ることがあります。

バージョン 4 から、GUI とバッチ実行（`axicavity-fem-gui`・`axicavity-fem-run`）は pip のパッケージに入っていません（Windows 版に
入っています）。バージョン 3 の GUI のソースはタグ [`v3.0.2`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v3.0.2)
に残っています。

---

## クイックスタート

### Windows 版

1. `AxiCavity-FEM.exe` を起動し、原点から長方形を描きます。幅と高さに `L` と `a`（100 mm と 50 mm のパラメータ）を打つと、
   スケッチが完全拘束になります。
2. **物理** — 軸は `None`、ほかの壁は `PEC` に自動で決まります。
3. **解析** — ［実行］を押します。先にモデルを保存し、結果はその中に残ります。
4. **結果** — モード表に TM<sub>010</sub> の f = 2.294851 GHz（解析解 `j₀₁c/2πa` と小数 6 桁まで一致）。同じタブから
   **3D 表示** を開けます。

ユーザーマニュアル（[日本語](USER_MANUAL.md)・[English](USER_MANUAL_en.md)）に 3 つのチュートリアルがあります。でき上がりの
モデルは zip の `examples\models\` にあります。

### コマンドライン

[`samples/`](samples/) にサンプル形状があります。これは半径 50 mm・長さ 100 mm の円筒空洞（ピルボックス）です。
ソルバの gmsh の書き出しでメッシュを作り:

```python
from axicavity_fem.shared.gmsh_export_occ import export_msh_multi_region
from axicavity_fem.shared.multi_region_model import MultiRegionGeometry

geom = MultiRegionGeometry.load_json("samples/cylinder100mm.gmshproj")
export_msh_multi_region(geom, "pillbox.msh", mesh_order=2)
```

各段階を実行します:

```bash
axicavity-fem solve  --type tm0 -m pillbox.msh --elem-order 2 --num-modes 6 -o pillbox.h5
axicavity-fem post   --type tm0 -i pillbox.h5 --cond 5.8e7
axicavity-fem report --type tm0 -i pillbox.h5 -o pillbox_report
```

`solve` がモードを求め、`post` が同じファイルに工学量を追記し（ここでは銅の壁、σ = 5.8 × 10⁷ S/m）、`report` が場の図入りの
HTML を作ります。各段階で HDF5 の隣にテキストの要約も書かれます。

高次モードは方位角次数を、進行波はセル間の位相進みを、周波数帯を探すときは目標周波数を指定します
（`samples/s-band_1cell.gmshproj` から上と同じように `sband.msh` を作って）:

```bash
axicavity-fem solve --type hom -m sband.msh --az-order 0 1 2 -o hom.h5
axicavity-fem solve --type tm0 -m sband.msh -p 120 -o traveling.h5
axicavity-fem solve --type tm0 -m sband.msh --num-modes 4 --target-freq 2.856 -o sband.h5
```

オプションの一覧は `axicavity-fem <command> --help`。Windows 版では `axicavity-fem` の代わりに `AxiCavity-FEM.exe` を使います。
`AxiCavity-FEM.exe run model.axicav --set a=45` は、モデルのパラメータを変えてメッシュ生成から解析までを 1 度に行います
（マニュアル 11 章。Python から子プロセスとしても呼べます）。

---

## 精度

- **球形空洞と球ベッセル関数の解析解**: 最も細かいメッシュで相対誤差 ~1e-8、TM0・HOM とも収束次数 ≈ 4
  （[`examples/accuracy_verification/`](examples/accuracy_verification/)）
- **ピルボックス TM010**: `j₀₁c/2πa` と小数 6 桁まで一致
- **誘電体損失**: 一様に満たした空洞で `Q_diel = 1/tanδ` が機械精度で成り立ち、周波数は解析解の TM010 と 1.4e-7 で一致
  （[`examples/dielectric_loss/`](examples/dielectric_loss/)）
- **数値積分**: TM0 は既定で 7 点（5 次）の積分則。収束の調査
  （[`examples/quadrature_convergence/`](examples/quadrature_convergence/)）で、以前の 4 点則は 2 次要素の質量項を
  積分しきれず偽のモードを生むことが分かり、7 点則ではどのメッシュ密度でも出ない
- 返す固有対はすべて **残差を確認** するので、収束していないモードが偽の共振周波数として結果に出ることはない

設計には 2 次要素（`--elem-order 2`、GUI の既定）を使ってください。同じメッシュサイズで 1 次要素より 1〜2 桁精度が
高くなります。

---

## ドキュメント

| | |
|---|---|
| [USER_MANUAL.md](USER_MANUAL.md)・[USER_MANUAL_en.md](USER_MANUAL_en.md) | Windows 版・コマンドラインの全オプション・バッチ実行の説明（日本語・英語） |
| [PHYSICS_AND_CONVENTIONS.md](PHYSICS_AND_CONVENTIONS.md) | 時間の規約、正規化、パワーフロー、周期境界の符号 |
| [docs/BC_NAMING.md](docs/BC_NAMING.md) | PEC / E-short / M-short / None の物理的な意味 |
| [docs/HDF5_SCHEMA.md](docs/HDF5_SCHEMA.md) | 出力ファイルの構成 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | コードの層（開発者向け） |
| [examples/](examples/) | 精度検証・誘電体損失・周波数合わせのスクリプト |
| [CHANGELOG.md](CHANGELOG.md) | リリースノート |

---

## 以前のバージョン

バージョン 4 は、バージョン 3 のモデリングを EMRM-CAD のスケッチに入れ替えたもので、計算コアとコマンドラインは 3.0.2 と同じです（4.0.1 で、端面が PEC の進行波の壁損失を直しました）。
バージョン 3 は、バージョン 2.3.0 の wxPython の GUI を新しい GUI に置き換えたものです。計算コア
（`shared`・`physics_core`・`fem_tm0`・`fem_hom`・`reports`・`cli`）は 2.3.0 を引き継いでいて、同じメッシュなら周波数・固有モードと
定在波 TM0 の結果は SciPy 1.16 で 2.3.0 と最後の桁まで同じです（SciPy 1.18 では ARPACK の初期ベクトルが乱数なので、実行ごとに 10⁻⁸ 程度以下の差があり、
固有ベクトルの符号や位相も変わります）。例外は次のもので、3.0.0 までの値は誤りだったので 3.0.1 で修正しました:
進行波 TM0 の post（U・P_loss・P_diel・P_flow・V_eff・V_acc・R/Q）、HOM の post（U・Q・P_loss・P_diel・P_flow・v_g・α）、
周期面に達する壁が外半径より内側にあるセル（アイリス付き、同軸）と外壁が磁気壁のセルの HOM の進行波 n ≥ 1 の周波数と固有モード（2.5 mm メッシュの S バンドのセルで最大 0.35% 低い）、z 方向に領域を分けたセルやとても細かいメッシュの HOM の進行波（前者は周波数が全く違った）と、90° より小さい角や要素 1 層の隙間がある形状の HOM の周波数と固有モード（TM0 を含めて、ε_r や tanδ を変えてメッシュを再利用した結果も）（角 70°、2.5 mm メッシュで周波数 +0.36%、Q +4.5%）、軸に接する要素の中の HOM の場、1 次要素でそのような角や隙間がある形状の TM0 の Q と壁損失、軸に誘電体があるときの TM0 の値（U・P_loss・P_diel・P_flow・V_eff・V_acc・R/Q）、
目標壁損失で書き出す場の振幅（TM0 は桁違いに大きく、HOM の n ≥ 1 は壁損失がモードによって数十%ずれる）。3.0.2 では、HOM の n ≥ 1 の壁損失・蓄積エネルギー・場
（細い内導体で 5 mm メッシュの TE11 の Q が −49%）、TM0 の P_flow・v_g・α（周期面が鋭い先端を通ると −15〜−30%、S バンドのセルの 5 mm で +2%）、
c/(20 r_max) より低い HOM のモード、約 3 µm より細かいメッシュの TM0、0.1° より近い位相を直しました（[CHANGELOG](CHANGELOG.md)）。バージョン 3.0.2（GUI のソースを含む）は
タグ [`v3.0.2`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v3.0.2)、バージョン 2.3.0 はタグ
[`v2.3.0`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v2.3.0)、バージョン 1 はタグ
[`v1.0`](https://github.com/TakuyaNatsui/AxiCavity-FEM/releases/tag/v1.0) から取得できます。

---

## 引用

このコードを使った成果を発表するときは、次のように引用してください:

```bibtex
@software{AxiCavityFEM,
  author  = {Natsui, Takuya},
  title   = {{AxiCavity-FEM}: a 2-D axisymmetric finite-element solver for RF cavity resonant modes},
  version = {4.0.1},
  year    = {2026},
  url     = {https://github.com/TakuyaNatsui/AxiCavity-FEM}
}
```

## ライセンス

MIT — [LICENSE](LICENSE) を参照。

実行時に使うライブラリはそれぞれのライセンスに従います: **Gmsh** は GPL-2.0-or-later、任意の **Intel MKL**（pypardiso 経由）は
Intel Simplified Software License。pip でこれらを入れても、このコードのライセンスは変わりません。

**Windows 版** には、このコードのほかに **EMRM-CAD** のスケッチの部品が入っています。この部品は MIT ではなく、ソースは公開して
いません。Windows 版の一部として無償で使え、zip はまとめて再配布できます（zip の中の `EMRM-CAD_COMPONENTS.txt`）。また
Qt / PySide6 と planegcs（LGPL。動的リンクで差し替え可能）、pyvista / VTK、Intel MKL を同梱しています。メッシュ生成は同梱の
`mesher` フォルダの別プログラムで行います。これは Gmsh を含み、ソースコードと一緒に GPL で配布するもので、本体とはファイルで
やり取りするだけです。zip にライセンス表記の全文（`THIRD_PARTY_NOTICES.txt`）があります。

## 開発への参加

不具合の報告やプルリクエストは [GitHub Issues](https://github.com/TakuyaNatsui/AxiCavity-FEM/issues) へ。
プルリクエストの前にテストを実行してください:

```bash
pip install -e ".[dev]"
pytest
```

このリポジトリの試験は計算コアとコマンドラインのものです（GUI は別に開発しています）。コードの構成は
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
