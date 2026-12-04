# AxiCavity-FEM アーキテクチャ（v4）

パッケージ設計と各層の責務を記述する（計算コアは v2 系を引き継ぐ。意図的な変更は CHANGELOG。GUI は v3 で PySide6 に置換し、
v4 でモデリングを EMRM-CAD の部品 mcad のスケッチに入れ替えた。v4 の GUI は Windows 版だけで配布する）。

## レイヤ構成

```
cli / gui              ← ユーザ入口
  ↓
reports                ← 可視化・レポート（純表示層）
  ↓
fem_tm0 / fem_hom      ← ソルバ専用層
  ↓
physics_core           ← 規約のセーフティ層（PBC 符号・P_flow 公式の一元管理）
  ↓
shared                 ← 数学・I/O・規約の共通基盤
```

import は上から下への一方向のみ（循環なし）。

## 各層の責務

### shared
- 形状関数・面積座標・ガウス求積（DOF に依存しない数学）
- Gmsh メッシュ I/O（境界条件分類含む）
- HDF5 統一スキーマ Read/Write
- CLI 共通引数定義

### physics_core
- 時間規約 e^{+jωt}
- PBC 位相符号 `x_max = e^{-jθ} * x_min`（一元化、回帰テストあり）
- P_flow ラインインテグラル（一元化、回帰テストあり）
- 規格化規約

### fem_tm0 / fem_hom
- それぞれの DOF（H_φ スカラー節点 / Nédélec エッジ + 節点）に固有の処理
- 要素行列・全体組立・境界条件適用・固有値解析
- 場の再構成・パラメータ計算

### reports
- Matplotlib による可視化
- HTML レポート生成
- 電磁場マップ出力

### cli / gui
- ユーザ入口。reports/fem_tm0/fem_hom の公開 API を組み合わせて使う。
- v4 の GUI（PySide6）は内部でも層を分ける: `src/mcad`（EMRM-CAD の部品。スケッチ・拘束・寸法・パラメータ・文書・リボン。
  無改変で取り込む）← `gui/cad`（Qt の窓に依らない継ぎ目: AxiCavity の型とアクション・スケッチ → `MultiRegionGeometry` の変換と
  検査・ハッシュ・`.axicav`・ver3 のファイルの取り込み・書き出し・batch）← `gui/v4`（窓・2D キャンバス・右のパネル）。
  メッシュ・解析・結果・3D 表示は ver3 の部品（`gui/jobs`・`gui/ui`）をそのまま使い、`gui/jobs` は gmsh・solve・post・report・export を
  **子プロセス**で実行する（`cli.cmd_*` を argv ごと呼ぶ）。`gui/core`・`gui/io`・`gui/project` は ver3 の文書型と結果の履歴
  （取り込みと v4 の派生の基底）、`gui/batch.py` は GUI を使わない解析（`axicavity-fem-run` と Python の `Project`）。
- 入口は `gui/launcher.py` 1 つにまとまっている（GUI・コア CLI・バッチ・GUI の子プロセス `job`・`version`・`selftest`）。
  Windows 版（EXE）はこれをそのまま main にする。EXE は gmsh（GPL）を本体に入れないので、`.msh` の読込は
  `gui/mshlite`（gmsh の読込 API の純 Python 版。コアの `import gmsh` に差し込む）、生成は `gui/jobs/meshing.py` から
  別プロセスのメッシャ（`mesher/axicavity_mesh.py`、埋め込み Python + gmsh）。詳細は DEVELOPER_GUIDE の「Windows 版（EXE）」。

詳細は別ドキュメント:
- DEVELOPER_GUIDE.md: ファイル別コードマップ・規約と落とし穴・拡張レシピ（GUI を含む開発の文書。GitHub の公開リポジトリには入れない）
- [HDF5_SCHEMA.md](HDF5_SCHEMA.md): HDF5 スキーマ仕様
- [BC_NAMING.md](BC_NAMING.md): 境界条件命名規約
- [README.md](README.md): docs 索引
