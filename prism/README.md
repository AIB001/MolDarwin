# PRISM 工作区（支柱三）

- **职责边界**：3D SBDD 分子生成（`prism/generation`）、局部图编辑、显式溶剂 MD / FEP / MM-PBSA / PMF / REST2 与轨迹分析（参见 `../etalon/docs/thin-harness/THREE_PILLAR_BOUNDARY.md`）。
- **只读上游快照**：`../etalon/asset/prism/`（`1.2.0`，禁止在 `etalon/asset/` 内直接修改）。
- **子目录**：
  - `benchmarks/`：预留用于后续 MD / FEP / 3D 生成类 benchmark 的独立数据、脚本与结果封装。
