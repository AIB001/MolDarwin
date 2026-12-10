# MolCat 工作区（支柱二 Subagent）

- **职责边界**：分子标准化、化学硬规则与结构警报、对接与重打分（UniDock / Gnina / KarmaDock / Redock）、Boltz-2、ADMET/OpenADMET、构象张力、多样性、合成可达性及内容寻址产物对象存储（参见 [`../etalon/docs/thin-harness/THREE_PILLAR_BOUNDARY.md`](../etalon/docs/thin-harness/THREE_PILLAR_BOUNDARY.md)）。
- **只读上游快照**：`../etalon/asset/molcat/`（59 个内置插件 + `artifacts/store.py`，禁止在 `etalon/asset/` 内直接修改）。
- **薄运行器与调度集成**：由 Lead 外骨骼 [`../moldarwin/`](../moldarwin/pyproject.toml) 通过 `sub-molcat` profile、跨支柱契约桥（`md-bridge`）及本目录薄运行器 `runner.py` 调度，输出严格 `<=3072` 字节的 `md-subagent-receipt/1` 回执。
- **独立评测集迁移说明**：原 `molcat/benchmarks/smdd/` 已整体迁移至顶层 [`../benchmarks/smdd/`](../benchmarks/smdd/README.md)，与 MolCat 支柱工作区彻底解耦；SMDD 薄适配层位于 `../moldarwin/adapters/smdd/`。
