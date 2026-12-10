# MolDarwin 整体架构设计文档（重构版 vNext-1.0 · 领域包与自主演化架构）

> **文档版本**：vNext-1.0（五大通用科学领域包 `packs/` + 分领域哈希链 Meta-RSI 自主演化谱系已落地）  
> **核心定位**：面向药物发现的**薄科学外骨骼（Thin Scientific Harness）+ 可演化科学领域包（Evolving Domain Packs）**，以 **MolDarwin Lead 全面打穿 SMDD-Benchmark** 为近期试金石，并将经盲测棘轮晋级的领域包平滑沉淀至端到端多支柱药物发现总控系统（`lead-e2e`）。  
> **代码主仓**：`moldarwin/`（`md-harness`）；只读上游参考仓：`etalon/`（严禁修改）。

---

## 1. 总体定位、重构背景与战略目标

### 1.1 为什么重构为“薄外骨骼（Thin Harness）”

传统多智能体科研系统常陷入两个极端：要么退化成“裸 LLM 盲跑”（缺乏严谨测量仪器、结构校验与预算保护），要么膨胀为“重型硬编码流水线”（把固定 SOP、脆弱正则和任务特例塞满数万行 Python，既限制前沿推理模型的能力发挥，又在跨靶点盲测中严重过拟合）。

基于此，我们将整个 `mol-lab` 工作区重构为 **“Lead 薄外骨骼 + 三大科学支柱 Subagent + 顶层独立评测集 + 离线演化棘轮”** 四层解耦架构：

| 工作区目录 | 角色定位 | 边界约束 |
| --- | --- | --- |
| `moldarwin/` | **Lead 薄外骨骼（`md-harness`）** | 通用科学账本、透明守卫、无状态原子仪器、多宿主配置编译、跨柱契约桥、离线 RSI 棘轮；严禁混入任何基准专属路径或任务硬编码。 |
| `moldarwin/adapters/smdd/` | **内核外薄赛题适配层** | 仅负责 SMDD 题面解析、沙盒初始化、Docker 隔离调度与 `md-episode/1` 导出；与 `src/md_harness/` 单向隔离。 |
| `molorigin/` | **支柱一 Subagent（靶点与情报）** | 靶点证据、文献活性、PDB 模板、可购买分子库。 |
| `molcat/` | **支柱二 Subagent（筛选与先导优化）** | 分子标准化、硬规则筛选、隔离 GPU 对接与候选排序。 |
| `prism/` | **支柱三 Subagent（三维生成与物理模拟）** | 3D SBDD 生成、GROMACS 体系构建、离网长时 MD / FEP / MM-PBSA。 |
| `benchmarks/` | **顶层独立评测集** | 独立存放 `smdd`、`virtual-screening`、`fep`、`e2e-discovery` 数据与评测资产。 |
| `etalon/` | **只读上游参考仓** | 历史资产基准线，保持 `git status` 100% 洁净。 |

### 1.2 MolDarwin Lead 的核心战略目标：打穿 SMDD-Benchmark

**MolDarwin Lead（`lead-smdd`）的近期核心目标是系统性打穿 SMDD-Benchmark**——具体定义为在严格科学约束下达到以下量化标准：

1. **零泄漏、零过拟合**：绝不触碰任何隐藏评估集（`eval_*.smi` / `ground_truth.json`），内核 `src/md_harness/` 与 `skills/` 中保持零 SMDD 字符串与零靶点特例。
2. **严格单次盲测代差（Single-Shot Blind Dominance）**：在从未参与迭代的全新留出任务集（覆盖 SMDD 全 5 大任务族 `001`–`005`，剔除基准自身逻辑矛盾/评测器异常题，`N ≥ 30`）上，单次直通（`1×`，严禁多轮累积 `pass@k` 幸存者合并）：
   - **总体通过率达到 `60%–75%+`**，相对同底座前沿裸模型（`bare_codex`, `gpt-6.2-sol high`）实现 **`+20pp ~ +30pp` 以上统计学显著净胜**（双侧 McNemar `p < 0.05`）；
   - **全 5 大任务族均不弱于裸模型**，在三维结构引导族（`003` 骨架跃迁、`004` 多目标优化、`005` 片段连接/生长）形成压倒性工具与推理优势；
   - **推理效率受控**：平均墙钟时间控制在 `bare_codex` 的 `≤ 1.25×` 内，零大蛋白硬超时。
3. **能力向端到端发现平滑迁移**：在打穿 SMDD-Benchmark 过程中沉淀下来的**涌现式科学元认知、无状态原子仪器与离线 Meta-RSI 棘轮**，无需改写即可直接赋能 `lead-e2e` 真实药物发现管线。

### 1.3 五条架构第一性原理

1. **薄控制面，厚模型推理**：外骨骼只提供客观测量、物理边界保护与高杠杆科学元认知，不替代模型做僵化决策。
2. **证据等级隔离**：严格区分 `measured_here`、`predicted_model`、`literature`、`convention`，禁止将未实测指标或预测值伪装为已满足约束。
3. **涌现式适配优于静态处方**：避免靠堆砌任务细则和代理硬夹具“替 Agent 做决定”，而是引导 Agent 在题内基于评分数学、实测耗时与反事实实验结果动态推导出本题策略。
4. **按需渐进加载（Progressive Disclosure）**：入口文档 `AGENTS.md` / `CLAUDE.md` 严控在 `< 65` 行（当前 `lead-smdd` 仅 **28 行**）；方法学 Skill 按需加载，原子 CLI 工具按假设检验需要调用。
5. **盲测单次棘轮门控（Fail-Closed Ratchet）**：任何工具、守卫或 Skill 升级都必须通过单元测试、代码卫生扫描及盲测留出集严格单次 `md-rsi check-ratchet` 验收，否则回滚。

---

## 2. 重构后 MolDarwin 整体系统架构（`md-harness`）

### 2.1 分层系统拓扑图

```mermaid
flowchart TD
    subgraph HostLayer["1. 双宿主编译与按需认知层 (host / profiles / skills)"]
        P["声明式 Profile JSON (6 个)"] --> HC["md-harness 编译器"]
        SK["精简按需 Skill 库 (11 份)"] --> HC
        HC --> CC["Claude Code: CLAUDE.md + .claude/skills + settings.json"]
        HC --> CX["Codex CLI: AGENTS.md (28行) + .agents/skills + hooks.json"]
    end

    subgraph RuntimeLead["2. Lead 推理执行面 (lead-smdd / lead-e2e)"]
        CX --> AGENT["Frontier Agent (如 gpt-6.2-sol high)"]
        CC --> AGENT
    end

    subgraph GuardLayer["3. 透明守卫与无损代理层 (guards)"]
        AGENT -->|"PreToolUse / Stop"| GUARD["md-guard (结构化前置校验与交付审计)"]
        AGENT -->|"Oracle 路由"| PROXY["md-oracle-proxy (精确去重 + 默认参数 + 审计日志)"]
    end

    subgraph AtomicTools["4. 无状态原子仪器层 (instruments)"]
        AGENT --> T1["md-pocket (3D空腔/多链保守/退出向量)"]
        AGENT --> T2["md-complex (PLIP/几何IFP + 口袋Cα对齐RMSD + Boltz Spec)"]
        AGENT --> T3["md-sar (真OOF LOSO基准 + 对比 + 隔离验证)"]
        AGENT --> T4["md-chem (物化/警示/Scorecard/MMP正交组合/类似物)"]
        AGENT --> T5["md-fragment (片段几何/并入检查)"]
    end

    subgraph E2EOrch["5. 端到端多支柱调度与契约桥 (dispatch / bridges / ledger)"]
        AGENT -.->|"lead-e2e"| DISP["md-subagent + md-gpu + md-job"]
        DISP -.-> BR["md-bridge (跨支柱结构与数据契约)"]
        BR -.-> SUBS["MolOrigin / MolCat / PRISM"]
        AGENT -.-> LED["md-ledger (科学对象账本与 md-episode/1)"]
    end

    subgraph OfflineRSI["6. 离线三轨 Meta-RSI 演化层 (rsi)"]
        LED -->|"不可变 md-episode/1"| RSI["md-rsi (摘要 + 盲测配对 McNemar 棘轮 + 哈希签名账本)"]
        RSI -.->|"ADMIT / REJECT / DEFER"| HostLayer
    end

    subgraph AdapterLayer["7. 内核外薄评测适配层 (adapters/smdd)"]
        ADP["parse_brief + setup_task + run_smdd_vnext"] -->|"Docker 断网沙盒 + TLS 代理 + 池化GPU + 冻结评估器"| RuntimeLead
        ADP -->|"导出 md-episode/1"| RSI
    end
```

### 2.2 核心模块盘点（重构后真实状态）

整个 `moldarwin/` 仓库核心纯 Python 标准库零强制第三方依赖（`rdkit`/`numpy`/`scipy`/`sklearn`/`plip` 全部通过 `importlib` 惰性按需加载），全部 **76/76 `pytest` 单元测试通过**、**`ruff` 0 告警**。

### 2.4 五大可演化科学领域包（`packs/`）与“自觉正确激活”机制

针对“不同药物发现子领域共用单体配置导致的工具串味与演化互相反噬”问题，`vNext-1.0` 将 5 类通用科学能力域解耦为独立可演化的 **Domain Packs（`moldarwin/packs/<pack-id>/`）**：

| 领域包 ID | 对应科学子领域 | 最小化挂载 CLI | `gen0`（36 题 `v0.9` 严格 `1×` 实证） | `gen1` 核心演化变异 |
| --- | --- | --- | :---: | --- |
| **`pack-ligand-sar`** | 2D 配体 SAR 与药效团建模 | 仅 `md-sar` | `0/6 vs bare 2/6 (-2)` | 剪枝小样本参考 SMILES 指纹 k-NN 偏置；回归 2–4 类机理化学型 SMARTS + 65 药 Decoy `>=0.90` 门禁 |
| **`pack-pocket-mapping`** | 3D 靶点口袋与热点映射 | 仅 `md-pocket` | **`1/6 vs bare 0/6 (+1, ADMIT)`** | 保留严格盐桥门禁；修复 `BrokenPipeError` 并固化蛋白家族生化锚定流程 |
| **`pack-scaffold-hopping`** | 3D 相互作用保持型骨架跃迁 | `md-complex`, `md-chem` | `2/6 vs bare 3/6 (-1)` | `--reference` 支持 `.sdf`/`.pdb`；补 `--candidate-ligand-resname` 别名；大蛋白自适应保真度防 1-call 早停 |
| **`pack-lead-optimization`** | 多目标先导化合物优化 | `md-chem`, `md-complex` | `7/12 vs bare 9/12 (-2)` | 将 `md-chem scorecard` + `mmp --max-combo-size 3` 置顶进 `AGENTS.md`（扭转 `0/12` 零调用）；强制串行早验 3D 消除 `boltz=0` |
| **`pack-fbdd`** | 基于片段的药物设计（连接/生长） | `md-fragment`, `md-complex`, `md-chem` | `0/6 vs bare 0/6 (0)`（交付 `6/6 vs 4/6`） | 补 `--fragments` 别名与 `check-incorporation` 子命令；`md-fragment screen --max-seconds 25` + 大蛋白 `num_samples=4-5` 初筛 |

**如何让 Agent 在做题时“自觉且正确地”使用对应领域包**：
1. **结构化模态自动路由（`md-harness route` / `setup_task.py`）**：按输入文件模态、交付物类型与科学关键词自动路由至唯一匹配的 Domain Pack，并**裁剪掉所有无关领域的 CLI 工具与方法 Skill**（零上下文干扰）。
2. **首轮即见的 `AGENTS.md` 契约编译（严格 `28 行`）**：编译器（`md-harness init --pack <id>`）直接将 `## Active Domain Pack (<id> @ <genN>)`、**3 步精确可执行命令**、**强制交付校验器（`Mandatory Verifier`）**与 **Top-1 RSI 剪枝护栏** 注入入口文档，同时落盘 `.md_harness/active_pack.json`。
3. **分领域哈希链 Meta-RSI 谱系（`packs/<id>/lineage.jsonl`）**：通过 `md-rsi diagnose`、`md-rsi record-generation` 与 `md-rsi lineage` 为每个领域包独立维护防篡改 SHA-256 演化链，每一代的失败归因、Track A/B/C 变异、被证伪剪枝项及棘轮判决（`ADMIT`/`REJECT`）均可审计、可回放。

| 模块目录 | 文件数 | 代码行数 | 核心职责 | CLI 入口 |
| --- | :---: | :---: | --- | --- |
| `src/md_harness/host/` | 4 | 1,025 | 声明式 Profile 解析、双宿主（Claude Code / Codex CLI）配置与 Skill 树编译、健康自检（`doctor`） | `md-harness` |
| `src/md_harness/guards/` | 5 | 2,198 | 无唠叨透明守卫（`PreToolUse` / `Stop`，零 `PostToolUse`）、交付物结构审计、Unix Socket Oracle 去重代理 | `md-guard`, `md-oracle-proxy` |
| `src/md_harness/instruments/` | 7 | 7,708 | 5 大无状态原子计算药化仪器 + 纯 Python/惰性 RDKit/PLIP 公共几何与结构解析内核 `_common.py` | `md-pocket`, `md-complex`, `md-sar`, `md-chem`, `md-fragment` |
| `src/md_harness/ledger/` | 4 | 1,490 | 科学对象（靶点/候选/实验/证据）版本化账本与 `md-episode/1` 不可变导出 | `md-ledger` |
| `src/md_harness/dispatch/` | 5 | 2,340 | 多宿主 Subagent 有界回执（`<= 3 KB`）调度、GPU 槽位租约管理、离网长作业生命周期管理 | `md-subagent`, `md-job`, `md-gpu` |
| `src/md_harness/bridges/` | 6 | 2,634 | MolOrigin ↔ MolCat ↔ PRISM 四向科学产物契约校验与格式转换桥 | `md-bridge` |
| `src/md_harness/rsi/` | 4 | 956 | Episode 批处理归因、严格配对 McNemar 棘轮门控（含成本比校验）、哈希链签名决策日志 | `md-rsi` |
| `adapters/smdd/` | 4 | 1,863 | SMDD 公开题面解析、沙盒初始化、隔离 Docker 多臂评测调度与 Boltz 冗余文件自动剪枝 | `run_smdd_vnext.py` |
| `profiles/` + `skills/` | 17 | 499 | 6 个声明式角色 Profile（`lead-smdd`, `lead-e2e`, `rsi-reviewer`, 3 个支柱）+ 11 份精简 Skill | 由 `md-harness` 编译挂载 |
| `tests/` | 9 | — | 66 项端到端与单元测试（覆盖双宿主隔离、禁用核心词红线、代理去重、全部仪器与 RSI 棘轮） | `pytest` |

### 2.3 六大声明式 Profile 与隔离边界

| Profile | 角色 | 挂载 Skill 数量 | 挂载 CLI | 设计用途 |
| --- | :---: | :---: | --- | --- |
| **`lead-smdd`** | `lead` | **5**（3 `meta` + 2 `methods`） | `md-pocket`, `md-complex`, `md-sar`, `md-chem`, `md-fragment` | **SMDD-Benchmark 攻坚主战配置**（零 Subagent、零 `md-ledger` 仪式税、零 RSI 污染，`AGENTS.md` 仅 28 行） |
| `lead-e2e` | `lead` | 5（3 `meta` + 2 `orchestration`） | `md-subagent`, `md-bridge`, `md-gpu`, `md-job`, `md-ledger` | 端到端多支柱药物发现总控（编排 MolOrigin / MolCat / PRISM） |
| `sub-molorigin` | `subagent` | 1（`pillars/molorigin`） | `molorigin`, `md-bridge`, `md-ledger` | 靶点证据、文献与模板检索专家 |
| `sub-molcat` | `subagent` | 1（`pillars/molcat`） | `molcat`, `md-bridge`, `md-ledger` | 化合物库分层筛选与隔离对接专家 |
| `sub-prism` | `subagent` | 1（`pillars/prism`） | `prism`, `md-bridge`, `md-gpu`, `md-job`, `md-ledger` | 3D 生成、力场与离网 MD/FEP 物理专家 |
| `rsi-reviewer` | `reviewer` | 1（`rsi/offline-evolution-review`） | `md-rsi`, `md-ledger` | 严格离线异步的三轨 Meta-RSI 演化评审员 |

---

## 3. MolDarwin Lead（`lead-smdd`）深度架构设计

### 3.1 认知层重构：从“静态细化处方”到“题内涌现式自适应”

在 `vNext-0.4 → vNext-0.7` 阶段，我们曾尝试按题型写 4 份细化方法清单并不断追加经验规则；随后的盲测实验精准证明：**静态硬处方极易过拟合特定开发题并在盲测中反噬**（例如强压分类阈值导致盲测 `001` 特异性崩溃、强锁代理 `num_samples=10` 导致大蛋白 `005` 2406s 硬超时、强求 `median ≥ 0.80` 导致 `003` 耗时暴涨 3.5×）。

因此，`vNext-0.8 → vNext-0.9` 将 `lead-smdd` 的认知层精简重构为 **“3 份涌现式元认知回路 + 2 份无偏领域原语”**（总计 5 份、仅 **109 行**）：

```mermaid
flowchart LR
    A["1. problem-framing (22行)\n题内自建模: 指标代数 / 代理偏差 / 正交轴 / 延迟物理"] --> B["2. budgeted-experiment-design (25行)\n实测延迟自适应保真度 + 本地90s护栏 + 反事实正交证伪/叠加 + EVOI止盈"]
    B --> C["3. falsification-and-delivery (23行)\n对抗式评估器预演 + 代码核验全部数值 + 随时可交付"]
    A -.->|"按需二选一"| M1["methods/2d-sar-modeling (19行)\n双通道嵌套LOSO择优 + decoy特异性>=0.85"]
    A -.->|"按需二选一"| M2["methods/3d-structure-and-lead-design (20行)\n生化+3D几何联合 + 按需调用原子CLI与本地3D预筛"]
```

1. **题内自建模（`meta/problem-framing`）**：引导 Agent 在写代码/发请求前先从题面推导出本题专属的 **Task Physics Model**——包括精确评分数学（如 Jaccard 同时惩罚漏检与冗余接触）、本地代理与独立评估器的潜在偏差、可独立调节的正交自由度、以及截止时间与调用预算。
2. **自适应反事实实验回路（`meta/budgeted-experiment-design`）**：
   - **实测延迟物理**：第 1 次昂贵调用返回后计算 `feasible_calls ≈ remaining_wall_s / call_wall_s`；大蛋白自动降低初筛采样数、终选再用完整保真度复核，彻底解除硬编码死锁。
   - **正交探测与证伪转向**：首轮用 `<= 1/3` 预算探测独立轴；若同一轴/位点连续 2 次撞同一物理门，立即判定该轴证伪并切正交轴；互补正交轴用 `md-chem mmp` 做 2 元/3 元正交叠加。
   - **EVOI 止盈**：一旦已验证候选以干净边际通过全部约束即停手，抑制无谓的延迟税与工具刷屏。
3. **对抗式评估器预演（`meta/falsification-and-delivery`）**：落盘前站在独立盲测评估器视角反向审视终稿——所有距离、阈值、集合交并比均用代码实算，绝不目测。
4. **2 份无偏按需方法原语**：
   - `methods/2d-sar-modeling`：锚定 `md-sar benchmark` 真 OOF LOSO 基准，采用无偏 `max min(OOF recall, OOF specificity)` 工作点与规范化防御处理。
   - `methods/3d-structure-and-lead-design`：强调靶点结构生物化学与 3D 几何结合，按需使用 `md-pocket`、`md-complex`、`md-chem`、`md-fragment`。

### 3.2 五大无状态原子仪器能力边界

所有仪器遵循统一契约：无隐藏全局状态、输出确定性 JSON、纯 stdlib + `importlib` 惰性加载科学包、单次调用秒级完成。

| 仪器 CLI | 核心子命令 | 关键科学能力（含 `vNext-0.9` 计算代差原语） |
| --- | --- | --- |
| **`md-pocket`** | `cavity`, `vectors` | LIGSITE PSP 凹度过滤、连通空腔 BFS、局部空腔开放度加权、无金属结构催化三联体金属中心推断、同源多链 Kabsch Cα 对齐与跨拷贝立体保守度（`copy_fraction`）、**正式电荷严格盐桥门禁（过滤分子内已中和盐桥与背向空腔侧链，输出 `salt_bridge_gate_summary`）**、配体退出射线空间探测。 |
| **`md-complex`** | `interactions`, `diff`, `pose-rmsd`, `boltz-spec`, **`screen-hops`** | 自动调用真实 **PLIP**（含 `.cif` `TER`/`CONECT` 修复）；全构象目录批量 Jaccard/Tanimoto 对比与 **`EXTRA_CONTACTS_PENALTY` + `top_extra_contacts` 冗余接触早停告警**；受体口袋 Cα 对齐 RMSD 与重复片段环歧义检测；**`screen-hops` 参考姿态刚体 `CrippenO3A/O3A` 药效团对齐 + 本地真 Jaccard/碰撞秒级预筛**（内置 `--max-seconds` 护栏）。 |
| **`md-sar`** | `contrast`, `benchmark`, `validate` | 活性/非活性描述子与 2D 拓扑药效团对对比；**双通道真 OOF LOSO 基准（Channel A `sparse_pharm_pair_rule` 2D 拓扑药效团距离对稀疏规则 vs Channel B 连续指纹/L2 逻辑回归）+ 通用药物 `decoy_specificity >= 0.85` 硬门禁**；隔离临时目录安全验证与外围扰动压力测试。 |
| **`md-chem`** | `profile`, `scorecard`, `mmp`, `analogs` | RDKit 物化性质/SA/PAINS/Brenk/Morgan Tanimoto/Scaffold MCS；声明式多目标 `optimize`/`hold`/`hard` 计分板；**升级版 `mmp` 支持 2 元/3 元正交组合 Free-Wilson 枚举 + 加性不确定度下界（`lcb_worst_margin`）+ 非支配帕累托前沿排序（`pareto_front`）**；定向类似物生成。 |
| **`md-fragment`** | `geometry`, `link`, `grow`, **`screen`** | 多片段间距离/退出角/口袋净空测量；**`screen` 受约束 ETKDG + MMFF94s 仅松弛连接体本地 3D 预筛（应变能 `strain_kcal_mol`、受体碰撞、`distinct_substructure_matches` 歧义校验、局部接触 `contact_recall`/`contact_jaccard`）**，内置 `--max-seconds` 护栏。 |

### 3.3 隔离执行、无损代理与防膨胀治理

- **绝对网络隔离**：求解容器运行于 `--network none` + `--cap-drop ALL`，仅通过宿主机受控本地 TLS 代理访问推理模型 API，严禁外网检索或泄漏。
- **无损透明代理（`md-oracle-proxy`）**：拦截并缓存重复的 `(tool, canonical_smiles, params)` 请求（零重复扣费），默认补齐 `num_samples=10`，但**不再强制覆盖** Agent 为大蛋白主动指定的初筛低采样数。
- **确定性资产与磁盘治理**：每次评测通过固定 `runtime_sha256` 的冻结评估器打分；完成后自动裁剪 Boltz 体积庞大的 `.npz` 矩阵与冗余 `.cif`，将单次 10 题运行磁盘占用压在 `200–400 MB` 级。

---

## 4. SMDD-Benchmark 实证演化与 36 题无偏差单次基线

### 4.1 从 `v0.1` 到 `v0.8` 的真实教训（为什么必须用严格单次盲测）

我们在 16 题开发对照集上进行了 7 轮快速迭代（`v0.1 → v0.7`），通过只重跑失败题并合并前代已过题，账面通过率一路升至 `13/16 (81.25%)`；但紧接着执行的 **20 题全新盲测留出对照** 与 **16 题全量严格单次复测（`vNext-0.8`）** 揭穿了两个极其宝贵的真相：

1. **多轮失败重跑存在严重 `pass@k` 幸存者偏差**：在 LLM 推理与 Boltz 扩散随机性下，仅重跑失败题会把单次约 `37.5%` 的通过率虚高到 `81.25%`。因此，MolDarwin 已正式废止累积合并口径，全面确立 **严格单次直通（`1×`）配对基准**。
2. **盲测直接抓出了 `v0.4–0.7` 的三处过约束反噬**，并驱动了 `v0.8` 的成功减法重构：
   - 取消 `oracle_proxy` 强制 `num_samples=10` 后，`v0.8` 盲测均时从 `v0.7` 的 `950s` **直降 -37% 至 `595s`**，大蛋白超时问题消失；
   - 取消 `v0.7` 阈值强下偏后，`001` 盲测特异性从崩盘的 `0.442` 恢复到 `0.900`。

### 4.2 36 题严格单次（`1×`）配对基线总账（`gpt-6.2-sol high`）

以下为当前零幸存者偏差的 **36 题完整配对单次基线**（16 题 Dev `v0.8` + 10 题盲测 B1 `v0.7` + 10 题盲测 B2 `v0.8`，对比同配置 `bare_codex`）：

| 任务族 | Dev 16 (`bare` vs `MD`) | Blind 20 (`bare` vs `MD`) | **36 题合计 (`bare` vs `MD`)** | 净差 | 核心实证诊断 |
| --- | :---: | :---: | :---: | :---: | --- |
| `smdd_001`（2D 药效团） | `1/3` vs `0/3` | `0/4` vs `0/4` | `1/7 (14.3%)` vs **`0/7 (0.0%)`** | **-1 (-14.3pp)** | **当前净扣分区**：Skill 引导偏离清晰结构规则，导致 `Q99873`/`O00748`/`Q86SK9` 高召回但特异性破 `0.80`。 |
| `smdd_002`（3D 口袋） | `2/4` vs `1/4` | `0/4` vs `0/4` | `2/8 (25.0%)` vs **`1/8 (12.5%)`** | **-1 (-12.5pp)** | **当前净扣分区**：盲测 `P55055` 虽 `2/3 vs 0/3`（差 `0.017 Å`），但 `P00374` 单次波动且无化学类型硬纠偏。 |
| **`smdd_003`（骨架跃迁）** | `1/3` vs **`2/3`** | `1/4` vs `1/4` | `2/7 (28.6%)` vs **`3/7 (42.9%)`** | **+1 (+14.3pp)** | **真实领先区**：盲测 3 道未过题 `5UEN/6ME6/7OKM` PLIP **全胜 `+0.07~0.10`**，但 `3WV3/6ME6/7OKM` 仍因召回率早停扔掉一半 Boltz 预算。 |
| **`smdd_004`（多目标优化）** | `2/3` vs `2/3` | `3/4` vs `3/4` | `5/7 (71.4%)` vs **`5/7 (71.4%)`** | `0` | **稳健高分区**：整体 71.4%，ADMET 略省；瓶颈在 19–21 项强耦合题（`BCL6_5` 18/19、`DHODH_18` 20/21）。 |
| **`smdd_005`（片段连接）** | `0/3` vs **`1/3`** | `0/4` vs `0/4` | `0/7 (0.0%)` vs **`1/7 (14.3%)`** | **+1 (+14.3pp)** | **真实领先区**（注：Blind B2 有 2 题为基准自身不可解/评测器 `rmsd=[None]` 缺陷）；主要失分源于本地重脚本拖超时（`P00533`）与缺少三维局部预筛。 |
| **3D Oracle 族小计（`003–005`）** | **`3/9` vs `5/9`** | **`4/12` vs `4/12`** | **`7/21 (33.3%)` vs `9/21 (42.9%)`** | **+2 (+9.5pp)** | **原子 3D 工具已显现真收益** |
| **纯 CPU 族小计（`001–002`）** | `3/7` vs `1/7` | `0/8` vs `0/8` | `3/15 (20.0%)` vs `1/15 (6.7%)` | **-2 (-13.3pp)** | **需彻底止血并升级方法学** |
| **全量 36 题合计** | **`6/16` vs `6/16`** | **`4/20` vs `4/20`** | **`10/36 (27.8%)` vs `10/36 (27.8%)`** | **`0`（`DEFER`）** | **Dev 16 相对 `v0.1 (4/16)` 严格单次净胜 `+2 (ADMIT)`，但距“打穿 SMDD”还缺真正的计算工具代差。** |

---

## 5. 打穿 SMDD-Benchmark 的系统性升级路线图（vNext-0.9 → vNext-1.0）

36 题严格单次基线揭示了一个核心本质：**面对 `gpt-6.2-sol high` 这样强大的底座模型，仅靠提示词和基础检查工具最多带来 `+0.05 ~ +0.10` 的连续边际微调，无法在盲测二元悬崖上拉开 `+25pp` 以上代差**。要真正**打穿 SMDD-Benchmark**，下一阶段必须构建 **`bare_codex` 在单题 5 分钟内绝无可能手写出来的“计算代差原语”**，同时严格守住轻量化与零过拟合底线：

### 5.1 立即止血项（P0：`vNext-0.9` 已落地，待严格 1× 盲测验收）

1. **止血 `smdd_001`（消除 Specificity 崩盘）**：
   - 删除 `2d-sar-modeling` 中误导性的“放宽 decoy 误报”偏置，改为 **双通道客观择优**：用严格嵌套 LOSO CV 同时评估 **(a) 结构化药效团 SMARTS/拓扑对稀疏规则** 与 **(b) 连续指纹/描述子 L2 模型**，仅按 **严格 Out-of-Fold `min(Recall, Specificity)` + 通用药物 decoy 特异性 `>= 0.85`** 客观胜出者决策，不再先验排斥清晰结构基序（立刻挽回 `Q99873` 类稳过题）。
2. **根治 `smdd_003` 虚假早停（`md-complex diff` +12 行硬诊断）**：
   - 在 `md-complex diff` 输出顶层新增 **`EXTRA_CONTACTS_PENALTY`** 告警与 `top_extra_contacts` 列表（当 `recall >= 0.80` 但 `tanimoto < 0.75` 或 `frac_models_ge_075 < 0.70` 时显式亮红灯），直接堵死 `3WV3_0`（用 1/8）、`6ME6_0`（用 2/8）、`7OKM_0`（用 4/8）把一半以上 Boltz 预算原封不动扔掉的问题。
3. **根治 `smdd_005` 本地脚本耗时失控（时间护栏）**：
   - 在 `budgeted-experiment-design` 增加明确墙钟护栏：**单次本地构象/筛查脚本总耗时不超过 `90s`**，任何需要 `> 60s` 的三维枚举必须限容/设超时，确保 8 次 Boltz 预算全部在截止时间前高价值耗尽（彻底消除 `P00533_1` 仅跑 4 次 Boltz 即 2401s 超时）。

### 5.2 打造真“计算代差”原语（P1：`vNext-0.9` 五大原语已全部实现，待严格 1× 盲测验收）

| 目标任务族 | 当前 1× 水平 | 目标 1× 水平 | 核心“真工具代差”设计（纯通用计算药化，零基准硬编码） |
| --- | :---: | :---: | --- |
| **`smdd_005`（片段连接/生长）** | `14.3%`（`bare 0%`） | **`60%+`** | **本地 3D 片段锚定连接体快速预筛算子（`md-fragment screen`）**：给定 1–2 个晶态固定片段与受体 PDB，用 RDKit 受约束 ETKDG + MMFF94s 仅松弛连接体，在 **30 秒内本地评估 50–200 个候选 SMILES** 的受约束应变能、受体碰撞数、PLIP 关键接触保留率与无重复环匹配，**只把三维几何过关的 Top 候选送给 8 次 Boltz**（对比 `bare` 靠 2D 直觉盲猜 8 次，形成代差）。 |
| **`smdd_003`（骨架跃迁）** | `42.9%`（`bare 28.6%`） | **`75%+`** | **参考姿态刚体药效团对齐 + 本地 PLIP Jaccard 预筛**：利用参考配体 3D 坐标在本地 30 秒内筛选 30–100 个低相似（`Tanimoto < 0.50`, `MCS < 0.65`）且刚性紧凑的新骨架，按**真实 Jaccard（同时惩罚冗余疏水接触）**排序后再送 Boltz，确保首轮即命中高共识率（`≥ 7/10` 构象过线）。 |
| **`smdd_004`（多目标优化）** | `71.4%`（`bare 71.4%`） | **`85%+`** | **在线自适应多目标 MMP 帕累托引擎（升级 `md-chem mmp`）**：在已有 2 元 Free-Wilson 加性预测基础上，支持 **2 元/3 元组合自动枚举 + 局部 Tanimoto/硬规则预滤 + 不确定度加权帕累托排序**，在 15 次 ADMET 预算内稳定打穿 `BCL6_5`（18/19）、`DHODH_18`（20/21）这类强耦合多目标悬崖。 |
| **`smdd_002`（3D 口袋药效团）** | `12.5%`（`bare 25.0%`） | **`55%+`** | **口袋化学类型与保守性联合校核**：为 `md-pocket` 补齐“正式电荷（`Cation`/`Anion`）严格盐桥门禁”（仅当存在明确带相反电荷且暴露面向腔内的 `Asp/Glu` 或 `Arg/Lys` 侧链时才标离子特征，消除 `P28482`/`P42574` 把中性氢键位误判为 `Anion`/`Acceptor` 的高频失误），并与口袋中心加权空间分散解耦。 |
| **`smdd_001`（2D 药效团）** | `0.0%`（`bare 14.3%`） | **`50%+`** | **小样本嵌套 LOSO 自动特征选择与多模型集成（升级 `md-sar benchmark`）**：引入 2D 药效团距离对特征 + 稀疏 L1/L2 逻辑回归 + 不对称指纹核的严格嵌套交叉验证，自动输出最稳健、低维、可直接嵌入独立脚本的参数化打分器与平衡置信阈值。 |

---

## 6. 离线三轨 Meta-RSI 自主演化闭环与防膨胀治理

为了避免未来迭代再次出现“`.py` 不断堆积”或“开发集过拟合”，重构后的 MolDarwin 已将演化纪律固化为机器可执行的离线 Meta-RSI 协议（`profiles/rsi-reviewer.json` + `skills/rsi/offline-evolution-review/SKILL.md` + `src/md_harness/rsi/`）：

```mermaid
flowchart LR
    DEV["Dev 批处理轨迹\n(md-episode/1 + 压缩轨迹摘要)"] --> AUD["1. Claim-vs-Grader 差异审计\n+ 跨题失败聚类"]
    AUD --> T{"2. 三轨严格分级与反膨胀门禁"}
    T -->|"Track A: <=40 LOC 缺陷修复\n或 Rule-of-Three (>=3题重复脚本)"| CODE["code_instrument"]
    T -->|"Track B: <35行涌现原则\n零基准/靶点硬编码"| SKL["conditional_skill"]
    T -->|"Track C: 客观静默错误门禁\n禁止破坏自适应自由度"| GRD["boundary_hardening"]
    CODE --> PRUNE["3. 强制剪枝审计 + pytest/ruff/卫生红线"]
    SKL --> PRUNE
    GRD --> PRUNE
    PRUNE --> BLIND["4. 物理隔离 Blind Held-Out 单次配对评测\nmd-rsi check-ratchet (通过率 + 耗时比)"]
    BLIND -->|"ADMIT"| PROMOTE["晋级新主线 + 哈希签名账本 md-rsi record-decision"]
    BLIND -->|"REJECT / DEFER"| REVERT["自动回滚并保留反证记录"]
```

**四条不可妥协的演化铁律**：
1. **Dev / Blind 物理隔离**：Meta 演化器只能阅读 `dev` 轨迹与公开输入，盲测留出集仅在验收阶段作为黑盒评估。
2. **禁止累积幸存者合并**：任何新版本晋级必须以**同版本全量严格单次（`1×`）盲测配对结果**为准，同时受 `--max-cost-ratio` 耗时与预算比约束。
3. **Skill 优先、工具遵从“三次法则（Rule of Three）”**：优先修复客观测量口径缺陷或提炼涌现式元认知；仅当 `>= 3` 个不同靶点反复手写同类 `> 40` 行易错脚本时，才允许抽象沉淀为新的原子 CLI 子命令。
4. **强制剪枝淘汰机制**：任何被盲测证伪的规则、代理硬夹具或低价值代码必须立即删除，保持外骨骼长期轻盈。

---

## 7. 工程质量红线与验收清单

| 维度 | 当前基线状态 | 强制自动化门禁 |
| --- | --- | --- |
| 单元测试 | **76 / 76 `pytest` 通过** | 覆盖全部 7 个核心子包 + 5 大可演化领域包 + 哈希链 RSI 谱系 + SMDD 适配层 |
| 代码静态检查 | **`ruff check` 0 告警** | Python 3.10+ 兼容，禁用 f-string 内反斜杠 |
| 入口文档精简度 | `lead-smdd` 及全部 5 个领域包 `AGENTS.md` = **28 行** | `MAX_ENTRY_DOC_LINES = 65`（测试硬拦截） |
| Skill 体积控制 | `lead-smdd` 5 份合计 **109 行**；5 份领域包 `SKILL.md` 单份 `25–30 行` | `MAX_SKILL_LINES = 120` / `MAX_PACK_SKILL_LINES = 60`（测试硬拦截） |
| 演化谱系防篡改 | 5 个领域包 `lineage.jsonl` 哈希链 **100% `CHAIN_OK`** | `md-harness doctor` + `md-rsi lineage` 强校验 |
| 内核去基准隔离 | `src/md_harness/`、`skills/` & `packs/` 零 SMDD 字符串 | `FORBIDDEN_CORE_STRINGS` 测试硬拦截 |
| 依赖洁净度 | `instruments/*.py` 零顶层重依赖 `import` | `test_instruments_architectural_hygiene` 硬拦截 |
| 上游参考仓保护 | `etalon/` `git status` 100% 洁净 | 严格只读 |
