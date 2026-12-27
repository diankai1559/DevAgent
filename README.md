# DevAgent MVP：开发专用单 Agent

用 LangChain 实现的“开发专用单 Agent”最小可行系统：**程序负责编排、阶段、状态机、锚点与验收；单 Agent 负责在工具里真实开发**。多 Agent 的职责被内化为“程序化编排 + 单 Agent 执行 + 隔离的测试子 Agent”，避免 Agent 间传话造成需求失真。

- 语言 / 运行环境：Python 3.12、Windows 11（命令提示符 `cmd`）
- 模型：DeepSeek `deepseek-flash`（默认；通过 `ChatOpenAI` 兼容接口调用，`DEEPSEEK_API_KEY` 从环境变量读取）
- 实测范围：57 个单元测试通过；上下文管理使用 LangChain `SummarizationMiddleware`（追加式摘要调用复用前缀缓存）+ `FilesystemFileSearchMiddleware`（grep/glob + ripgrep）；`read_file` 采用行范围读取策略，改动已有文件用 `edit_file` 精确替换

## 快速开始

```powershell
# 项目根目录 C:\Users\hp\Desktop\seacode
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-..."   # 必填，代码中不落盘、不打印
$env:PYTHONIOENCODING = "utf-8"    # 可选：避免旧版控制台编码问题

# 1) 内置演示（自动确认需求草案，适合验证闭环）
python -m devagent demo --out runs

# 2) 内置演示，人工确认需求草案
python -m devagent demo --interactive --out runs

# 3) 任意开发任务（不加 --yes 时需要交互确认；管道/CI 中用 --yes）
python -m devagent run "用 Python 写一个 todo 命令行工具并附带 README 与 unittest" --yes --out runs

# 4) 真实项目全流程测试：需求文件 → 规划器生成需求锚点/验收标准 → 开发 → 独立验收
python scripts/run_canteen_e2e.py --out runs/real_canteen

# 分段运行（推荐，S1 后暂停检查压缩/任务状态，再恢复 S2 到收口）
python scripts/run_canteen_e2e.py --out runs/real_canteen_phased --stop-after-stage S1 --max-cost-cny 5 --max-compressions 50 --max-read-only-streak 20
python scripts/run_canteen_e2e.py --resume runs/real_canteen_phased/<run_dir> --max-cost-cny 5 --max-compressions 50 --max-read-only-streak 20

# 运行止损（默认值）：累计成本 > ¥5、压缩次数 > 50、连续只读调用 >= 20 时，
# 在下一轮模型调用前抛 RunStopRequested 自动停止并保存 events.jsonl / state.json / report.json；
# --resume 会沿用已累计成本继续按总预算 ¥5 止损。
```

可选参数：`--model`（默认读取 `DEVAGENT_MODEL` 或 `deepseek-flash`）、`--out`（默认 `runs`）、`--max-attempts`（每阶段验收尝试上限，默认 6）、`--max-plan-revisions`（计划修订上限，默认 3）、`--max-continuations`（主 Agent 提前停止后的续跑上限，默认 3）、`--recursion-limit`（单次 Agent 运行的 LangGraph 递归上限，默认 160）。

环境变量：`DEEPSEEK_API_KEY`（必填）、`DEEPSEEK_BASE_URL`（默认 `https://api.deepseek.com`）、`DEVAGENT_MODEL`。

## 运行流程

1. **需求草案**：`Planner` 一次结构化输出 `RequirementDraft`（包含 `RequirementAnchor` + `ExecutionPlan`）；程序再做校验（ID 唯一、覆盖全部 R、阶段与验收标准数量限制）。人工或 `--yes` 确认后，锚点序列化为 canonical JSON 并计算 SHA-256，写入 `requirement.json`，随后任何代码路径都不会修改它。若调用方提供场景事实（如 `scripts/canteen_scenario.json` 的运行契约与验收基线），会以固定事实块注入规划器，并随 `requirement.json` 留痕、在恢复运行时复用。
2. **初始化运行目录**：`runs/<timestamp>-<slug>/` 下建立 `workspace/`、`tests/`、`events.jsonl`，主 Agent 只有一个 `create_agent` 实例，工具闭包捕获程序态 `RunContext`。
3. **缓存友好的上下文注入**：`middleware.py` 每次模型调用前只重写 system prompt 和消息副本的固定前缀：
   - system prompt = 基础提示 + 完整需求锚点（含 SHA-256）+ 规划总览；阶段切换时逐字不变（计划修订仅更新总览）；
   - system 之后只有两个阶段块：已完成阶段索引、当前阶段需求；紧接着是**完整对话历史**（append-only，不再按阶段重置、不再过滤旧消息）；
   - 不再注入阶段 kickoff、简短需求（short_stage）、末尾 reminder、每轮重算的 task_state/read_index；
   - **压缩**：对齐 OpenCode v2 策略：上下文窗口上限设为 **400k tokens**（`DEEPSEEK_MAX_INPUT_TOKENS`），触发阈值默认 85%（约 340k，`DEVAGENT_COMPRESS_TRIGGER_FRACTION`，可用 `DEVAGENT_COMPRESS_TRIGGER_TOKENS` 显式指定），按 token 预算保留最近约 15000 tokens 对话（`DEVAGENT_COMPRESS_KEEP_TOKENS`），触发统计会计入 `system_text`、工具 schema、`index/stage` 阶段块，但保留预算只按历史消息计算；
   - **压缩调用方式**：触发时把压缩要求**追加在当前完整对话尾部**，用同一个模型并携带**与主请求完全相同的 system/工具/历史前缀**调用 API（复用 prompt cache，只新增尾部指令 token）；注意不能覆盖 `tool_choice`，否则 provider 会丢弃工具 schema、使整段缓存失效；再把输出摘要拼回 `HumanMessage(summary) + 最近约 15k 原文`；摘要调用通过 `actor="summarizer"` 记入 `model_call_metrics`，成本计入总成本并在 `context_compressed` 事件记录 `compression_cost_cny` 与 `summary_cached_tokens`；`trim_tokens_to_summarize=None` 不做 4000-token 截断；若触发线低于「固定开销 + 保留预算」，程序会自动抬高并写 `compression_guard_adjusted` 日志，避免每轮重复压缩；
   - 单次模型回复最多 3 个并行工具调用，超出部分推迟并在下一轮提示模型重发。
4. **单 Agent 执行**：主 Agent 使用 LangChain 内置 `FilesystemFileSearchMiddleware` 提供 `grep_search` / `glob_search`（优先 ripgrep，自动回退 Python）定位内容；`read_file` 按行范围读取（返回带行号内容，最多 2000 行 / 约 50000 字符，允许重复读取）；改动已有文件用 `edit_file`（唯一子串精确替换，重复命中时拒绝或要求 `replace_all`），新建/整体重写才用 `write_file`；另有 `run_command`、`request_stage_advance`、`request_plan_revision`。
5. **独立验收**：`request_stage_advance` 只触发程序调用 `Tester`。测试子 Agent 使用全新的 `create_agent`，输入只有 `TestPayload`（阶段标准 + 程序生成的产物清单 + 环境说明 + 可选 `baseline_facts` 运行契约与固定基线）；它看不到开发对话、自述或推理，只看得到只读沙箱工具（`list_files` / `read_file` / `run_command`）。返回结构化 `StageTestVerdict`。提示词要求它按运行契约直接执行、把同一标准的多项检查合并成一条命令、并行发起互不依赖的检查，不再自行发现启动方式。
6. **程序裁决**：`reconcile_verdict` 校验 `stage_id`、每条标准恰好一条结果、证据非空，并重新计算 `passed`；只有全部通过才由 `StageMachine` 推进。失败则把结构化证据返回给主 Agent 继续修复；达到尝试上限可选择修订计划。
7. **计划修订（可回退）**：`request_plan_revision(reason, target_stage_id)` → 程序校验「当前或更早阶段」→ `Planner.revise_plan` 只重写 `ExecutionPlan` → 重新 `validate_plan` → 状态机回退到目标阶段并保留已通过前缀；锚点哈希不变，计划修订号 +1。规划器失败或新计划非法时状态机保持原样。
8. **文件搜索与读取**：`FilesystemFileSearchMiddleware` 提供 `glob_search` / `grep_search`；`grep_search` 支持正则、`include` 过滤和 `files_with_matches` / `content` / `count` 输出。`read_file` 支持相对路径与 grep 返回的 `/...` 虚拟路径，按行范围读取并带行号，不再做程序侧已读拦截；大文件用 `start_line`/`end_line` 分段读。
9. **完成**：状态机 `completed` 后中间件清空工具，只让模型输出最终摘要；程序写出最终报告。

## 核心机制与代码位置

| 机制 | 实现位置 | 关键点 |
|---|---|---|
| 需求确认与不可变锚定 | `devagent/models.py`、`devagent/state_machine.py`、`devagent/planner.py` | `anchor_hash` 以 canonical JSON 计算；`requirement.json` 冻结锚点；`validate_plan` 强制每个 R 被验收标准覆盖 |
| 阶段划分 | `devagent/models.py`、`devagent/state_machine.py`、`devagent/context.py` | 1~5 个 `StageSpec`；`StageMachine` 掌握进度、尝试次数与通过前缀 |
| 分段注入 + 框架压缩 | `devagent/prompts.py`、`devagent/middleware.py`、`devagent/context_policy.py` | 稳定 system（锚点 + 总览）；阶段索引/需求 + 完整历史；LangChain `SummarizationMiddleware` 接近上下文上限时压缩 |
| 单 Agent 执行 + 工具 | `devagent/tools.py`、`devagent/context_policy.py`、`devagent/orchestrator.py`、`devagent/workspace.py` | `create_agent` 单实例；LangChain `FilesystemFileSearchMiddleware` 提供 grep_search/glob_search；行范围 read_file；`edit_file` 唯一子串精确替换；`Workspace` 做路径与命令封装 |
| 隔离测试子 Agent | `devagent/subagent.py`、`devagent/models.py` | `TestPayload` 仅含标准/产物清单/环境；独立 `create_agent` + 只读工具；结构化 `StageTestVerdict`；程序重算 `passed` |
| 验收前置 + 状态机切换 | `devagent/tools.py`、`devagent/context.py`、`devagent/state_machine.py` | 只有 `request_stage_advance` 触发验收；只有程序裁决通过后 `submit_verdict` 才推进 |
| 验收标准前置 | `devagent/prompts.py`、`devagent/state_machine.py` | 草案即要求每条标准给出可执行 `verification` 与所覆盖 `requirement_ids` |
| 规划期总览与可回退修订 | `devagent/planner.py`、`devagent/context.py`、`devagent/orchestrator.py` | `ExecutionPlan.structural_overview/acceptance_overview` 注入；仅能回退当前或更早阶段；记录修订日志与回滚次数 |

## 运行产物

`runs/<run_id>/` 包含：

- `requirement.json`：用户原始请求、确认的需求锚点（含 SHA-256）、初始执行计划、前提假设与开放问题。
- `state.json`：最终状态机快照（阶段记录、最后裁决、修订记录、产物清单）；暂停/止损后可用于 `--resume` 恢复（被外部强杀时可能滞后，需结合 `events.jsonl` 重建）。
- 踩坑与修复记录：`docs/lessons-learned.md`（压缩、注入结构、规划器 JSON、DeepSeek reasoning_content、run_command 管道挂死、交付物识别、止损恢复等）。
- `events.jsonl`：完整运行日志（`model_call_injected`、`model_call_metrics`、`context_compressed`、工具原始结果、测试验收、计划修订、最终状态）。
- `report.json` / `report.md`：结构化与人类可读报告（锚点、阶段结论、修订、产物、最终摘要）。
- `tests/`：每次独立验收的输入、工具轨迹与结构化结论（`S{n}_attempt{m}_input.json`、`*_trace_*.json`、`*_verdict.json`）。
- `workspace/`：Agent 实际产出的工作区。

报告字段示例：`success`、`anchor_sha256`、`plan.revision`、`plan_revisions`、`machine.transition_count`、`machine.rollback_count`、`artifacts`、`model_call_count`。

## 测试

```powershell
python -m pytest -q
```

CI：`.github/workflows/ci.yml`（windows-latest + Python 3.12，跑全量测试与导入冒烟）。关键决策记录在 `docs/adr/`：

- `0001` 上下文压缩交给框架，删除自研折叠；
- `0002` 摘要调用必须与主请求共享同一份工具块（`tool_choice` 会打穿缓存）；
- `0003` 测试子 Agent 不保留跨阶段记忆；
- `0004` 场景事实由程序注入规划器与 Tester。

当前测试覆盖：

- `tests/test_state_machine.py`：锚点/计划校验、裁决重算、推进/失败/封顶/回滚；
- `tests/test_anchoring.py`：分段注入顺序、稳定 system、阶段切换/重置与已完成阶段索引、阶段推进控制结果归属上一阶段、压缩批次合并与阈值重算、20k/50k/45k 阈值与两级有损兜底、结构化任务状态字段、程序侧已读索引与压缩后拦截、并行工具限流与工具执行前预算预估、计划修订后的注入与回滚；
- `tests/test_plan_revision.py`：当前/更早阶段回退、非法目标拒绝、上限、规划器失败不改状态、非法新计划拒绝；
- `tests/test_subagent_isolation.py`：`TestPayload` 字段白名单、`baseline_facts` 注入、不泄露对话/凭证、只暴露只读工具与命令工具；
- `tests/test_workspace.py`：路径越界拒绝、命令环境净化（不泄露 `DEEPSEEK_API_KEY` 等，保留 `SystemDrive`）、清单忽略缓存、AST 文件结构缓存与写入/命令后失效。
- `tests/test_metrics.py`：DeepSeek usage/缓存字段提取、峰谷价格与成本、未命中归因求和、外部回调、工具规则准确率、middleware 采集与错误路径。
- `tests/test_baseline_scenarios.py`：A/B/C/D 基线场景草案校验、大文件行数与 16 节点链式数据完整性。

## 安全边界与已知限制

- **不是操作系统级沙箱**：`Workspace.resolve` 约束文件工具只能访问工作区内相对路径；`run_command` 的工作目录固定在工作区、环境变量使用白名单（清除 API Key 等凭证，保留 Windows 必需的 `SystemRoot`/`SystemDrive` 等），但 shell 进程本身仍拥有当前用户的文件系统与网络权限，且提示词要求禁止联网只属于策略约束。生产环境应将工作区放入容器/低权限账户，并在网络层做隔离。
- 验收标准的可执行性与期望值质量取决于规划模型输出；本项目通过独立测试子 Agent 失败证据 + `request_plan_revision` 来修正标准侧缺陷，并记录修订历史。
- 主模型与测试子 Agent 共用配置的 LLM 客户端；测试子 Agent 通过独立输入、独立 Agent 实例、只读工具与程序重算实现隔离，而不是通过不同模型实现隔离。
- 当前为顺序执行单任务 MVP，无并行阶段、断点续跑与多用户隔离。
- 模型生成计划较长时单次调用可能较慢（默认请求超时 150 秒，规划器最多重试 3 次）。`deepseek-flash` 可能偶尔在工具输出后未产出结构化结论，测试子 Agent 内置 2 次尝试。

## 上下文工程基线（2026-12-21）

目标：在不修改执行机制的前提下，为后续「需求注入位置/折叠增强/阶段标记与压缩决策树/缓存成本模型」四类改造建立可重复对照的基线。

- 机制基线 commit：`13db893`；模型：`deepseek-flash`，`temperature=0.0`；提示词与代码树哈希记录在 `runs/baseline/manifest.json`。
- 成本口径：DeepSeek 官方价格（`https://api-docs.deepseek.com/zh-cn/quick_start/pricing/`，2026-12-21）：`cost = cached/1e6*命中价 + uncached/1e6*未命中价 + output/1e6*输出价`；高峰/空闲时段自动判定。
- 场景：A 大文件（1655 行）目标函数实际返回值；B 16 节点链式顺序读取（约 22 次主 Agent 调用）；C 无关大归档读取与折叠；D 四阶段小模块串联。每个场景 3 次，全部成功（12/12）。
- 均值摘要：A 成本 ¥0.031588、B ¥0.074963、C ¥0.065986、D ¥0.143781；缓存命中率 71.6% / 82.8% / 74.2% / 73.7%；压缩次数全部为 0。
- 关键观测：B 主 Agent 未命中主要来自 `history_delta`（64.9%），`injected_requirement` 仅 1.6%；每轮 `latest_message` 仍占 16.2%。C 大结果折叠平均累计省约 11488 token/run，但 B/D 的小结果折叠常无正收益甚至变长；A 模型通过猜行号只读了 7.4%~16.4% 的行，但伴随折叠 ID 猜错与低工具准确率（19.5%）。
- 报告与机器可读结果：`baseline/BASELINE_REPORT.md`、`baseline/baseline_summary.json`；每次运行原始文件在 `runs/baseline/<场景>/<run_id>/`（`metrics.json`、`report.json`、`events.jsonl`、`workspace/`）。

```powershell
# 运行/补齐基线（manifest 支持累计续跑；改造后对比建议换 --out 新目录）
python -m baseline.run_baseline --scenarios A B C D --runs 3 --out runs/baseline
# 重新生成报告与汇总
python -m baseline.analyze --out runs/baseline --report baseline/BASELINE_REPORT.md
```

对比协议：改造前后固定同一组场景、种子文件、固定草案、模型与温度；每场景至少 3 次；任何改造不得降低任务成功率或阶段验收通过率。详见 `baseline/BASELINE_REPORT.md` 第 10 节。

### 上下文工程改造后对比（2026-12-21）

按同一协议在新目录 `runs/after` 重跑 12 次（A/B/C/D 各 3 次），全部成功（12/12），所有阶段均首轮验收通过（1.0），未触发压缩（该批运行使用旧阈值 250k/400k，场景规模未达到；当前阈值已改为基预算 20k / 总上限 50k / 固定前缀有损 45k，待新小任务与全流程验证）。

| 场景 | 改造前均值成本 ¥ | 改造后均值成本 ¥ | 变化 | 平均模型调用（前→后） | 峰值上下文 token（前→后） |
|---|---:|---:|---:|---:|---:|
| A 大文件 | 0.031588 | 0.027524 | -12.9% | 14.3→15.7 | 7171→8406 |
| B 链式多轮 | 0.074963 | 0.045543 | -39.2% | 30.7→30.0 | 9388→8363 |
| C 归档折叠 | 0.065986 | 0.029061 | -56.0% | 23.0→21.3 | 6245→4335 |
| D 四阶段 | 0.143781 | 0.050864 | -64.6% | 45.0→37.3 | 9874→4764 |

- 改造后 system prompt 跨阶段哈希一致；D 场景 4 次阶段重置均生成累积索引（`stage_context_reset`），阶段切换后旧阶段历史被过滤。
- 新的 3 倍折叠收益门槛使 B/C/D 不再折叠小结果（`folds_count=0`），但整体 token 与成本仍下降；A 因新前缀段略增峰值上下文，成本仍下降。
- 单元测试从 36 增至 57 通过；压缩阈值、两级有损、结构化任务状态、程序侧已读索引、并行预算控制、分段注入与文件结构缓存均有单元测试覆盖。
- 原始对比报告：`baseline/COMPARISON_REPORT.md`、`baseline/AFTER_REPORT.md`；机器可读汇总：`runs/after/baseline_summary.json`。

## 实测结果（2026-12-18）

- 单元测试：`python -m pytest -q` → 24 passed（MVP 时点；2026-12-21 加入基线测量后为 36 passed，加入上下文改造与边界修复测试后为 43 passed）。
- 微型闭环（2 阶段、2 条标准，真实 DeepSeek）：成功，验收通过，最终摘要完整。
- 完整内置演示：`python -m devagent demo --out runs` → `success=True`，run id `20261218-142741-wc-lite-py-gnu-wc`：
  - 3 个阶段全部通过独立验收（S1 3 条、S2 4 条、S3 4 条验收标准；均第 1 次验收通过，其中 S1 测试子 Agent 第 1 次内部尝试未产出结构结论，第 2 次成功）；
  - 需求锚点 SHA-256 `368b2e39a4d55a4d…` 在 `requirement.json`、`state.json`、`report.json` 与全部 27 次 `model_call_injected` 日志中一致；
  - 27 次模型调用、34 次工具调用、4 条工具结果折叠；
  - 运行中发生 2 次计划修订（r0 → r1 回退到 S1，r1 → r2 回退到 S2；锚点未变），状态机切换 3 次、回退 2 次；
  - 测试子 Agent 收到的 `*_input.json` 仅含 `stage_id`、`stage_title`、`acceptance_criteria`、`artifacts`、`environment`；
  - 最终产物：`wc_lite.py`（7433 字节）、`tests/test_wc_lite.py`（15524 字节，35 个 unittest 用例）、`README.md`（8517 字节）；独立复跑 `python -m unittest discover -s tests -v` 为 `Ran 35 tests ... OK`；
  - 运行报告：`runs/20261218-142741-wc-lite-py-gnu-wc/report.md`（报告计时 331.96 秒；包含首轮规划在内 CLI 全程约 443 秒）。
