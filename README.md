# DevAgent MVP：开发专用单 Agent

用 LangChain 实现的“开发专用单 Agent”最小可行系统：**程序负责编排、阶段、状态机、锚点与验收；单 Agent 负责在工具里真实开发**。多 Agent 的职责被内化为“程序化编排 + 单 Agent 执行 + 隔离的测试子 Agent”，避免 Agent 间传话造成需求失真。

- 语言 / 运行环境：Python 3.12、Windows 11（命令提示符 `cmd`）
- 模型：DeepSeek `deepseek-flash`（默认；通过 `ChatOpenAI` 兼容接口调用，`DEEPSEEK_API_KEY` 从环境变量读取）
- 实测范围：24 个单元测试通过；内置 `wc_lite.py` 完整演示成功（见文末「实测结果」）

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
```

可选参数：`--model`（默认读取 `DEVAGENT_MODEL` 或 `deepseek-flash`）、`--out`（默认 `runs`）、`--max-attempts`（每阶段验收尝试上限，默认 6）、`--max-plan-revisions`（计划修订上限，默认 3）、`--max-continuations`（主 Agent 提前停止后的续跑上限，默认 3）、`--recursion-limit`（单次 Agent 运行的 LangGraph 递归上限，默认 160）。

环境变量：`DEEPSEEK_API_KEY`（必填）、`DEEPSEEK_BASE_URL`（默认 `https://api.deepseek.com`）、`DEVAGENT_MODEL`。

## 运行流程

1. **需求草案**：`Planner` 一次结构化输出 `RequirementDraft`（包含 `RequirementAnchor` + `ExecutionPlan`）；程序再做校验（ID 唯一、覆盖全部 R、阶段与验收标准数量限制）。人工或 `--yes` 确认后，锚点序列化为 canonical JSON 并计算 SHA-256，写入 `requirement.json`，随后任何代码路径都不会修改它。
2. **初始化运行目录**：`runs/<timestamp>-<slug>/` 下建立 `workspace/`、`tests/`、`events.jsonl`，主 Agent 只有一个 `create_agent` 实例，工具闭包捕获程序态 `RunContext`。
3. **双份注入 + 提醒**：`middleware.py` 每次模型调用前重写 system prompt 和消息副本：
   - 稳定前缀 = 基础提示 + 完整需求锚点（含 SHA-256）+ 规划总览（结构/验收总览与阶段顺序）；
   - 其后是当前阶段焦点（目标、任务、交付物、当前阶段验收标准）；
   - 消息末尾临时附加最新提醒（阶段、目标、关键约束、计划修订号），不写回历史。
4. **单 Agent 执行**：主 Agent 用 7 个工具真实读写文件、运行命令、折叠旧结果、请求推进或请求计划修订。
5. **独立验收**：`request_stage_advance` 只触发程序调用 `Tester`。测试子 Agent 使用全新的 `create_agent`，输入只有 `TestPayload`（阶段标准 + 程序生成的产物清单 + 环境说明），只看得到只读沙箱工具（`list_files` / `read_file` / `run_command`）；它看不到开发对话、自述或推理。返回结构化 `StageTestVerdict`。
6. **程序裁决**：`reconcile_verdict` 校验 `stage_id`、每条标准恰好一条结果、证据非空，并重新计算 `passed`；只有全部通过才由 `StageMachine` 推进。失败则把结构化证据返回给主 Agent 继续修复；达到尝试上限可选择修订计划。
7. **计划修订（可回退）**：`request_plan_revision(reason, target_stage_id)` → 程序校验「当前或更早阶段」→ `Planner.revise_plan` 只重写 `ExecutionPlan` → 重新 `validate_plan` → 状态机回退到目标阶段并保留已通过前缀；锚点哈希不变，计划修订号 +1。规划器失败或新计划非法时状态机保持原样。
8. **上下文折叠**：`fold_tool_result(target_tool_call_id, reason)` 把原始结果留存在 `events.jsonl`，生成一行结构化折叠摘要（写操作必须使用程序生成的事实摘要）；中间件仅在投影给模型的消息副本中替换旧 `ToolMessage`，历史记录不删改。控制面结果不可折叠。
9. **完成**：状态机 `completed` 后中间件清空工具，只让模型输出最终摘要；程序写出最终报告。

## 六项机制与代码位置

| 机制 | 实现位置 | 关键点 |
|---|---|---|
| 需求确认与不可变锚定 | `devagent/models.py`、`devagent/state_machine.py`、`devagent/planner.py` | `anchor_hash` 以 canonical JSON 计算；`requirement.json` 冻结锚点；`validate_plan` 强制每个 R 被验收标准覆盖 |
| 阶段划分 | `devagent/models.py`、`devagent/state_machine.py`、`devagent/context.py` | 1~5 个 `StageSpec`；`StageMachine` 掌握进度、尝试次数与通过前缀 |
| 双份注入 + 提醒 | `devagent/prompts.py`、`devagent/middleware.py`、`devagent/context.py` | 稳定前缀（锚点 + 总览）与阶段焦点分开；末尾临时提醒；完成态移除工具 |
| 单 Agent 执行 + 工具 | `devagent/tools.py`、`devagent/orchestrator.py`、`devagent/workspace.py` | `create_agent` 单实例；工具仅返回 JSON 字符串；`Workspace` 做路径与命令封装 |
| 隔离测试子 Agent | `devagent/subagent.py`、`devagent/models.py` | `TestPayload` 仅含标准/产物清单/环境；独立 `create_agent` + 只读工具；结构化 `StageTestVerdict`；程序重算 `passed` |
| 验收前置 + 状态机切换 | `devagent/tools.py`、`devagent/context.py`、`devagent/state_machine.py` | 只有 `request_stage_advance` 触发验收；只有程序裁决通过后 `submit_verdict` 才推进 |
| 验收标准前置 | `devagent/prompts.py`、`devagent/state_machine.py` | 草案即要求每条标准给出可执行 `verification` 与所覆盖 `requirement_ids` |
| 上下文折叠 | `devagent/context.py`、`devagent/middleware.py`、`devagent/tools.py` | 原始结果落日志；投影时覆盖；写操作保留程序事实摘要 |
| 规划期总览与可回退修订 | `devagent/planner.py`、`devagent/context.py`、`devagent/orchestrator.py` | `ExecutionPlan.structural_overview/acceptance_overview` 注入；仅能回退当前或更早阶段；记录修订日志与回滚次数 |

## 运行产物

`runs/<run_id>/` 包含：

- `requirement.json`：用户原始请求、确认的需求锚点（含 SHA-256）、初始执行计划、前提假设与开放问题。
- `state.json`：最终状态机快照（阶段记录、最后裁决、修订记录、折叠记录、产物清单）。
- `events.jsonl`：完整运行日志（`model_call_injected`、工具原始结果、测试验收、计划修订、折叠、最终状态）。
- `report.json` / `report.md`：结构化与人类可读报告（锚点、阶段结论、折叠、修订、产物、最终摘要）。
- `tests/`：每次独立验收的输入、工具轨迹与结构化结论（`S{n}_attempt{m}_input.json`、`*_trace_*.json`、`*_verdict.json`）。
- `workspace/`：Agent 实际产出的工作区。

报告字段示例：`success`、`anchor_sha256`、`plan.revision`、`plan_revisions`、`folds`、`machine.transition_count`、`machine.rollback_count`、`artifacts`、`model_call_count`。

## 测试

```powershell
python -m pytest -q
```

当前测试覆盖：

- `tests/test_state_machine.py`：锚点/计划校验、裁决重算、推进/失败/封顶/回滚；
- `tests/test_folding.py`：只读与写操作折叠、控制面拒绝、原因缺失拒绝、原始日志保留；
- `tests/test_anchoring.py`：完整锚点/总览/阶段焦点注入、中间件末尾提醒与副本投影、阶段切换与修订后稳定前缀/ha哈希不变；
- `tests/test_plan_revision.py`：当前/更早阶段回退、非法目标拒绝、上限、规划器失败不改状态、非法新计划拒绝；
- `tests/test_subagent_isolation.py`：`TestPayload` 字段白名单、不泄露对话/凭证、只暴露只读工具与命令工具；
- `tests/test_workspace.py`：路径越界拒绝、命令环境净化（不泄露 `DEEPSEEK_API_KEY` 等，保留 `SystemDrive`）、清单忽略缓存。

## 安全边界与已知限制

- **不是操作系统级沙箱**：`Workspace.resolve` 约束文件工具只能访问工作区内相对路径；`run_command` 的工作目录固定在工作区、环境变量使用白名单（清除 API Key 等凭证，保留 Windows 必需的 `SystemRoot`/`SystemDrive` 等），但 shell 进程本身仍拥有当前用户的文件系统与网络权限，且提示词要求禁止联网只属于策略约束。生产环境应将工作区放入容器/低权限账户，并在网络层做隔离。
- 折叠是模型上下文管理机制，不删除原始事件日志。
- 验收标准的可执行性与期望值质量取决于规划模型输出；本项目通过独立测试子 Agent 失败证据 + `request_plan_revision` 来修正标准侧缺陷，并记录修订历史。
- 主模型与测试子 Agent 共用配置的 LLM 客户端；测试子 Agent 通过独立输入、独立 Agent 实例、只读工具与程序重算实现隔离，而不是通过不同模型实现隔离。
- 当前为顺序执行单任务 MVP，无并行阶段、断点续跑与多用户隔离。
- 模型生成计划较长时单次调用可能较慢（默认请求超时 150 秒，规划器最多重试 3 次）。`deepseek-flash` 可能偶尔在工具输出后未产出结构化结论，测试子 Agent 内置 2 次尝试。

## 实测结果（2026-12-18）

- 单元测试：`python -m pytest -q` → 24 passed。
- 微型闭环（2 阶段、2 条标准，真实 DeepSeek）：成功，验收通过，最终摘要完整。
- 完整内置演示：`python -m devagent demo --out runs` → `success=True`，run id `20261218-142741-wc-lite-py-gnu-wc`：
  - 3 个阶段全部通过独立验收（S1 3 条、S2 4 条、S3 4 条验收标准；均第 1 次验收通过，其中 S1 测试子 Agent 第 1 次内部尝试未产出结构结论，第 2 次成功）；
  - 需求锚点 SHA-256 `368b2e39a4d55a4d…` 在 `requirement.json`、`state.json`、`report.json` 与全部 27 次 `model_call_injected` 日志中一致；
  - 27 次模型调用、34 次工具调用、4 条工具结果折叠；
  - 运行中发生 2 次计划修订（r0 → r1 回退到 S1，r1 → r2 回退到 S2；锚点未变），状态机切换 3 次、回退 2 次；
  - 测试子 Agent 收到的 `*_input.json` 仅含 `stage_id`、`stage_title`、`acceptance_criteria`、`artifacts`、`environment`；
  - 最终产物：`wc_lite.py`（7433 字节）、`tests/test_wc_lite.py`（15524 字节，35 个 unittest 用例）、`README.md`（8517 字节）；独立复跑 `python -m unittest discover -s tests -v` 为 `Ran 35 tests ... OK`；
  - 运行报告：`runs/20261218-142741-wc-lite-py-gnu-wc/report.md`（报告计时 331.96 秒；包含首轮规划在内 CLI 全程约 443 秒）。
