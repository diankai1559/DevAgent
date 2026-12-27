# 用 OpenCode 统计其他 Agent 的执行过程与花费

本文说明如何运行另一个 Agent（TUI / `opencode run`）并量化它做了什么、花了多少钱。
OpenCode v2.6.6 的用户可见数据都在 SQLite：

```text
C:\Users\hp\.local\share\opencode\opencode.db
```

它是只读分析即可，不需要改配置、不需要重启 OpenCode。

## 1. 用固定 Session ID 启动另一个 Agent

`opencode run` 支持用 `--session/-s` 指定会话（不存在则创建），方便从头跟踪一次实验：

```powershell
opencode run -s ses_canteen_test_1 `
  --title "食堂需求对比测试" `
  --format json `
  --auto `
  --model opencode/deepseek-v4.1-flash-free `
  (Get-Content -Raw -Encoding UTF8 scripts/canteen_requirement.txt)
```

- `-s ses_canteen_test_1`：固定 session id（可以改成任意 `ses_...` 形式或让 OpenCode 生成后从 `--json` / `opencode session list` 查）。
- `--format json`：stdout 适合脚本采集。
- `--auto`：自动确认工具权限（不希望在无人值守时卡权限就用；敏感目录慎用）。
- 若用 TUI，可先启动一次，再用 `opencode session list --format json` 拿到 session id。

## 2. 用仓库脚本统计过程与费用（推荐）

已提供只读分析脚本：`scripts/opencode_usage.py`。

```powershell
# 当前项目的最近 20 个顶层会话
python scripts/opencode_usage.py --list

# 统计当前目录最新会话（自动包含 subagent 子会话）
python scripts/opencode_usage.py --latest

# 指定 session，并输出完整工具调用时间线（每个工具的时间/状态/耗时/标题）
python scripts/opencode_usage.py --session ses_canteen_test_1 --timeline

# 输出 JSON 文件，便于二次分析/对比不同 Agent
python scripts/opencode_usage.py --session ses_canteen_test_1 --timeline --json --out usage.json
```

脚本同时兼容 OpenCode 的旧版 `session/message/part` 表和新版 `session_v2/session_message/session_part` 表（v2.6.6 用 `opencode run` 新建的会话通常写入 v2 表）。脚本还会按 OpenCode 的消息级 `cost` 与 `tokens` 输出成本分类拆解（`cost_breakdown_usd`：未命中输入 / output / reasoning / cache_read / cache_write；`deepseek/deepseek-flash` 的 OpenCode 单价经 164 条消息精确验证为 `input $0.15/M, output $0.60/M, reasoning $0.60/M, cache_read $0.003/M`）。它会从 OpenCode 的 SQLite 只读读取并汇总：

| 维度 | 字段 |
|---|---|
| 会话树 | root session、`parent_id` 子会话（subagent）、目录、agent、model、起止时间、持续时长 |
| 花费 | `cost_usd`（OpenCode 使用 USD，与 `opencode stats --cost` 一致；不是 DevAgent 的 CNY） |
| Token | `tokens_input / tokens_output / tokens_reasoning / tokens_cache_read / tokens_cache_write` |
| 过程 | user prompt 数、assistant 消息数、工具调用总数、按工具名计数、completed/error 计数、每次错误详情、compaction 次数 |
| 模型 | 每个模型的调用次数与花费（message.data 中按 `providerID/modelID` 聚合） |
| 时间线 | `--timeline` 时输出每条 tool part 的时间、工具名、状态、耗时、命令/路径摘要 |

默认会把 `parent_id` 的整棵子树都纳入（主 Agent + 它派生的 subagent）；只要主会话用 `--no-children`。

## 3. OpenCode 自带命令

```powershell
# 项目/日期维度的官方统计（USD、tokens、steps、tool reliability 等）
opencode stats --days 0 --project . --cost
opencode stats --days 0 --project . --full
opencode stats --days 0 --project . --json --full

# 当前项目会话列表（id/title/updated/directory）
opencode session list --format json --max-count 20

# 导出某个会话的完整轨迹（含消息/part；--sanitize 脱敏）
opencode session export ses_canteen_test_1 --sanitize > trace.json
```

注意 Windows PowerShell 的 `>` 重定向会产生 UTF-16 文件；建议用 `--json --out`（我们的脚本）或用 `cmd /c "opencode stats ... --json > stats.json"`。

## 4. 怎么对比不同 Agent

建议固定：
- 同一个需求文本（例如 `scripts/canteen_requirement.txt`）；
- 同一个项目目录/空工作区；
- 同一个模型与 OpenCode 版本；
- 分别用不同 session id 跑，然后比较：

```powershell
python scripts/opencode_usage.py --session ses_agent_a --json --out a.json
python scripts/opencode_usage.py --session ses_agent_b --json --out b.json
```

对比字段重点：`totals.cost_usd`、`tokens_*`、`prompts`、`tool_calls`、`tool_errors`、`compactions`、`duration_seconds`，以及 `timeline` 中重复读文件/反复跑同一命令的分布。

## 5. 口径说明

- OpenCode `session.cost` / `opencode stats` 单位是 **USD**；开发专用 DevAgent 的 `metrics.json` 是 DeepSeek 官方价折算 **CNY**，两者不要混算。
- OpenCode `session.cost` 与 message 级别 `cost` 求和一致；脚本同时输出 `message_cost_sum_usd` 用于校验。
- 如果父会话派生了 subagent，子会话各自在 `session` 表中有单独行（`parent_id` 指向父会话），脚本默认求和整棵树；父会话行自身可能只含自己的消息花费，不能只看父行。
- 这个脚本只读 `opencode.db`，不修改会话，也不会影响正在运行的 OpenCode 服务。
