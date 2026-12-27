# 踩坑记录：DevAgent 上下文工程与真实项目运行（2026-12-22）

> 目的：记录本次全部真实故障、根因、修复位置、回归测试与仍未解决的问题，避免上下文压缩后重复踩坑。
> 相关真实运行：`runs/real_canteen_phased/20261222-021731-web/`（最终 5 阶段首轮全过）。

## 1. 8k 活动上下文导致“压缩失忆 → 反复读文件循环”

**现象**
- run5 写完 9 个文件后连续 1276+ 次工具调用，其中 `read_file` 824+ 次；869 次 `read_file` 只读 6 个文件，88.3% 是精确重复请求。
- 压缩 187 次、有损 11 次；模型每次压缩后从头读同一批文件，不再写文件。

**根因**
- 旧 `stage_summary` 只有“工具调用流水账”（`read_file path=...`），没有已完成文件/缺失交付物/已读索引/下一步。
- 有损压缩关键词包含 `###`，保留了大量空“### 压缩批次 N”标题，120 行截断被空标题占满，摘要卡在 2750 token；有效工具事实被删。
- 8k 阈值在下一轮模型调用前才检查，并行读 4~6 个文件一次涨到 9~15k，实际总请求最大 30.5k，超过 16k+8k=24k 设计上限。

**修复**
- 阈值改 `context_base_tokens=20_000`、`context_cap_tokens=50_000`、`lossy_fixed_tokens=45_000`；阈值 `min(cap, base + summary_len)`。
- 新增**程序侧结构化任务状态**（独立前缀块，位于摘要之后、历史之前，每轮重算）：
  - 已完成文件（workspace 实际存在 + sha/bytes）
  - 缺失交付物（`stage.deliverables` 归一化后 − 实际文件）
  - 程序侧已读文件索引（路径 + 区间 + 次数 + 是否全文件，不随压缩丢失）
  - 下一步（按缺失交付物匹配验收标准）
  - 关键决策/接口约定（规划结构总览 + Python 顶层 AST 符号）
- 新增程序侧 `RunContext.read_index`、`record_file_read`、`find_read_duplicate`、`invalidate_read_index`；`Workspace.file_sha256`。
- `read_file` 拦截：相同/被覆盖范围且 sha 未变时拒绝并返回“已读过，范围 xxx，直接引用摘要，只读新范围”，不返回原文；写文件精确失效该路径；重叠/合并区间也拦截。
- 摘要批次头合并（`压缩批次 1-21（S1｜r0）`），一级有损只压操作事实，二级有损才压任务状态为路径/缺失清单；有损后立即重算 `fixed_tokens` 与 `threshold_after_tokens`。
- 并行工具调用限制 3 个（同时处理 `AIMessage` 与 `ModelResponse`）；超出调用推迟并在下一轮提示模型重发。
- 工具执行前预算预估：`read_file` 行数 × 15 token/行，`run_command` 按输出上限；超过阈值先压缩再执行。
- 连续只读调用 ≥10 加防循环提醒，≥20 触发自动止损。

**文件**
- `devagent/context.py`、`devagent/tools.py`、`devagent/middleware.py`、`devagent/prompts.py`
- 测试：`tests/test_anchoring.py`（结构化任务状态、已读索引、压缩/有损、并行限流、预算预估）、`tests/test_llm.py`、`tests/test_workspace.py`

**真实结果**
- 食堂项目：30 次压缩、0 次有损、重复读 4.49%、拦截 20 次重复读；30/30 次压缩事件均记录完整四字段；固定前缀最大 16,290、摘要最大 7,035 token。

## 2. 有损压缩实现缺陷（run5 的二次问题）

**现象**
- 压缩摘要累积到 ~7.5k token 后触发有损，但每次只变成固定 2750 token；有损间隔从 17 次缩到 12 次。
- 有损后“当前交付物存在”与所有 read 事实被清空，只剩第一批 write_file 和大量空标题。

**根因**
- `_lossy_compress_summary` 关键词包含 `"###"`；每批次标题被保留，120 行硬截断先占满空标题。
- 只按行顺序截断，没有字段优先级；结构性任务状态不在摘要内（后来独立）。
- 旧代码在 lossy 分支没有重算 `fixed_tokens`，日志记录的是有损前的值。

**修复**
- 批次头合并成单行；空批次不产生标题。
- 一级有损：按优先级保留最近 20 条事实 + 重要历史（写入/错误/修复/接口）去重 + 限量早期事实。
- 二级有损：仅当一级后固定前缀仍 >45k，才把任务状态压成路径清单/缺失项/已读索引/下一步（丢 sha 与详细描述）。
- 有损后重算并记录 `fixed_tokens`、`fixed_after_tokens`、`threshold_after_tokens`、`lossy_level`；`context_compressed` 事件同时记录完整 `summary` 与 `task_state` 文本。

**注意**
- 食堂真实运行 30 次压缩、0 次有损（固定前缀远低于 45k），两级有损只有单测覆盖；真实触发 45k 有损仍未观测。

## 3. 规划器不稳定：超时 / 结构化失败 / JSON 截断

**现象**
- 非流式 `with_structured_output(...).invoke` 生成超大需求草案，经常 150s 读超时。
- run6/run7 出现 `RequirementValidationError: 模型未返回结构化输出工具调用`；稳定性测试 run1 三次重试均 `JSONDecodeError: Expecting ',' delimiter (char 30848)`。
- 首次稳定性测试 2/3 成功（160~552s/次）。

**根因**
- 一份 `RequirementDraft` 同时包含锚点 + 全部阶段 + 全部验收标准，模型输出过大，容易超时/截断/JSON 不合法。
- `temperature=0` 时重试可能复现同一坏输出。
- LangChain 流式聚合偶尔丢失 `tool_calls` 视图。

**修复**
- 规划器流式调用并自行聚合 `tool_call_chunks`，原始 chunk 重组 fallback。
- 拆成两步：`AnchorDraft`（锚点+假设+问题）→ `ExecutionPlan`（基于锚点 JSON 生成阶段计划），每步独立重试；重试时温度微调（0.2/0.4/0.6）；错误信息包含 JSON 位置与片段。
- 系统提示要求 `verification` 精炼、避免大段内联脚本。

**结果**
- 拆分后连续 3 次规划：3/3 成功，耗时 68~101s，27~30 条需求，5 阶段，成本 ¥0.091~0.136。

## 4. DeepSeek thinking 模式 `reasoning_content` 400

**现象**
- 主 Agent 第 3 次模型调用返回 400：
  `The reasoning_content in the thinking mode must be passed back to the API.`
- 第 2 次调用 `output_tokens=29040`（大量 thinking tokens），LangChain 适配器没有保留 `reasoning_content`。

**根因**
- DeepSeek 当前默认开启 thinking 模式；带 `tools` 的多轮请求必须把历史 assistant 消息的 `reasoning_content` 原样回传。
- LangChain `ChatOpenAI` 通用适配器不提取 delta 的 `reasoning_content`，`_convert_message_to_dict` 也不序列化该字段。

**修复**
- `devagent/llm.py` 新增 `DeepSeekChatOpenAI(ChatOpenAI)`：
  - `_create_chat_result` 捕获非流式 `choices[0].message.reasoning_content` 到 `AIMessage.additional_kwargs`；
  - `_convert_chunk_to_generation_chunk` 捕获流式 `delta.reasoning_content`（chunk 合并时字符串自动拼接）；
  - `_get_request_payload` 发送前把历史 assistant 消息的 `reasoning_content` 写回请求 payload；
  - `make_llm` 支持 `DEEPSEEK_THINKING=enabled/disabled` 环境变量（不设则保持 API 默认 thinking）。
- 测试：`tests/test_llm.py`。

**遗留问题（重要，未修）**
- `reasoning_content` 存在 `additional_kwargs`，但 `metrics._message_text` 与 `context.estimate_message_tokens` 不计入它；上下文估算/压缩触发看不到这部分 token。
- 食堂运行真实 API 输入峰值 `input_tokens_total=112,062`（S4 seq=1513），而 `context_compressed.before_tokens` 最大仅 42,558；估算口径与实际发送不一致。
- 后续可选修法：把 `additional_kwargs["reasoning_content"]` 计入消息 token 估算与投影；或设置 `DEEPSEEK_THINKING=disabled` / 降低 thinking effort 以控制成本与输入峰值。

## 5. `run_command` 卡死：Windows 子进程继承管道

**现象 A**
- 测试子 Agent 前台执行 `python app.py`，`subprocess.run(shell=True)` 超时后清理卡住；根因是 `subprocess.run` 等待输出管道 EOF，而前台服务进程继承了管道。
**修复 A**
- `Workspace.run_command` 改 `Popen` + 超时 kill：Windows `taskkill /F /T /PID` 进程树清理 + 限时 `communicate` / `process.wait`。

**现象 B（今天真实再次卡住）**
- S2 执行启动服务的 `run_command` 后，事件日志停在 `tool_budget_precheck` 长达 11 分钟；进程树里只剩孤儿 `python server.py` 和 orchestrator；端口 8000 被孤儿占用。
- 复现：`start /b python -c "import time; time.sleep(60)"` 使用旧 Popen+pipe 代码会挂死。
**根因 B**
- 即使 shell/中间进程已退出，孤儿后台子进程仍继承 stdout/stderr 管道写句柄；`communicate()` 等 EOF，超时/清理逻辑在特定路径下仍可能长时间阻塞。
**修复 B**
- `Workspace.run_command` 完全弃用管道，改用 `tempfile.TemporaryFile()` 捕获 stdout/stderr，只 `process.wait(timeout=timeout)`；超时后 `_terminate_process_tree` + `wait(timeout=3)`；读临时文件输出。
- 系统提示新增：临时 Web/常驻服务验证必须在单条命令内用 `Popen` 启动、等待就绪、`finally` terminate/kill；禁止前台阻塞和 `start /b` 留孤儿。
- 回归测试：`tests/test_workspace.py::test_run_command_returns_when_background_child_outlives_shell`。
- 实测：`start /b ... sleep 5` 0.0s 返回 exit=0；直接长命令/子进程持管道 2.1s 返回 timed_out=True。

## 6. 交付物是说明句而不是路径

**现象**
- 小任务 S4 的 deliverable 是“可重复运行的测试入口：`python -m unittest ...` 退出码 0”，旧逻辑把它当缺失文件，下一步提示 `write_file` 一个说明句。

**修复**
- `_deliverable_path` 只把包含 `/`、`\` 或 `.` 且不含空格/冒号/反引号/中文标点的项识别为路径；说明型 deliverable 不进入缺失文件列表。
- run5 场景 6 个缺失路径仍全部正确列出。
- 测试：`tests/test_anchoring.py::test_prose_deliverable_is_not_treated_as_missing_file`。

## 7. 止损、暂停与恢复

**需求**
- 成本 > ¥5、压缩次数 > 50、连续只读调用 ≥20 自动停；停时不要外部 kill，让当前轮结束并保存 `events.jsonl` / `state.json`。
- S1 通过后暂停检查，再恢复 S2 到收口。

**实现**
- `RunContext.check_stop_loss()` 在每个 model-call 边界（middleware 入口与压缩后）检查，抛 `RunStopRequested`；orchestrator 捕获后不 `ctx.fail`，正常写 state/report/events；`events.jsonl` 增加 `stop_loss_triggered` / `run_stopped_by_guard` / `pause_after_stage_triggered`。
- `RunContext.current_cost_cny()` 累计 `cost_offset_cny + MetricsRecorder.total_cost_cny()`；恢复时 cost offset 从 `state.json` `cumulative_cost_cny` 读取，可用 `--cost-offset-cny` 手工校正。
- `--stop-after-stage`、`--resume`、`--max-cost-cny`、`--max-compressions`、`--max-read-only-streak` 参数在 `scripts/run_canteen_e2e.py`。
- `StageMachine.restore_snapshot` + `RunContext.restore_from_state` 支持从 `state.json` 恢复状态机、已完成阶段索引、压缩计数、读索引、计划修订日志。

**已踩的坑**
- 后台命令用工具 `timeout=1800000`（30 分钟）运行时被外层 SIGTERM 终止；由于 `state.json` 只在 finally 写，导致 state 停留在 S1 暂停阶段，而 events 已到 S5。
- 处理：保留 `events.jsonl`，写临时脚本从 `test_verdict` / `stage_transition` / `stage_context_reset` / `context_compressed` 事件重建状态，备份 `state.paused_after_S1.json`，然后从 S5 恢复完成。
- 教训：长任务不要设置过小的外层 shell timeout；后续可考虑在阶段完成/工具轮次定期写 checkpoint（当前未实现）。

## 8. 测试子 Agent / 验收提示

- 测试子 Agent `recursion_limit` 45 → 120 → 脚本默认 260/真实 1000；提示词第 8 条要求 Web 服务测试必须用单条命令内 `Popen` + `finally` 终止，禁止前台阻塞。
- 偶发 `TesterError: 测试子 Agent 未返回结构化验收结论（structured_response 为空）` 属于测试子 Agent 偶发空响应，会消耗一次内部尝试后重试；本次食堂 S1 出现过一次，最终首轮通过。

## 9. 其他操作经验

- PowerShell 中 `$pid` 是只读保留变量，脚本不要用 `$pid` 作为循环变量（用 `$procId`）。
- PowerShell 直接 `python -c "... \" ..."` 引号容易出错，复杂分析脚本放 `C:\Users\hp\AppData\Local\Temp\opencode\*.py` 再执行。
- 解析日志/报告优先用 UTF-8 文件输出 + `read`，不要依赖控制台 GBK 输出中文。
- DeepSeek thinking 模式下 planner/tester/main 共用同一 `DeepSeekChatOpenAI`，如果调整 thinking 开关，要同时观察规划质量、阶段首轮通过率与成本。

## 10. 本次食堂项目最终状态（2026-12-22）

- run_dir：`runs/real_canteen_phased/20261222-021731-web`
- 5 个阶段全部 `passed`，均第 1 次尝试通过（S1–S5）
- 累计成本：¥4.683987（低于 ¥5 预算）
- 压缩 30 次、有损 0 次、并行裁剪 6 次、重复读 4.49%、拦截重复读 20 次
- 30/30 次压缩事件的 `task_state` 均包含：已完成文件 / 缺失交付物 / 已读文件索引 / 下一步
- 运行方式：`python scripts/run_canteen_e2e.py --out runs/real_canteen_phased --stop-after-stage S1`，再 `--resume <run_dir>`
- 全量单测：65 passed

## 11. “有页面”不等于“有前端”：需求/规划/验收漏掉前端质量

**现象**
- 食堂项目能返回 HTML，路由和表单功能正常，但浏览器看起来像裸 HTML：
  - 没有独立 `templates/` 或 `.html` 模板文件，只有 `views.py` 里 Python 字符串拼接的 50KB HTML；
  - `static/style.css` 只有 759 字节，注释写着“基础样式（占位，后续阶段扩展）”，只覆盖 body/table 等十来条规则；
  - 没有 JS 交互文件（`static/app.js` 等）；
  - 5 个阶段仍首轮验收全过（5/5）。

**根因（主要是需求/规划/验收，不全是执行）**
1. 原始需求只要求“浏览器可操作的普通用户端和管理端、页面或接口、2 秒内响应、Chrome/Edge 兼容”，没有明确要求：
   - 独立模板目录/前端文件结构；
   - 完整 CSS 布局与视觉质量；
   - 原生 JS 交互、浏览器端可操作性检查；
   - 页面样式/响应式/交互类验收标准。
2. 规划器把“页面”降级为 `views.py 用户端页面模板` + `static/style.css`，S2 deliverables 没有要求模板文件/JS；S3/S4 也只要求 `views.py` 页面。
3. 执行方按降级计划实现：`style.css` 留占位、HTML 字符串硬拼、无 JS；后续阶段没有扩展样式。
4. 独立测试子 Agent 只能按验收标准检查，标准全是接口/权限/数据/性能，没有“页面样式完整”“独立模板”“浏览器操作/交互”检查，所以没有拦截。

**教训**
- 需求阶段必须把“前端页面”具体化为可验收交付物（模板文件、CSS 覆盖率、JS 交互、页面可操作性/美观要求），否则模型会把“返回 HTML”当作“完成前端”。
- 规划阶段验收标准必须包含 UI/浏览器验证项（可用 Playwright/截图或页面结构/样式断言），不能只测 HTTP 状态码与数据结果。
- 执行子 Agent 完成后，人工抽查应至少打开关键页面看视觉与交互，不能只看 `task_success=True`。
- 若修复：可直接补完整前端（独立 `templates/`、完整 CSS、原生 JS、看板/表单交互），或修改需求/验收标准后让 Agent 重跑对应阶段。

---

## 12. 2026-12-22 晚：注入结构打穿前缀缓存 + 乱注入（重要，推翻前文部分方案）

**背景**
- 用户明确要求：**不要把简短需求每轮注入对话**，不要自作主张加额外注入块。
- 食堂真实运行（`runs/real_canteen_phased/20261222-021731-web`）对比 OpenCode：未命中输入 `2,504,607` vs `99,488`，差距 **25.2x**。

**根因/错误**
1. 需求锚点/稳定 system prompt 本身没坏：`anchor_hash` 全程 398/398 一致，`COMPLETED_INDEX_HEADER`/`STAGE_FOCUS_HEADER` 等固定 system 前缀稳定；OpenCode 对比 99.75% 缓存命中，tester 96.3%，但主 Agent 只有 73.0%。
2. `devagent/middleware.py` 在历史 `messages` 前每轮注入 `task_state`；`render_structured_task_state()` 每轮扫描 workspace 文件、`read_index`、缺失交付物、下一步、结构符号；`read_file`/`write_file`/`run_command` 任何文件状态变化都会改 `task_state`，从该块起整段历史前缀缓存失效。
   - 397 次主调用中 188 次 cache miss，累计重计 **1,329,491 tokens**；单次 miss 最多重计约 29k（如 seq145→149→153）。
   - 核心矛盾：`read_index` 本来用于防重复读，却放在 `task_state` 中，读一次文件就让下一轮缓存失效。
3. 额外注入 `kickoff`（HumanMessage，约 190–203 tokens/次）、`short_stage`（约 223–240 tokens/次）、`reminder`（约 252–269 tokens/次）全部每轮重复注入；`short_stage` 明确违背“不要把简短需求每轮注入”，且三者内容与 `stage` 块重复。
   - 估算仅这三个短块请求体量约 261k tokens；`reminder`/`short_stage` 放在历史后面，还会导致上一轮 assistant 输出无法复用前缀缓存。
4. 自研压缩（20k/50k/45k 阈值、批次摘要、一级/二级有损、`fold_tool_result`、`pre_tool_budget`）复杂且与缓存冲突；用户明确批评“有成熟框架不抄，非要自己做”。

**修复**
- 撤掉 `kickoff` / `short_stage` / `reminder` / `task_state` 注入；`context_prefix_texts()` 只保留 `index` 与 `stage`；模型请求顺序为：
  `system_text（需求锚点+规划总览）→ tools → 已完成阶段索引 → 当前阶段需求 → 完整历史（append-only）`。
- 删除 `render_structured_task_state`、`_structural_symbols_text`、`_task_next_step_line`、`_workspace_file_entries` 等每轮扫描；删除 `read_index` 及重复读拦截（改由 `read_file` 自身支持重读）。
- 阶段切换不再清空/过滤历史（`project_messages` 保留全量历史），由框架摘要维持上下文。
- 删除 `devagent/context.py` 自研 `maybe_compress` / 有损压缩 / `pre_tool_budget` / `note_model_context` 等主链路逻辑；`devagent/context_policy.py` 接入 LangChain 内置 `SummarizationMiddleware`。
- 测试回归：`tests/test_anchoring.py` 改为断言只注入 `index` + `stage`，无 kickoff/short_stage/reminder/task_state/summary；`tests/test_context_policy.py` 覆盖压缩配置与搜索工具。

**教训**
- 缓存友好顺序：**稳定 system + tools + 阶段固定块 → 历史 append-only → 动态块只能放尾部（最好不放）**；绝对不要把会随工具变化的块插在历史前面。
- “程序侧状态”不需要每轮发给模型；`read_index`/交付物状态程序自己用即可。
- 用户说过不要的注入，不要换个名字（short_stage/reminder/kickoff）再加回来。
- 修复前的压缩事件、`task_state`、`read_index`、`context_prefix_texts` 相关旧测试/文档已过时；以新实现为准。

---

## 13. 自研压缩替换与 OpenCode 策略对齐错误

**错误经过**
1. 第一步把压缩换成 LangChain `SummarizationMiddleware` 后，我按框架常见示例配了：
   `trigger=("fraction", 0.8)`、`keep=("messages", 20)`，并对外说“像 OpenCode 一样”。
2. 用户追问后核对 OpenCode v2 官方文档：OpenCode 不是保留最近 20 条消息，而是按 **token 预算** 保留最近约 **15,000 tokens**：
   - `compaction.keep.tokens` 默认 `15000`；
   - `compaction.buffer` 默认 `"15%"`（至少 16k），即约 85% 上下文窗口触发；
   - 压缩后结构：`[summary of older + recent][recent 15k tokens][pending work]`，后续压缩在已有 summary 基础上更新；
   - 官方文档：`https://opencode.ai/v2/docs/compaction`（本地 `opencode v2.6.6`）。

**修复（最终配置）**
- `devagent/context_policy.py`：
  - 默认 `trigger=("fraction", 0.85)`（支持 `DEVAGENT_COMPRESS_TRIGGER_FRACTION` / `DEVAGENT_COMPRESS_TRIGGER_TOKENS` 覆盖）；
  - `keep=("tokens", 15000)`（支持 `DEVAGENT_COMPRESS_KEEP_TOKENS` 覆盖）；
  - `max_input_tokens` 写入 `make_llm` 的 `profile`（默认 1,048,576；`DEEPSEEK_MAX_INPUT_TOKENS` 可覆盖），否则 `SummarizationMiddleware` 的 `fraction` 触发拿不到窗口大小；无 profile 时 fallback 到 tokens=200000。
  - **又一处默认值坑**：LangChain `SummarizationMiddleware` 的 `trim_tokens_to_summarize` 默认是 `4000`，摘要模型只会看到旧消息最后约 4k tokens，前面几十万 token 的记忆在摘要生成前就被截掉；已显式传 `trim_tokens_to_summarize=None`，完整旧对话交给摘要模型。
  - **触发统计口径**：LangChain 默认 `token_counter` 只统计 `state["messages"]`，不含 `system_text`/工具 schema/`index/stage` 阶段块；已在 `build_summarization_middleware` 中给 `token_counter` 加上这些固定开销（`estimate_prompt_overhead_tokens`），同时保持 `_partial_token_counter` 只统计消息，确保 15k 保留预算不包含固定开销。触发阈值现在对齐真实请求总大小。
- 更新 `tests/test_context_policy.py`（断言 `trim_tokens_to_summarize is None`、固定前缀计入触发且不计入 15k 保留预算）、`README.md`、`BASE_SYSTEM_PROMPT` 说明。

**教训**
- 不要把 LangChain 默认参数冒充成 OpenCode 策略；先查官方文档再定参数，并记录来源 URL。
- `SummarizationMiddleware` 的 `keep` 支持 `("messages", N)` / `("tokens", N)` / `("fraction", f)`，不同维度差异巨大；要按产品实际策略选 token 维度。
- 阈值/保留数写入 env 覆盖，便于回归实验。

---

## 14. 缺 grep / read 策略导致工具输出爆炸（已用成熟框架替换）

**历史现象（食堂真实运行）**
- 主 Agent `run_command` 297 次、原始工具结果 266k tokens；其中 **150 次**是 `python -c open(...).read()` 打印/搜索文件（157k raw tokens）——实际是在手工替代 grep/read/grep。
- 89 次 `read_file` 全部发生在写入后经历压缩/阶段重置的场景；因 `read_index` 已读拦截 20 次，模型改走 shell 打印绕过。
- `list_file_structure`/`fold_tool_result`/`read_index` 都是自研工具策略，OpenCode 只有 `read`/`grep`/`edit`/`write`/`shell` 等；OpenCode 对比中工具输出仅约 21.6k tokens。

**修复**
- 通过 `devagent/context_policy.py::build_file_search_middleware` 接入 LangChain 内置 **`FilesystemFileSearchMiddleware`**：
  - 暴露 `grep_search`（正则、`include`、`output_mode=content/files_with_matches/count`）与 `glob_search`；
  - 优先 `rg`，缺失时自动 Python fallback；`DEVAGENT_USE_RIPGREP=0` 可强制 Python。
- `read_file` 改为行范围读取策略：
  - 默认最多 2000 行 / 约 50,000 字符，超出 `truncated=true`；
  - 返回带行号 JSON；
  - 允许重复读取（删除 `read_index`/`find_read_duplicate`/`_already_read_payload`）；
  - 支持 grep 返回的 `/app.py` 虚拟根路径（`Workspace.resolve` 去掉前导 `/` 并保持工作区围栏，`ReadResult.path` 归一化相对路径）。
- 主 Agent 工具收敛为 `read_file` / `write_file` / `run_command` / `request_stage_advance` / `request_plan_revision` + 框架的 `grep_search` / `glob_search`；不再向模型暴露 `list_files` / `list_file_structure` / `fold_tool_result`。
- 更新 `KICKOFF`、system prompt、README：先 `grep_search`/`glob_search` 定位，再 `read_file` 按行阅读；禁止用 `python -c` 打印替代。

**已踩的小坑**
- `FilesystemFileSearchMiddleware` 返回的是虚拟根路径 `/app.py`；原 `Workspace.resolve` 把 `/app.py` 当根路径导致落盘/读取路径不一致；已在 `Workspace.resolve` 对 `"/..."` 去前导 `/`（仍做工作区 containment），并将 `ReadResult.path` 改为相对路径。
- 新测试：`tests/test_context_policy.py` 覆盖 grep/glob、虚拟路径读取、重复读允许。

---

## 15. 当前遗留风险（未解决，后续注意）

1. **摘要调用的成本/指标未纳入 MetricsRecorder**：`SummarizationMiddleware` 内部会直接用同一模型发摘要请求，但不经过 `anchor_middleware.record_call_metrics`，因此 `metrics.json`/`report.json` 的 token/成本可能漏记摘要调用；真实触发框架压缩时需要核对或包一层 callback。另外 `trim_tokens_to_summarize=None` 后摘要请求会发送完整旧对话（接近上下文窗口），单次摘要调用成本会显著高于默认 4k 截断版本，需留意。
2. **`reasoning_content` 仍可能在框架 token 近似计数中被低估**：`DeepSeekChatOpenAI` 把 thinking 放在 `additional_kwargs["reasoning_content"]`，而 LangChain `count_tokens_approximately` / 摘要触发基于消息可见字段；此前自研估算也漏计（见第 4 节），现在改用框架后仍需实测确认，必要时关闭 thinking 或使用自定义 token_counter。
3. **阶段 blocks 仍位于历史前**：`index`/`stage` 阶段内稳定，但阶段切换时会从该点打断缓存一次；阶段切换频次低、可接受，但不要再往历史前放动态块。
4. **自定义 `ctx.fold_tool_result` 方法仍在 context 内部**：主 Agent 已不再暴露该工具、prompt 也不再要求；保留用于旧单元测试/状态兼容，后续可清理。
5. **测试数量变化**：删除自研压缩/已读拦截/折叠旧测试后，当前全量 `53 passed`（新增 `tests/test_context_policy.py` 4 项）。
6. **回归验证（2026-12-22 晚）**：真实 DeepSeek 单阶段小任务端到端成功（¥0.012276，request_stage_advance 首轮通过）；真实模型工具调用验证 `tool_calls=['grep_search','read_file']` 正常；用 fake model 强制触发两次 `SummarizationMiddleware`，输出 `RemoveMessage + HumanMessage(summary1) + recent` / 第二次 `HumanMessage(summary2) + recent`，`trim_tokens_to_summarize=None` 与触发计数固定开销均生效。

---

## 16. 2026-12-22 深夜：摘要调用方式/上下文上限/成本记录/旧代码清理（最终修正）

**用户指出的新问题**
1. LangChain 默认摘要实现会新建一个独立 summary system prompt，把旧消息全部塞进新 prompt 重发——即使 `trim=None` 也会让旧对话失去 prompt cache，等于把几十万 token 重新按未命中计费；正确做法应像 OpenCode：**在当前完整对话末尾追加压缩要求，调用同一个模型（同 system/tools/历史前缀）复用缓存，再把输出摘要拼回上下文**。
2. 上下文上限 1M 太宽，用户要求这次定为 **400k tokens**，避免到 500k 后模型明显变差。
3. 压缩调用的费用没记录到 metrics；用户要求**压缩费用必须记上**。
4. `ctx.fold_tool_result` 等旧代码仍残留，用户要求删掉。

**最终实现**
- `devagent/context_policy.py::CachedSummarizationMiddleware(SummarizationMiddleware)`：
  - `before_model` 仍复用框架的触发/切点/保留/消息重建；触发时调用 `_create_summary`；
  - `_create_summary` 拼出的请求为 `[System(system_text), System(index), System(stage), *当前完整 state.messages, HumanMessage(COMPACTION_INSTRUCTION)]`，tools 与正常请求同序（middleware tools + custom tools），`bind_tools(..., tool_choice="none")` 后调用；**只新增尾部压缩指令**，system/tools/历史前缀直接复用 prompt cache；
  - 输出用默认的 `HumanMessage("Here is a summary of the conversation to date:\n\n<summary>")` 拼回，保留最近约 15k tokens 原文；
  - 摘要调用通过 `ctx.metrics.callback(actor="summarizer", stage_id=...)` 记入 `model_call_metrics`，总成本计入 metrics；`context_compressed` 事件记录 `compression_cost_cny`、`summary_tokens`、`kept_messages`、`mechanism="langchain_summarization_cached_prompt"`；
  - `trim_tokens_to_summarize=None`；`model.bind_tools(...).with_retry(stop_after_attempt=3)` 重试；
  - 触发计数包含 `system_text + tools + index/stage` 固定开销，15k 保留预算只算消息。
- 上下文上限：`make_llm` 默认 `profile.max_input_tokens = 400000`（`DEEPSEEK_MAX_INPUT_TOKENS` 可覆盖）；trigger 85% → 约 340k 触发，实际请求保持在 400k 内。
- 旧代码清理：
  - 删除 `FoldError`、`fold_candidates`、`fold_tool_result`、`project_messages` 折叠投影、`folded_ids`/`fold_log`/`folded_views_count`、`context_base_tokens`/`context_cap_tokens`/`lossy_fixed_tokens`/`lossy_compression_count`；
  - `ToolRecord` 删除 `foldable/folded/folded_content/fold_reason`；`ToolRecord`/`record_tool_result` 调用同步清理；
  - `metrics.py` 删除折叠节省字段/计算与 `folds_count` 参数；`orchestrator.py` 删除折叠日志/报告段；删除 `tests/test_folding.py`；
  - `middleware` 名称从 `program_anchor_and_folding` 改为 `program_anchor_injection`。
- 真实强制压缩验证（2026-12-22）：
  - 触发摘要调用输入 19,357 tokens / 输出 1,154 tokens / 成本 ¥0.023220；
  - `model_call_metrics` 记录 `actor="summarizer"`，`context_compressed` 记录 `compression_cost_cny=0.02322`，两者一致；
  - 压缩后结果结构 `RemoveMessage + HumanMessage(summary) + recent`。
- 测试：`53 passed`。

---

## 17. 2026-12-26：用运行日志定位真正的成本来源（edit 工具 / 场景事实 / tester 效率）

**先做证据，再改设计**（对 `20261222-231849-web` 的 events/trace 统计）
- 工具分布：`write_file` 89、`run_command` 56、`read_file` 7、`request_stage_advance` 6、`request_plan_revision` 1。
- `scripts/_tmp_patch.py` 被 `write_file` 写了 24 次、又被 `run_command` 调用 13 次：**37/159 ≈ 23% 的调用是“用补丁脚本模拟 edit”**，因为当时没有精确替换工具。
- tester 6 次验收共 176 次模型调用 / 182 次工具调用（≈1.03，几乎零并行），其中 120 条命令只有 1 条重复：**“重复执行命令”不是成本来源，“一条断言一次调用 + 自行探索入口”才是**。
- tester 的 56 次 `read_file` 里，`http_probe.py`/`reset_demo.py`/`run.py`/`config.py` 合计约 20 次是“发现运行契约”，`services.py` 6 次是白盒核对不可黑盒验证的约束。

**对应改动**
- `devagent/tools.py` 新增 `edit_file(path, old_string, new_string, replace_all=false)`：唯一子串精确替换，重复命中拒绝并要求更长上下文或 `replace_all`；用 `read_bytes().decode("utf-8")` 读写以保留原始换行；新建文件仍走 `write_file`。系统提示同步要求“改已有文件用 edit_file，不写临时补丁脚本”。
- 场景事实固化：`scripts/canteen_scenario.json`（`runtime_contract` + `facts`）+ 需求文件新增“零、固定验收基线与运行契约”一节。原因是需求本身有内在矛盾：**“10 个菜品、至少 8 个上架” × “菜品列表每页 10 条” → 首页永远只有 8 条**，规划器据此写出“预期 10 条”的验收标准，触发了 ¥0.288 的计划修订。
- `TestPayload` 新增 `baseline_facts`，由程序注入运行契约与固定基线；`Planner` 构造参数与 `revise_plan` 输入也带上同一份事实；`requirement.json` 留痕，`--resume` 时自动复用。
- tester 提示词与用户消息：按契约执行、不再发现启动方式；同一标准的多项检查合并成一条命令；互不依赖的检查并行发起；读产物只用于不可黑盒验证的约束，且必须引用具体片段。
- **没有做**：不给 tester 加跨阶段记忆（会让“独立验收”退化为“增量确认”，且数据上重复率仅 0.8%）；不给 tester 加 `SummarizationMiddleware`（单次验收峰值 102k，触发线 340k，加了永不执行）。
- 测试：`54 passed`。

---

## 18. 2026-12-27：压缩调用“缓存全失效”的真正原因（`tool_choice="none"`）

**现象**：压缩触发正常、无循环，但摘要调用的输入 95k/110k tokens 只有约 5% 命中缓存，两次压缩白花 ¥0.25。首版把原因猜成“前缀是重新拼的”，于是改成复用上一轮真实请求（`ctx.last_request_messages`）——**命中率仍是 5%**，猜错了。

**用真实 API 做对照实验**（同一段 ~8k tokens 对话，连续发 5 次）：

| 请求 | prompt tokens | 命中 |
|---|---:|---:|
| 带工具（默认 auto） | 8,292 | 0 |
| 原样重发 | 8,292 | 8,064（97%） |
| **带工具 + `tool_choice="none"`** | **8,038** | **0** |
| 完全不带工具 | 8,038 | 7,808 |
| 原请求尾部追加一条 user 消息 | 8,295 | 8,064 |

结论：**`tool_choice="none"` 会让 provider 直接丢弃工具 schema**（8,292→8,038），token 序列从工具块开始与主请求分叉，整段前缀缓存失效。尾部追加消息不会破坏前缀（第 5 行仍是 97%）。

**修复**
- 摘要调用改为 `model.bind_tools(tools)`，**不覆盖 `tool_choice`**，与主请求保持同一份工具块；只有模型真的返回 `tool_calls` 且无文本时，才退回 `tool_choice="none"` 重试一次（罕见路径，牺牲缓存保可用性）。
- 摘要指令加“全篇控制在 1500 字以内”（曾出现 10,001 tokens 的摘要）。
- `before_model` 增加触发线下限保护：若 `trigger <= 提示词固定开销 + 保留预算`，压缩后上下文仍超线，会每轮重复压缩（表现像卡死，每次都是全上下文摘要调用）。现在自动抬到 `开销 + 保留 + 20000`，并写 `compression_guard_adjusted` 审计日志。
- `context_compressed` 事件新增 `summary_input_tokens / summary_cached_tokens / summary_uncached_tokens / summary_output_tokens / summary_prefix_source`，压缩是否真复用缓存可事后核验。
- 网络鲁棒性：`make_llm` 的 `max_retries` 从 0 改为默认 2（`DEEPSEEK_MAX_RETRIES` 可覆盖）。此前一次 `OpenAIConnectionError` 直接报废了 25 分钟的运行。

**验证（20261227-002052-web）**：摘要输入 150,059、命中 149,888（**99.89%**）、成本 ¥0.010141；整跑 ¥2.015311、248 次调用、1094.33s、0 次计划修订、5/5 首轮通过。

- 测试：`55 passed`。

---

## 19. 2026-12-27 凌晨：食堂任务四跑 + SVG 任务的问题总览（含待办）

### 19.1 四跑走势（同一食堂需求，同一模型，统一计价）

| 指标 | 跑1 12-22 | 跑2 12-26 | 跑3 12-26 | 跑4 12-27 | OpenCode |
|---|---:|---:|---:|---:|---:|
| 成本 ¥ | 3.8957 | 3.2827 | 2.4081 | **2.0153** | 2.1974 |
| 模型调用 | 325 | 285 | 266 | 248 | 164 |
| 未命中输入 | 1,420,565 | 1,106,997 | 889,848 | **556,444** | 99,488 |
| 峰值上下文 | 297,518 | 236,367 | 148,372 | 150,059 | — |
| 压缩次数 | 0 | 0 | 2 | 1 | 0 |
| 计划修订 | 1 | 1 | 0 | 0 | — |
| 耗时 s | 2006.55 | 2056.57 | 1380.72 | **1094.33** | 1434.58 |
| 交付物测试数 | 82 | 59 | 227 | 32 | — |

跑 2/3/4 的需求文本已加“零、固定验收基线与运行契约”，与跑 1 不是严格同输入，对外引用需注明。

### 19.2 今晚修掉的问题（按影响排序）

1. **缺 `edit_file`**：跑 1 里 `scripts/_tmp_patch.py` 被 write 24 次、被 run 13 次，37/159 ≈ 23% 的调用是“用补丁脚本模拟改文件”。新增 `edit_file`（唯一子串精确替换，重复命中拒绝，按字节读写保留换行）后该代偿循环消失。
2. **规划器数值歧义**：需求自身矛盾（10 个菜品、8 个上架 × 每页 10 条 → 首页只能是 8 条），规划器写出“预期 10 条”的验收标准，触发 ¥0.288 计划修订。固化场景事实（`scripts/canteen_scenario.json` + 需求文件“验收基线”小节）并注入 Planner/TestPayload 后，跑 3/4 计划修订为 0。
3. **Tester 效率**：跑 1 是 176 次调用 / 6 次验收（≈29/次），182 次工具调用里命令只有 1 条重复 —— 贵在“一条断言一次调用 + 自行探索入口”，不是重复命令。改用契约注入 + 合并命令 + 并行 + evidence 限长后，跑 3 为 13.4 次/阶段，跑 4 为 17 次/阶段。
4. **压缩缓存全失效**：摘要调用覆盖了 `tool_choice="none"`，provider 丢弃工具 schema，token 序列分叉，命中率只有 5%，两次压缩白花 ¥0.25。真实 API 对照实验确认后改为“与主请求同一份工具、不覆盖 tool_choice”，跑 4 命中 **99.89%**，单次 ¥0.010141。
5. **触发线过低会每轮重复压缩**：若 `trigger <= 固定开销 + 保留预算`，压缩后仍超线，表现为“卡死”。新增 `_enforce_trigger_headroom` 自动抬高到 `开销 + 保留 + 20000` 并写 `compression_guard_adjusted` 日志。
6. **`max_retries=0`**：一次 `OpenAIConnectionError` 直接报废 25 分钟运行。改为默认 2（`DEEPSEEK_MAX_RETRIES` 可覆盖）。
7. **沙箱审计误报**：命令里出现 `/dishes?page=`、`/dev/null` 会被判成写 `C:\dev\null` 或受限路径，后台任务显示 failed，实际退出码 0、报告完整。排查时先看日志尾部再判断是否真失败。

### 19.3 还没解决的

- **交付质量波动大**：四次分别是 82 / 59 / 227 / 32 条测试，全部通过验收 —— 验收标准缺少“测试规模/覆盖面下限”，导致同一需求下产物质量不可预期。**已处理**：场景事实与需求文本都加了“用例 ≥ 40 条 + 覆盖 5 类场景 + 基于临时库可重复运行”，并加 `tests/test_scenario_facts.py` 防止两份文本漂移；效果待下一跑验证。
- **未命中输入仍是 OpenCode 的 5.6×**：主要来自 Tester 的 verdict 结构化输出与 Planner 的长 JSON，不是上下文管理问题。
- **每个配置只有 1 个样本**（n=1），对外引用需要标注。
- **仓库未提交**（14+ 文件改动未 commit）、无 CI、无 ADR。

### 19.4 SVG 任务实测（20261227-005216-svg-animatetransform）

- 需求：循环动画 SVG，鹈鹕骑自行车，轮子转、踏板转、腿正确踩踏板，无限循环、不许 JS、只用 `animateTransform`。
- 结果：4/4 阶段通过（S4 第二次通过），98 次调用、¥0.776092、378.02s、压缩 0 次、缓存 90.69%、峰值 65,108。
- 独立核验：无 `script`/事件属性/`<style>`/外链；11 条 `animateTransform` 全 `indefinite` 且无 `begin` 偏移；车轮 0.6s 与传动 1.2s 严格 2:1；腿部 25 帧 IK、`values` 与 `keyTimes` 数量一致、首末值相同；身体起伏 5 帧首末相同；10,581 字节。
- 人工评分（元素/场景/逻辑 各 10 分）：**逻辑满分**；元素与场景未满分 —— 只画了鹈鹕和自行车，背景全空。原因是提示词与验收标准都只约束“有什么、动得对不对”，没有约束构图、环境、配色与留白。

### 19.5 待办（用户明确要求记录，暂不实现）

**把美术/场景要求加进规划期**：在需求锚点层面要求“视觉规格”（画布比例、背景与环境元素、配色、留白、风格倾向），并让阶段验收包含“视觉完整性”标准。否则 Agent 永远只交付“主体 + 空白背景”。注意这属于新增能力，不是修 bug；实现时要避免把主观审美写成不可验证的空话，应转成可检查的客观条目（例如“背景至少包含 2 类环境元素且覆盖 ≥60% 画布”“主色不超过 4 种”）。



