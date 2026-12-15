# 第一步 · 从检索函数到带记忆的离线演示

## 快速运行

在项目根目录执行。当前电脑已验证的环境是 storm312，未修改这个环境的依赖。

```bash
conda activate storm312
python -m src.agent.tools "United States unemployment rate" --top-k 1
python -m src.agent.demo
python -m pytest -q tests/test_agent_step1.py
```

在其他电脑上可以用 Python 3.12 创建独立环境，只安装这一步需要的包。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-agent.txt
```

可选的在线检索命令会把查询词发送给 Wikipedia，沿用原项目的超时、重试和页面缓存。在线接口仅用模拟响应测试，实际网络可用性尚未验证。

```bash
python -m src.agent.tools "United States unemployment rate" --top-k 2 --live
```

## 建议阅读顺序

1. 打开 [tools.py](src/agent/tools.py) 的 search。pages 是本地页面字典，键为标题，值为正文。传入字典会调用原有的 select_passages 做泄漏过滤和 TF-IDF 排序。只有省略字典或传入 None 才调用原有 retrieve。命令行默认从 LIAR 验证集历史快照拼出字典。快照段落已被原流程筛选，不能用来无偏评估检索质量。链接根据标题生成，无法还原历史页面版本。
2. 看 [demo.py](src/agent/demo.py) 的 main 和 [orchestrator.py](src/agent/orchestrator.py) 的 verify。输入是一条英文陈述。action 记录下一步，trace 解释走过的分支。首次读取为空时检索，命中时跳过检索，超时最多再试一次。循环最多五步。这里的超时是故障注入，没有对任意工具强制中断的能力。
3. 看 [assessment.py](src/agent/assessment.py) 的 assess。虚构的 Demo Cup 每年只有一个主办城市。校验只识别限定格式的两个模拟登记册，要求年份一致。不同年份无法裁决，同年不同城市的登记册相互冲突时也无法裁决。真实 Wikipedia 段落不会经过这套模拟规则写入数据库。
4. 看 [memory.py](src/agent/memory.py)。按陈述和模拟秒数保存版本，读取时选查询时刻之前最近的版本。有效期是左闭右开区间。t=0 写入，t=1 复用，t=60 过期并更正，t=120 冲突，t=121 超时。证据随版本保存，每次读取重新判断。各轮重新连接同一临时文件，演示结束后自动清理。需要跨进程保存时可向 setup 和 verify 传入同一固定文件的 SQLite 连接，并使用一致、递增的时间。
5. 看 [回归测试](tests/test_agent_step1.py)。尝试把 CLAIM 中的年份改为 2025，保留登记册年份为 2024，观察为什么相似文本仍会得到证据不足。做完后恢复年份。

## 已执行和验证

使用 /opt/homebrew/Caskroom/miniconda/base/envs/storm312/bin/python 运行上述模块以及以下命令。

- python -m pytest -q tests/test_memorisation.py --tb=short 首次全套运行因缺 LIAR 且网络受限失败一项，随后原项目下载并校验 data/external/liar_dataset.zip，重跑 3 项通过。
- python -m pytest -q tests/test_evidence.py 原有检索测试 10 项通过。
- python -m pytest -q tests --tb=short 共 111 项通过，含新增 9 项。
- 离线查询第一条标题为 List of countries by unemployment rate，相关性 0.485。演示首次与重复的离线检索次数分别为 1 和 0，未调用 LLM。

新增 src/agent/__init__.py、tools.py、memory.py、demo.py、tests/test_agent_step1.py、requirements-agent.txt 和本文档。保留原研究代码和结果。提交前已核对本地副本与 origin/main。

## 未完成

真实开放域证据判定、语义改写复用、多来源独立性验证、有效期内主动发现新冲突、持久化决策日志、阻塞工具强制超时、量化与正式对照实验均待开发。当前命中会跳过检索，可能在有效期内漏掉更正。演示只检验机制，不能据此推断准确率或真实 API 成本变化。

## 第二步 · 分开决策和执行

在 storm312 环境中执行过以下命令。第二条把三条陈述放在同一次运行中，方便观察记忆复用。

```bash
python -m src.agent.demo --explain
python -m src.agent.demo --explain "Aster hosted the 2024 Demo Cup." "Aster hosted the 2024 Demo Cup." "Aster hosted the 2025 Demo Cup."
python -m pytest -q tests/test_agent_step1.py
python -m pytest -q tests --tb=short
```

三次离线检索次数分别为 1、0、1。第三次检索到的登记册只覆盖 2024 年，所以返回证据不足。第一步测试 9 项通过，含第二步新增 7 项的全套测试共 118 项通过。

- [demo.py](src/agent/demo.py) 准备模拟数据，支持逐条传入陈述及 --max-searches。每次启动使用新临时库。
- [state.py](src/agent/state.py) 保存单条任务的状态。items 为 None 代表尚未取得结果，空列表代表检索结束但没有候选段落。
- [planner.py](src/agent/planner.py) 的 decide 只返回动作和理由。先判断有没有证据，再检查是否还有搜索预算。
- [orchestrator.py](src/agent/orchestrator.py) 的 verify 执行动作并更新状态，默认每条最多 5 步、2 次搜索、10 秒。仅在步骤边界及写入前检查时间。
- [assessment.py](src/agent/assessment.py) 保留演示规则。只有明确匹配的模拟登记册可进入记忆。
- [test_agent_step2.py](tests/test_agent_step2.py) 覆盖预算、重试、无候选、错误格式、超时与禁止未校验证据入库。

本轮未接入 LLM、自动拆句或真实新闻核查。终端中的选择由 Python 规则决定，不涉及付费调用。

## 第二步续 · Claude 单轮工具选择（可选）

已运行的离线示例与回归测试

```bash
python -m src.agent.demo --planner mock --explain "Aster hosted the 2024 Demo Cup." "Aster hosted the 2024 Demo Cup." "Who won?"
python -m pytest -q tests --tb=short
```

第一次模拟 search，第二次命中 SQLite 后跳过模型，第三次模拟 stop。Claude 请求 0 次。全套 128 项通过，含 [10 项新测试](tests/test_agent_calling.py)。测试用假 HTTP 响应，未验证真实服务连通性、模型效果或账单。

1. [demo.py](src/agent/demo.py) 默认 rules。mock 在本地构造示例响应。claude 才会联网。
2. [orchestrator.py](src/agent/orchestrator.py) 先查数据库，只有首次需要搜索且尚有检索预算时才进入 [ToolRouter.select](src/agent/planner.py)。检索重试不重复询问模型。
3. [llm_client.py](src/agent/llm_client.py) 用标准库构造 Messages API 请求。只发待检索陈述和命中状态，不传证据正文。模型可以选择 search 或 stop。parse_response 检查工具、参数和年份，只有校验成功才按原陈述检索。错误响应、超时或预算耗尽会停止本条任务，不产生新记忆。
4. 本地 assess 独立裁决，模型没有数据库写入工具。当前范围仍限于虚构赛事，未实现通用证据分析、自动拆句或多轮模型对话。

可选联网示例（未执行，可能产生费用）。需要预先在本机设置 ANTHROPIC_API_KEY，模型可由 ANTHROPIC_MODEL 覆盖。请勿提交密钥。

```bash
python -m src.agent.demo --planner claude --max-api-calls 1 --explain "Aster hosted the 2024 Demo Cup."
```

默认整次运行最多 1 次模型请求，每次输出上限 128 tokens。输入限制为 500 个字符。显示的用量只累计通过校验的响应，不能当作完整账单。时间预算只在步骤边界检查，并将剩余时间传给 HTTP 客户端。接口参考 [Claude 工具定义](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)。
