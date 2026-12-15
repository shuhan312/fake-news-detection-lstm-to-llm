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

## Day 3 · 跨进程 SQLite 记忆

前文的临时库说明仍适用于默认演示。显式加 --persist 后，使用真实 Unix 时间，核查记录留在 data/agent/demo.sqlite3。默认有效期一天，--ttl 只影响新建版本，过期不会删除历史记录。库中包含原文和日志，未加密，.gitignore 已排除该目录。旧版单表文件不会被自动修改或导入。

### 在项目根目录体验

```bash
python -m src.agent.demo --persist --explain "Aster hosted the 2024 Demo Cup."
python -m src.agent.demo --persist --max-searches 0 --explain "Aster hosted the 2024 Demo Cup."
python -m src.agent.demo --history
```

全新库第一次检索并创建版本。第二次即使禁止搜索，也能拿到之前的证据。--history 显示最近十次任务，按最新的排在前面。“新版本 无”代表这一次没有新增版本。默认五场景依然与这个库隔离。

### 代码阅读顺序

1. [demo.py](src/agent/demo.py) 选择临时文件或持久文件。[schema.sql](src/agent/schema.sql) 定义七张表及一个兼容视图。
2. [memory.py](src/agent/memory.py) 的 lookup_all 根据陈述和时间取最新可见版本。EXPLAIN QUERY PLAN 显示当前环境使用 claims(text) 和 memory_versions(claim_id, verified_at) 的唯一索引。未做大规模性能测试。
3. [assessment.py](src/agent/assessment.py) 将合格登记册按城市分组。[orchestrator.py](src/agent/orchestrator.py) 区分复用、首次写入、过期后刷新及无法裁决。
4. record 在同一个事务内保存任务、决策和有关证据。冲突只关联任务，不能用于后续记忆命中。证据按标题和正文去重，版本与证据通过关联表形成多对多关系。history 用 LEFT JOIN 保留无新版本的任务。

### 实测

- python -m pytest -q tests/test_agent*.py --tb=short 在新增数据库测试前通过原有 26 项 Agent 测试。
- python -m pytest -q tests --tb=short 全套 133 项通过，含 [5 项新增测试](tests/test_agent_database.py)。跨进程测试在临时目录启动三个独立解释器，分别验证首次写入、零检索预算命中、查看历史。没有向用户正式库写入测试数据。
- git check-ignore data/agent/demo.sqlite3 命中忽略规则。git diff --check 通过。

局限：只支持模拟登记册、合并空白后的精确匹配。单机串行使用，同一秒的并发首次写入可能触发唯一约束。数据库异常回滚后会向调用方抛出。尚未实现语义检索、冲突主动复查、永久清理和真实新闻证据判断。

## Day 4 · 关键词、语义和混合检索

[retrieval.py](src/agent/retrieval.py) 负责排序和筛选，[assessment.py](src/agent/assessment.py) 用原句与两种受控改写校验城市、年份和肯定句式。[memory.py](src/agent/memory.py) 优先使用同一事实最新可见版本，过期后不回退。日志保留输入句子及候选的接受或拒绝原因。精确命中直接复核证据，未命中时才走选定的候选检索。默认 exact，候选最多 3 个，阈值 0.35。

```bash
conda activate storm312
python -m src.agent.demo --retrieval keyword --explain "Aster hosted the 2024 Demo Cup." "The 2024 Demo Cup was held in Aster." "Aster hosted the 2025 Demo Cup."
python -m pytest -q tests --tb=short
conda activate evidence-retrieval
python -m src.agent.demo --retrieval hybrid --explain "Aster hosted the 2024 Demo Cup." "The 2024 Demo Cup was held in Aster." "Aster hosted the 2025 Demo Cup."
```

storm312 未安装 sentence-transformers，keyword 可运行。semantic 和 hybrid 使用 evidence-retrieval 中的 sentence-transformers 6.1.0 和已缓存的 sentence-transformers/all-MiniLM-L6-v2，CPU 本地推理，384 维。其他环境需同时安装 requirements-agent.txt 和 requirements-semantic.txt 并预先准备本地模型。程序不会自动下载模型。

在仅有 Aster hosted the 2024 Demo Cup. 一条记忆的临时库中，禁止后续登记册搜索，实测结果如下。

| 输入 | TF-IDF | MiniLM | 混合 | 复用结果 |
|---|---:|---:|---:|---|
| The 2024 Demo Cup was held in Aster. | 0.573 | 0.924 | 0.784 | 通过校验 |
| Aster hosted the 2025 Demo Cup. | 0.717 | 0.970 | 0.868 | 年份不同，拒绝 |

以上是合成样本上的相似度。混合权重 0.4 和 0.6 未调优，分数不是准确率。每次非精确检索会重新向量化有效记忆，尚未实现持久化向量索引。已用真实本地模型单独跑通测试案例。pytest 全套 142 项通过，其中 [新增 9 项](tests/test_agent_retrieval.py) 使用固定向量模拟相似度满分，确保高分也无法绕过事实校验。git diff --check 通过。未调用 Claude。

## Day 4 续 · 持久化 MiniLM 向量

本节替代上一节“每次重新向量化有效记忆”的旧实现。运行示例需要本机已有的 MiniLM 权重，固定提交为 1110a243fdf4706b3f48f1d95db1a4f5529b4d41。

```bash
conda activate evidence-retrieval
python -m src.agent.demo --persist --retrieval hybrid --explain "Aster hosted the 2024 Demo Cup."
python -m src.agent.demo --persist --retrieval hybrid --max-searches 0 --explain "The 2024 Demo Cup was held in Aster."
python -m src.agent.demo --rebuild-index
```

第三条是手动维护命令，平常不必运行。只重建当前有效记忆的向量，不删除已过期的历史向量，不改变证据或延长 TTL。若之前用 exact 或 keyword 存过记忆，第一次执行相似检索可能出现“补建”。精确命中时不需要计算相似度。

- [schema.sql](src/agent/schema.sql) 增加 claim_vectors 表，用 claim_id 关联原文。每条 384 维 FP32 向量占 1,536 字节，未计入 SQLite 元数据。
- [vector_index.py](src/agent/vector_index.py) 的 encode 约束维度与长度，save 保存原始字节，matrix 每批最多查 500 个 ID，按候选顺序还原矩阵。模型版本不匹配、记录缺失、字节数或摘要不符时重新编码相关记录。
- [retrieval.py](src/agent/retrieval.py) 先过滤时间与版本，再计算余弦相似度。[orchestrator.py](src/agent/orchestrator.py) 暂存查询向量。[memory.py](src/agent/memory.py) 在新建可信版本的事务中同步保存向量。历史查询日志不会单独成为向量候选。
- 验证使用独立临时库和三个 Python 进程执行上述模块命令，记录真实模型 encode 的输入。第一次写入原句，第二次只编码改写，复用 1 条、补建 0 条、混合分数 0.784、登记册搜索 0 次。第三次重建 1 条，原始向量共 1,536 字节。未改动个人持久库。
- storm312 下执行 python -m pytest -q tests --tb=short，152 项通过。[新增 10 项测试](tests/test_agent_vectors.py) 使用可计数的模拟编码器，覆盖损坏恢复、事务回滚及 501 条合成数据的跨批次排序。git diff --check 通过。

仍用 NumPy 线性扫描，进程启动时会加载模型，混合检索仍重新拟合 TF-IDF。尚无端到端加速或内存节省的实测结论。

## Day 5 · 活跃记忆容量与归档

在 storm312 环境中运行。首条命令使用独立的内存数据库，第二条仅预览本地持久库的归档计划。

```bash
python -m src.agent.forgetting_demo
python -m src.agent.demo --maintain lru --capacity 2
python -m src.agent.demo --maintain hybrid --vector-bytes 3072
```

追加 --apply 会按执行时的库状态重新计算并实际归档。未指定容量或向量预算时只归档过期项。每次维护执行一次，之后新写入仍可增加活跃数量。两种限制同时设置时取更小值。预算只按每条 1536 字节估算活跃 FP32 向量，不限制 SQLite 文件大小。归档不会删除历史向量、正文或日志。

- [schema.sql](src/agent/schema.sql) 新增 memory_hits 和 memory_archives。只有成功复核后才记录复用，改写命中归到实际证据版本，不对升级前的历史命中做猜测。首次写入作为最近访问初始时间，命中数从零开始。
- [forgetting.py](src/agent/forgetting.py) 的 latest 先确定最新版本，再判断是否归档。plan 剔除过期项，按策略排序。maintain 事务内归档并保存原因与统计。新的核查可以建立新版本。同秒归档再核查时受原表唯一约束限制，仅记录本次结果。
- [memory.py](src/agent/memory.py) 的 lookup_version 与 [retrieval.py](src/agent/retrieval.py) 的 active_claims 均排除已归档版本。历史查询遵循归档生效时间。向量重建只读活跃候选。
- LRU 优先最近用过的版本，LFU 优先复用次数多的版本，sources 按不同登记册标题数排序。该数量无法证明来源独立性或质量。hybrid 取近期程度、频率、剩余有效期占比、来源覆盖度的加权和，初始权重 0.3、0.3、0.2、0.2，未经调优。

### 合成案例（无网络、无 LLM）

[forgetting_demo.py](src/agent/forgetting_demo.py) 各组重新创建五条记录并回放同一段访问历史。t=20 时一条已过期，活跃容量限制为两条。固定集合后按 2021、2022、2021、2023、2024、2022、2021、2024 顺序精确查询。命中率为命中次数除以八，未命中不回填。

| 策略 | 保留年份 | 命中 |
|---|---|---|
| LRU | 2022、2024 | 4/8 |
| LFU | 2021、2024 | 5/8 |
| sources | 2024、2023 | 3/8 |
| hybrid | 2024、2021 | 5/8 |

这些结果仅覆盖单一合成序列，不能推断真实任务上的优劣。已运行 python -m pytest -q tests/test_agent_forgetting.py --tb=short，新增十项通过。python -m pytest -q tests --tb=short 共 162 项通过。使用临时文件验证预览和 --apply，未归档个人数据库。git diff --check 通过。

## Day 5 续 · 冲突补查与更正审计

在 storm312 下运行 python -m src.agent.conflict_demo。五组实验各用独立的临时内存库，全部为虚构登记册和模拟公告。未联网，未使用 Claude。

| 场景 | 检索次数（含补查） | 结果 |
|---|---:|---|
| 同一赛事不同年份 | 1 | Supported |
| A 的转载和 B 冲突，无更正公告 | 2 | Insufficient Evidence |
| B 明确更正为 Aster | 2 | Supported |
| A 明确更正为 Beryl | 2 | Refuted |
| 更正尚未发布 | 2 | Insufficient Evidence |

每组随后禁止搜索，复核结果与首轮一致。未解决的冲突只存审计记录，不新增可复用版本。

- [assessment.py](src/agent/assessment.py) 先筛选年份，按已知原始来源与正文去重。
- [state.py](src/agent/state.py)、[planner.py](src/agent/planner.py) 和 [orchestrator.py](src/agent/orchestrator.py) 新增 RECHECK。verify 接收可选 recheck 回调，最多补查一次，与普通检索共用预算。未提供回调时保留之前的不确定结果。默认 demo 不自动补查。
- [conflict.py](src/agent/conflict.py) 中 resolve 核对公告来源、旧原文、发布时间和新原文对应的赛事。更正后仍然存在多个城市时不裁决。
- [schema.sql](src/agent/schema.sql) 和 [memory.py](src/agent/memory.py) 保留原始 conflicts，在 corrections 中关联更正前后证据及发布时间。仅更正后的有效证据关联可复用版本。数据库事务失败则全部回滚。
- python -m pytest -q tests --tb=short 共 174 项通过，[新增 12 项](tests/test_agent_conflict.py)。git diff --check 通过。

限制：登记册与转载关系预先指定，补查使用 [conflict_demo.py](src/agent/conflict_demo.py) 注入的合成公告。尚未验证真实来源身份，也不主动轮询有效记忆的后续更正。不同年份的赛事按不同事件处理，未实现一般时间区间推理。

## Day 6A · 检索器对照实验

已完成 [实验报告](results/retrieval/README.md) 和图表。src/agent/retrieval.py 抽出共用的 score_records，src/evaluation/ 新增带中文注释的基准和绘图代码。使用独立内存 SQLite，不改个人记忆或历史数据。

- evidence-retrieval 环境执行 python -m src.evaluation.retrieval_benchmark。真实本地 MiniLM，固定种子 42，共 1,440 条逐查询结果。对同一批结果另算 10,000 次配对重采样，已把分析加入复跑命令。
- storm312 环境执行 python -m src.evaluation.plot_retrieval，已检查图表。python -m pytest -q tests --tb=short 共 179 项通过，含 5 项评估测试。git diff --check 通过。
- 同页检索的 Hybrid 与 MiniLM 召回率差 5 个百分点，95% 配对区间覆盖零。结果只用于检索器比较，不代表事实核查质量。合成规模测试及指标定义见报告。

## Day 6B · 记忆管理回放实验

[完整方法和结果](results/memory/README.md)。新增 src/evaluation/memory_benchmark.py、plot_memory.py、tests/test_memory_benchmark.py 及 results/memory/。orchestrator.verify 增加 use_memory=False，禁用长期记忆读写但保留日志。memory.record 允许通过复核的更正只用于审计，并重新检查裁决。默认演示逻辑不变。

storm312 下已执行 python -m src.evaluation.memory_benchmark、python -m src.evaluation.plot_memory、python -m pytest -q tests --tb=short。已检查两张图，189 项测试通过。使用独立内存库及合成登记册，未改动个人持久库、未调用 API。变化场景中，TTL 组比 Basic 少 188 次错用，多 186 次模拟检索。只能解释当前合成序列，不能推断真实核查准确率。

## Day 6C-1 · 端侧记忆向量量化

[实验报告与复跑命令](results/quantization/README.md)。本地 MiniLM 编码，比较 FP32、FP16 和逐行 INT8。10,000 条向量由 15.36 MB 降至 3.88 MB，改写查询 P95 从 2.87 ms 升至 6.11 ms。已核对 480 行逐题记录，检查图表，201 项测试通过。实验独立运行，未修改默认 SQLite 存储或模型权重，尚未在手机上测量。
