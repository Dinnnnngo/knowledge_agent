# Knowledge Agent V3

把采购订单、审批制度和个人文档放在同一个工作台中。可以问「PO-1001 为什么由财务主管审批？」，核对订单金额和制度来源，再由人确认是否提交审批。也可以上传 PDF、TXT、Markdown，按文件范围问答或对比两份方案。

**Python · Streamlit · FastAPI · LangChain · LangGraph · MCP · SQLite · ChromaDB**

[启动](#在新环境复现) · [演示](#五分钟演示) · [架构](#系统架构) · [版本演进](#版本演进) · [示例资料](demo)

> 本项目面向单用户本机演示，采购数据和制度均为虚构。会话之间共享文档库，未实现多用户权限隔离。请勿将服务直接暴露到公网。

## 系统架构

~~~mermaid
flowchart TD
    UI[Streamlit 工作台] -->|HTTP| API[FastAPI]
    API -->|SSE 进度与结果| UI
    API --> Chat[对话调度与会话记忆]
    Chat --> Agent[Agent Loop 与工具选择]
    Agent --> MCP[MCP 只读查单]
    MCP --> DB[(SQLite)]
    Chat --> Policy[企业制度检索]
    Chat --> Graph[LangGraph 文档工作流]
    Agent --> Graph
    Graph --> Search[向量与 BM25 召回 / RRF 融合与重排]
    Search --> Store[(Chroma 与关键词索引)]
    Chat --> Multi[多文档证据提取与对比]
    API --> Approval[人工确认与 LangGraph 审批恢复]
    Approval --> DB
    Chat --> DB
~~~

- **工具边界**　模型提出调用请求，程序校验工具名、参数、预算和重复调用。订单工具只读，审批由独立接口处理。
- **回答依据**　查询复用已发布的索引。引用编号对应本轮候选片段，可展开核对文件及页码。编号校验不能替代事实复核。
- **恢复与并发**　会话与审批写入 SQLite。审批图使用独立检查点，恢复前重新核实订单，业务事务同步更新订单、申请与审计记录。
- **进度展示**　SSE 传输阶段、工具和结果事件。回答校验完成后，前端可选择逐字播放。

## 版本演进

| 阶段 | 核心变化 |
| --- | --- |
| [v1.0](https://github.com/Dinnnnngo/knowledge_agent/tree/v1.0) | 原仓库的早期后端快照，包含文档加载、RAG、四路任务和测试脚本。该提交的 app.py 为空。 |
| V2 | 开发过程中加入工具调用、Agent Loop、多模型适配和评测。保留 app.py 供对照，未单独发布标签。 |
| [v3.0](https://github.com/Dinnnnngo/knowledge_agent/tree/v3.0) | 工作台与服务分离，加入六个工作区、混合检索、跨文档分析、会话持久化、审批恢复及容器部署。 |

## 在新环境复现

推荐 Windows 11 和 Python 3.14.3。在项目根目录打开 PowerShell。自行安装 Python 并确认版本。建库与文档问答需要 Ollama 及下文列出的模型。只体验业务快查和审批可以跳过模型配置。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\run_app.ps1
~~~

## 六个工作区

| 入口 | 操作 | 边界 |
|---|---|---|
| 智能助手 | 自然语言查制度、订单、文档，或跳转到办事大厅 | 常见问候、帮助、独立制度匹配与办理引导在本地完成。选用云模型时仍须勾选许可。 |
| 企业知识库 | 智能问答支持连续追问，制度浏览保留分类与搜索 | 只查星湾、云川共 12 条演示制度。问答按企业、主题、金额筛选原文，调用所选模型并检查引用。浏览无需模型。 |
| 业务查询 | 快速查询保留单号表单，智能查询支持追问与试算 | 表单直查本机 SQLite，聊天通过 MCP 重新查单并匹配审批制度。均为本机只读操作，无需模型。 |
| 我的文档 | 文档管理、问答、单篇总结、任务与风险分析、联合总结、文档对比 | 问答默认全库，可选范围。跨文档分析一次 2 至 4 份。单机共享资料，未按员工隔离。 |
| 办事大厅 | 发起采购申请、人工决定、查看审计与重置演示订单 | 在发起会话中决定，同步更新本机模拟订单。没有真实采购系统写权限。 |
| 执行概览 | 查看最近 100 条对话和文档处理的用量、时间与工具 | 不含手动查询、浏览和人工审批操作。 |

一笔订单联合查制度时仍由 Agent 调用订单与制度工具。独立制度提问若未指定公司，会并列显示已匹配企业的原文。公司制度不会混入个人文档检索。文档问答在向量和关键词检索取前几条之前按上传 ID 限定范围，最终最多返回四个片段，不保证覆盖每篇材料。若旧索引缺少按文件过滤所需信息，请手动更新，不会静默放宽到全库。

## 连续追问

- 企业知识库默认打开智能问答。选“全部企业”，问“星湾采购满一万元谁审批？”接着问“那八千呢？”再问“云川呢？”。前两轮分别对应财务主管和部门经理。云川缺少小额条款，应提示无法确定。指定企业时，跨企业追问需先切换范围。模型引用校验失败时只展示匹配原文，并记录失败状态。
- 业务查询默认打开快速查询。查 PO-1001，点“询问这笔订单”，问“为什么需要财务主管审批？”“如果降低到9000元呢？”“按实际金额谁审批？”。也可以直接进智能查询输入单号。仅支持星湾单笔订单的金额、状态和审批依据。无效单号会中断关联，需重新提供有效单号。试算和跳转不会发起申请。
- 四个聊天入口分别记住当前会话。侧栏切换历史或新建会话只影响当前入口。SQLite 按会话与模式保存记录，界面展示最近八轮。智能助手跟随最近主题。制度记企业、主题和金额，订单记核实过的单号及试算条件。文档追问最多补入起始问题和最近一次追问，切换文件范围、活动索引或模型提供方后不再沿用旧问题。历史回答不作证据。追问识别覆盖常见句式，指代不清时请补充对象。
- 云端许可涵盖相关追问上下文及检索材料。选择本地模型可在本机完成。单机演示的会话分隔不提供用户权限隔离。

## 在本机启动

已有虚拟环境时，在仓库根目录执行以下命令。

~~~powershell
.\run_app.ps1
~~~

打开 [工作台](http://127.0.0.1:8503)，按 Ctrl+C 停止该终端启动的两个服务。端口占用时可加 -ApiPort 8766 -UiPort 8504。只使用本机模型时省略 -UseV2Qwen，并在页面选择本地。已有终端环境变量或 V3 配置时也能选择云端，但发请求前须勾选许可。

- -UseV2Qwen 允许后端只读同级 knowledge_agent_v2 的 .env 中的 DASHSCOPE_API_KEY，不复制密钥。进程变量优先。独立部署时按 .env.example 在当前项目配置 DASHSCOPE_API_KEY（百炼北京）或 ZHIPU_API_KEY。现有 V3 工作台支持 Qwen4、GLM 和本地模型；V2 的百炼旧型号和临时密钥输入仍在旧界面。
- 云端会接收问题、选中文档内容、相关知识片段或工具结果，可能收费。使用授权的虚构数据。不要分享 .env、data、.runtime 或带原文的测试记录。文档上传与检索向量化始终使用本机 Ollama。
- 本地模型默认为 qwen3.5:4b，向量模型为 nomic-embed-text-v2-moe:latest。启动 Ollama 并通过 ollama list 确认。更换向量模型后重新建库。无模型也可体验手动人工审批。
- 这是单用户演示服务。会话和申请存放在 data/workspace.sqlite3，检查点使用单独的 SQLite 文件。索引和原文在 data/chroma_db_app。会话之间共享文档库。没有账户权限隔离，勿开放公网。

## 用 Docker 在本机启动

在仓库根目录执行以下命令。仅使用本地模型时，请确保环境和 .env 中未设置云端密钥。容器通过 host.docker.internal 访问宿主机 Ollama。

~~~powershell
docker compose up -d --build --wait
docker compose ps
~~~

浏览器打开 [工作台](http://127.0.0.1:8503)。关闭服务使用 docker compose stop。数据保存在独立卷中。

### 可选的百炼千问配置

先打开 Docker Desktop 和 Windows 版 Ollama，确认 8503 未被原生工作台占用。在新 PowerShell 终端执行

~~~powershell
.\run_docker.ps1
docker compose ps
~~~

打开 [工作台](http://127.0.0.1:8503)，默认选中百炼 Qwen4-35B-A3B。勾选云端许可后才能发送，可切换本地 Qwen。向量化仍依赖本机 Ollama。首次构建或更新代码用 `.\run_docker.ps1 -Build`。停止用 `docker compose stop`。切换到原生版前请先停止 Docker 工作台，两种启动方式的文档、会话、索引和审批记录各自独立。

脚本优先使用进程 DASHSCOPE_API_KEY，缺失时只提取同级 knowledge_agent_v2 的 .env 中这一项。通过 compose.qwen.yaml 注入容器内的密钥文件，不挂载整份 .env。更换密钥后执行 `.\run_docker.ps1 -RefreshKey`。脚本检查模型是否可选，不自动发起计费请求。基础命令 `docker compose up -d --wait` 会切回普通配置，不加载 V2；仅在启动环境和 V3 .env 都没有云端密钥时才是纯本地模式。

## 五分钟演示

建议用虚构资料，先在本机跑通。

1. 选择本地模型，或选择云端模型并确认发送许可。在智能助手输入“请查 PO-1001 的金额和状态”。展开工具记录核实 12800 元、待审批。再问“这笔订单谁审批？请注明制度文件名”。对照星湾采购审批.txt 的财务主管条款。
2. 进入业务查询，查 PO-1001 后跳转办事大厅，核对单号并发起申请。可在历史会话中找回待审草稿。填写操作人并通过或驳回，回业务查询核实状态变化。PO-1003 是小额样本，PO-1002 已完成。新建会话不会重置订单。
3. 进入我的文档，在侧栏选择 demo 下的两份虚构文件，点击“保存 2 份文件”，再点击“构建索引”或“重建索引”。切到文档问答，问“星桥项目的培训预算是多少？北港 FX-7500-X2 的保修期是多久？”展开引用核对八万元、十八个月及各自来源。再问文档中没有的手机号，检查拒答。
4. 选择星桥试点.md，分别执行总结、任务拆解和风险提取。核对周五提交、未触发的延误通知、未交付的密钥。上传单份上限 10 MiB。PDF 需有文字层。
5. 查看执行概览的耗时、调用次数和工具顺序。切换聊天入口再返回，核实各自的历史和引用。

## 文档管理与跨文档分析

- 进入「我的文档 → 文档管理」。可查看文件大小、上传时间估计值与索引状态，按页浏览正文或片段。已建库时优先读活动版本的真实片段，未建库时显示按现有规则切分的预览。
- 选定文件，展开「移除文档」，勾选确认再提交。新查询会排除它，原件、旧索引与历史回答保留。正在处理的请求不会因此撤销。可在「已移除」中恢复。恢复后仅当活动版本里没有该文件时才需要重新建库。此操作不适用于要求彻底清除数据的场景。
- 上传 [青禾方案甲](demo/compare/青禾方案甲.md) 和 [青禾方案乙](demo/compare/青禾方案乙.txt)，选择「联合总结」或「文档对比」，按顺序选文件，关注“预算和交付日期”。无需向量索引。核对范围与预计请求，生成后展开原文，点击「导出 Markdown」保存正文和实际引用。
- 最多 4 份、合计 16 批。短材料可一次合并，长材料分批选择原文后再合并，候选最多 16 条。校验引用编号、文档覆盖和部分数字及星期，不能代替人工事实核对。材料可能被发送至所选云端，未授权请使用本地模型。

## 审批与重置

订单查询、试算和页面跳转只读。待处理申请在原会话确认后，决定、模拟单状态和审计记录在同一业务事务内提交。操作人手动填写，无身份认证。审计区可按单号查看所有会话的记录。

需要重复演示时，在「办事大厅 → 审批记录与演示重置」选已处理的 PO-1001 或 PO-1003，核对申请编号，勾选后确认重置。操作对本机所有会话生效，恢复为待审批并保留历史申请、审计和检查点。待处理申请不能重置。旧版已处理申请不会自动回写订单，缺失的审批人不会补造。旧库首次确认重置时保留原申请表副本，再解除单号永久唯一约束。

## 长文档分析

在侧栏选好文档和模型后查看字符数、预计批次和调用次数。直接点“文档总结”可省去智能助手判断工具的请求。原有上传也能直接使用，无需重新建库。预览只在本机读取文件。云端分析可能把全部选中文档分批发送，估算不包括选工具、纠错和网络重试，实际用量见执行记录。

| 每批正文预算 | 字符数 | UTF-8 字节数 | 任务句数 |
|---|---:|---:|---:|
| 本地 | 4,500 | 5,600 | 18 |
| 千问4 | 24,000 | 48,000 | 64 |
| GLM | 12,000 | 24,000 | 40 |

任一适用上限触发分批。这些是程序预算，不是精确 Token 计数。单篇最多 120,000 字符，总结和风险提取最多 16 批，任务拆解最多 24 批。超限会提示拆分，仍可对已建库内容提问。总结最多每 3 份笔记合并为一份，任务按原句和条件去重，分段风险每段最多 3 项，逐字检查引用并按风险描述合并。各批最多生成两轮，跨段关系仍可能遗漏。

离线回归运行 `.\.venv\Scripts\python.exe -B -m unittest test_long_document test_v3_ui`。

## 开发入口

- 首页示例只填写输入框，确认后再发送。用户消息在右侧，助手回答在左侧。展开引用可区分实际引用和候选片段，执行记录保留追踪 ID、工具与用量。
- 工作台交互位于 workspace.py，消息和首页展示位于 src/ui/presentation.py，样式和插图位于 src/ui/workspace.css 与 book.svg。升级 Streamlit 后需复核聊天角色、导航、上传框和窄屏布局。

- [API 文档](http://127.0.0.1:8765/docs) 可查看模型和路由。程序调用需带 X-KA-Client: workspace，无跨域页面访问支持。接口头是本机防误用措施，不是身份令牌。
- GET /api/policies 浏览制度。POST /api/policies/search 接收 question 和可选 company，POST /api/orders/lookup 接收 order_id。POST /api/history 允许传 mode 查看当前会话指定工作区的记录。文档问答请求传 document_ids 数组限定已索引文件，省略或空数组表示全库。全文分析沿用 document_id。
- POST /api/sessions/list 以 mode 筛选会话。对话接口增加 policy 和 business 模式，前者可传 company 限定企业，后者可传 order_id 从查询卡片带入单号。两者拒绝个人文档参数。服务端根据已有会话计算记忆，客户端不能提交自定义记忆。
- 本机多轮实测运行 `.\.venv\Scripts\python.exe -B test_dialogue_live.py`，使用临时目录和虚构文档。
- POST /api/documents/plan 接收 document_id 和 provider，返回 chars 以及 summary、task、risk 各自的 parts 和 calls，超限时返回对应的 error。
- GET /api/documents/catalog 列出文件。POST /api/documents/preview 接收 document_id、kind（text 或 chunks）、page。POST /api/documents/archive 接收 document_id、archived 与 confirm。POST /api/documents/multi-plan 接收 document_ids、provider。用 chat 或 chat/stream 的 joint、compare 模式执行合并，传入同一组有序 ID，question 可写分析重点。
- POST /api/approvals/decide 可传 actor。按 order_id 调用 /api/approvals/audit 查看记录，调用 /api/approvals/reset-candidate 获取可重置的 request_id。仅在确认后调用 /api/approvals/reset，传入 thread_id、order_id、request_id、actor 和 confirm=true。
- GET /api/health、/api/documents、/api/sessions、/api/metrics。POST /api/documents 接收 name 与 Base64 content。/api/knowledge/build 接收空对象。/api/chat 和 /api/chat/stream 使用 thread_id、question，可指定 mode 和 document_id。审批使用 /api/approvals、/api/approvals/start、/api/approvals/decide。
- SSE 实时推送阶段、模型调用、工具、重试与最终事件。服务端校验后一次性交付正文，前端默认逐步显示新回答，可在侧栏关闭“逐字显示新回答”。历史记录和错误提示直接展示。展示动画不缩短推理时间，模型端未逐 Token 推送。断开连接不保证同步模型调用取消。指标只统计落库的对话，正常结束不代表答案正确。
- 参阅 [MCP 客户端](src/procurement/client.py)、[服务端](src/procurement/server.py)、[混合检索](src/rag/hybrid.py) 和 [审批图](src/state/approval.py)。
- 仓库仅附虚构演示材料。部分历史诊断脚本依赖自备样例或已有报告，例如 compare_agent.py 需要 reports/agent_pair.json。首次启动无需这些文件。
- 以下离线测试覆盖检索、持久化与 MCP。带 live 的脚本可能调用真实模型。

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest test_v3_rag test_v3_state test_v3_mcp
~~~
