# Enterprise RAG Assistant

一个基于 **LangChain + Streamlit + ChromaDB + DeepSeek** 构建的企业级多路由智能问答系统。项目将知识库问答、代码助手和通用对话统一到同一个 Web 界面中，并实现了混合检索、Cross-Encoder 重排、多轮会话记忆、引用校验、资料不足检测、LLM 评估及 Agent 工具调用。

## 1. 项目简介

传统的基础 RAG 系统通常只包含“向量检索 + 大模型生成”，容易出现关键词召回不足、追问丢失上下文、答案缺乏来源以及知识库外问题处理能力有限等问题。

本项目在基础 RAG 之上实现了以下完整链路：

1. 上传 PDF、TXT、Markdown 文档并自动切分、向量化、持久化；
2. 使用 BM25 与向量检索进行混合召回；
3. 使用 Cross-Encoder 对召回结果进行二次重排；
4. 根据会话历史将追问改写为独立问题；
5. 使用 Router 将请求分发到知识问答、代码 Agent 或闲聊 Agent；
6. 对知识库答案执行引用格式约束与引用编号校验；
7. 对低相关检索结果进行资料不足拦截，减少无依据生成；
8. 使用 LLM Judge 评估答案的忠实性与相关性；
9. 通过 Streamlit 展示答案、工具调用过程、引用验证、评估结果和文档来源。

项目压缩包中已包含一个持久化 ChromaDB 知识库，共有 **12 个文本块**，来源于 3 份文档：

- 《当前世界百年变局中的中国担当》：4 个文本块；
- 《为什么选马克思主义》：5 个文本块；
- 《能否跨越修昔底德陷阱》：3 个文本块。

## 2. 核心功能

### 2.1 多格式文档入库

支持在网页侧边栏上传：

- PDF
- TXT
- Markdown

文档通过 `RecursiveCharacterTextSplitter` 进行递归切分：

- `chunk_size = 500`
- `chunk_overlap = 100`

每个文本块记录来源文件名和 `chunk_index`。项目根据“来源 + 文本内容”生成 MD5 标识，用于为文本块创建稳定 ID。

### 2.2 持久化向量知识库

- 向量模型：`BAAI/bge-small-zh-v1.5`
- 向量数据库：ChromaDB
- 默认持久化目录：`./knowledge_db`
- 默认集合名称：`knowledge_base`

应用重启后可以继续读取已有知识库数据，无须每次重新入库。

### 2.3 混合检索

项目使用 LangChain `EnsembleRetriever` 融合两种检索方式：

- **BM25 稀疏检索**：增强关键词、实体和专有名词匹配；
- **向量稠密检索**：增强语义相似内容召回。

当前两路权重均为 `0.5`，每一路先召回 `TOP_K × 3` 个候选结果。

### 2.4 Cross-Encoder 重排

召回结果通过 `BAAI/bge-reranker-base` 进行 Query-Document 相关性打分，并按照得分降序保留最终 `TOP_K` 个文档。

默认：

```text
TOP_K = 5
```

重排得分还用于资料充分性判断：当文档为空，或平均重排得分低于 `0.15` 时，系统直接返回资料不足提示，不调用知识问答生成链。

### 2.5 多轮对话与追问改写

项目使用：

- `InMemoryChatMessageHistory`
- `create_history_aware_retriever`

每个浏览器会话由 UUID 标识，不同 `session_id` 的对话历史相互隔离。对于“它为什么能跨越？”这类依赖上下文的追问，系统会先结合历史消息改写为独立完整问题，再执行检索。

### 2.6 三分支 Router

系统根据用户输入将请求路由到三个分支：

| 分支 | 处理内容 | 实现方式 |
|---|---|---|
| Knowledge | 默认知识库问答 | LCEL RAG Pipeline |
| Code | 代码、报错、Python、Streamlit 等问题 | Tool Calling Agent |
| Chat | 你好、谢谢、你是谁等闲聊 | Tool Calling Agent |

知识库分支的 LCEL 流程为：

```text
retrieve_step
    ↓
rerank_step
    ↓
context_step
    ↓
insufficient_guard_step
    ↓
llm_step
    ↓
citation_step
```

### 2.7 Agent 工具调用

代码 Agent 和闲聊 Agent可以按需调用以下 3 个工具：

1. **`calculate_tool`**  
   执行包含数字、加减乘除、括号、小数、取模和幂运算的简单数学表达式。

2. **`web_search_tool`**  
   通过 DuckDuckGo HTML 页面检索公开互联网信息，返回最多 5 条标题、摘要和链接。

3. **`read_project_file_tool`**  
   读取当前工程目录中的代码或文本文件，支持 `.py`、`.txt`、`.md`、`.json`、`.yaml`、`.yml`；包含路径逃逸检查，并禁止读取 `.env`、SSH 私钥等敏感文件。

网页会将 Agent 的工具名称、工具输入和工具返回结果展示在可折叠面板中。

### 2.8 引用生成与校验

知识问答 Prompt 要求模型只能依据检索资料回答，并使用 `[1]`、`[2]` 格式标注依据。

系统会：

- 将 `【1】` 统一修正为 `[1]`；
- 提取回答中的引用编号；
- 检查是否存在引用；
- 检查引用编号是否超出本次文档列表范围；
- 在页面展示“引用合法”“未检测到引用”或“无效引用编号”。

### 2.9 RAG 自动评估

项目实现了基于 LLM Judge 的两项评估：

- **Faithfulness**：判断答案是否完全基于检索上下文，并给出 0–10 分；
- **Relevancy**：判断答案是否直接回答用户问题，并给出 0–10 分和改进建议。

评估结果显示在网页的折叠区域中，便于调试和演示。

### 2.10 Streamlit 交互界面

页面包含：

- 文档上传与入库；
- 知识库文本块数量统计；
- 当前会话长度统计；
- 多轮聊天记录；
- 清空对话记忆；
- 回答正文；
- Agent 工具调用过程；
- 引用验证结果；
- Faithfulness / Relevancy 评估；
- 来源文件与文本块编号；
- 资料不足警告。

## 3. 技术架构

```mermaid
flowchart TD
    A[用户输入] --> B{Router}

    B -->|Knowledge| C[History-aware Query Rewrite]
    C --> D[BM25 Retriever]
    C --> E[Vector Retriever]
    D --> F[EnsembleRetriever]
    E --> F
    F --> G[Cross-Encoder Rerank]
    G --> H{资料是否充分}
    H -->|否| I[返回资料不足提示]
    H -->|是| J[构建带编号 Context]
    J --> K[DeepSeek 生成答案]
    K --> L[引用格式修正与校验]
    L --> M[Faithfulness / Relevancy 评估]

    B -->|Code| N[Code Tool-Calling Agent]
    B -->|Chat| O[Chat Tool-Calling Agent]
    N --> P[计算 / 联网搜索 / 工程文件读取]
    O --> P

    I --> Q[Streamlit 展示]
    M --> Q
    P --> Q
```

## 4. 技术栈

| 模块 | 技术 |
|---|---|
| Web UI | Streamlit |
| LLM | DeepSeek Chat（OpenAI-compatible API） |
| RAG 编排 | LangChain / LCEL |
| Agent | LangChain Tool Calling Agent / AgentExecutor |
| Embedding | BAAI/bge-small-zh-v1.5 |
| Sparse Retrieval | BM25Retriever / rank-bm25 |
| Hybrid Retrieval | EnsembleRetriever |
| Reranker | BAAI/bge-reranker-base / CrossEncoder |
| Vector DB | ChromaDB |
| 文档解析 | PyPDFLoader / PyPDF |
| 文本切分 | RecursiveCharacterTextSplitter |
| Memory | InMemoryChatMessageHistory |
| Evaluation | LLM-as-a-Judge |
| Web Search | Requests + BeautifulSoup + DuckDuckGo HTML |

## 5. 项目结构

```text
project2/
├── app.py                    # Streamlit Web 入口
├── test.py                   # 基本问答、追问、未知问题、多轮对话测试
├── requirements.txt          # Python 依赖
├── README.md
├── core/
│   ├── __init__.py
│   ├── config.py             # LLM、Embedding、Reranker、Chroma、检索参数
│   ├── loader.py             # PDF/TXT/MD 加载、切分、入库、统计
│   ├── retriever.py          # BM25、向量、混合检索、历史改写、重排
│   ├── chain.py              # Router、LCEL RAG、Agent、统一调用接口
│   ├── memory.py             # 按 session_id 管理会话历史
│   ├── citation.py           # 来源格式化、引用提取和合法性校验
│   ├── evaluator.py          # Faithfulness / Relevancy 评估
│   └── tools.py              # 计算、联网搜索、项目文件读取工具
└── knowledge_db/             # ChromaDB 持久化数据
```

## 6. 环境要求

建议使用：

- Python 3.10 或 3.11
- Windows / macOS / Linux
- 可访问 DeepSeek API
- 首次运行时可访问 Hugging Face，以下载 Embedding 和 Reranker 模型

> `sentence-transformers`、Embedding 与 Cross-Encoder 会依赖 PyTorch。CPU 可以运行，但首次加载和重排速度取决于本机性能；使用 CUDA GPU 可提高速度。

## 7. 安装与运行

### 7.1 克隆或进入项目目录

```bash
cd project2
```

### 7.2 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows CMD：

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

macOS / Linux：

```bash
python3 -m venv venv
source venv/bin/activate
```

### 7.3 安装依赖

```bash
pip install -r requirements.txt
```

### 7.4 配置环境变量

在项目根目录新建 `.env`：

```env
API_KEY=your_deepseek_api_key
BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat

EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
RERANK_MODEL=BAAI/bge-reranker-base

CHROMA_DB_PATH=./knowledge_db
COLLECTION_NAME=knowledge_base
TOP_K=5
```

不要将真实 `.env` 或 API Key 提交到 Git 仓库。

### 7.5 启动网页

```bash
streamlit run app.py
```

浏览器通常会自动打开：

```text
http://localhost:8501
```

## 8. 使用方法

### 知识库问答

工程已包含预置知识库，可以直接提问：

```text
什么是修昔底德陷阱？
```

继续追问：

```text
中国为什么有信心跨越它？
```

系统会结合上一轮对话改写问题并重新检索。

### 上传新文档

1. 在侧边栏选择 PDF、TXT 或 MD 文件；
2. 点击“入库”；
3. 等待页面提示入库文本块数量；
4. 针对新文档内容提问。

### 展示代码 Agent 工具调用

输入：

```text
请读取 core/retriever.py，并说明项目使用了哪些检索方式。
```

该请求包含明确代码语义，会进入 Code 分支；Agent 可调用 `read_project_file_tool`，网页会展示工具调用过程。

## 9. 测试

运行：

```bash
python test.py
```

测试脚本覆盖：

1. 基本知识问答；
2. 依赖历史的连续追问；
3. 知识库外问题与资料不足处理；
4. 连续 10 轮多轮对话稳定性；
5. 来源、引用验证、工具调用信息输出。

测试脚本通过终端打印结果，目前不是基于断言的自动化单元测试，因此仍需人工查看回答质量、引用和路由结果。

## 10. 关键配置

配置位于 `core/config.py`，可通过环境变量覆盖：

| 配置 | 默认值 | 作用 |
|---|---|---|
| `BASE_URL` | `https://api.deepseek.com` | LLM API 地址 |
| `MODEL_NAME` | `deepseek-chat` | 对话模型 |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 向量模型 |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | 重排模型 |
| `CHROMA_DB_PATH` | `./knowledge_db` | 数据库目录 |
| `COLLECTION_NAME` | `knowledge_base` | Chroma 集合名称 |
| `TOP_K` | `5` | 重排后保留文档数量 |
| `CHUNK_SIZE` | `500` | 文本块大小 |
| `CHUNK_OVERLAP` | `100` | 文本块重叠大小 |
| `MAX_CONTEXT_CHARS` | `2500` | 已定义的上下文长度配置 |

## 11. 当前实现边界

- 会话历史保存在进程内存中，应用重启后不会保留；
- Router 使用关键词规则，而非单独的语义分类模型；
- Web Search 依赖 DuckDuckGo HTML 页面结构和当前网络环境；
- LLM Judge 会产生额外 API 调用和费用；
- `read_project_file_tool` 单次最多读取文件前 5000 个字符；
- 当前测试脚本主要用于集成测试和人工检查，尚未配置 CI 与自动断言；
- `MAX_CONTEXT_CHARS` 已在配置中定义，但当前 `context_step` 尚未执行字符截断。

## 12. 可扩展方向

- 将规则 Router 升级为结构化输出或模型路由；
- 将内存历史替换为 Redis、数据库或持久化 Message History；
- 增加文档删除、知识库分区和多租户权限；
- 增加流式输出、异步检索与批量 Embedding；
- 引入 RAGAS 等评估框架和带断言的回归测试集；
- 对引用进行句子级证据一致性验证；
- 为 Web Search 增加正式搜索 API 和结果可信度控制；
- 增加 Docker、日志、监控、鉴权和 CI/CD 配置。

## 13. License

本项目当前未附带开源许可证。如需公开发布，请根据实际用途补充合适的 License。
