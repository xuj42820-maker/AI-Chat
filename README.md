# MindRAG · 智能知识助手

基于 RAG（检索增强生成）架构的全领域 AI 知识问答系统，集成 DeepSeek 大模型、FAISS 向量检索、联网搜索，支持多知识库管理与流式输出。

## 核心功能

### RAG 检索增强生成
- **语义检索**：基于 sentence-transformers (`text2vec-base-chinese`) 生成文本向量
- **向量搜索**：FAISS 高效相似度检索，支持多知识库独立索引
- **查询扩展**：同义词替换自动生成多组 query，提高召回率
- **智能融合**：多 query 结果去重排序，Top-K 召回

### 大模型集成
- **DeepSeek API**：OpenAI 兼容接口，支持流式输出（SSE）
- **按需调用**：知识库匹配度高时直接模板回答，匹配度低时调用 LLM
- **自动降级**：LLM 调用失败时自动回退到模板引擎
- **多轮对话**：携带最近 5 轮历史上下文

### 多知识库管理
- 创建 / 删除多个独立知识库
- 支持上传 `.txt` / `.pdf` / `.docx` / `.md` 文件
- 自动解析、分块、向量化、建立索引
- 支持增量更新与索引重建

### 联网搜索
- 集成 DuckDuckGo 搜索引擎
- 本地知识库 + 网络搜索混合回答
- 可一键开关

### 多主题 UI
- 6 套专业主题：默认深色 / ChatGPT / Claude / Perplexity / Terminal / Minimal
- 不同主题包含独立配色、字体、布局、动画风格
- localStorage 持久化，刷新自动恢复

### Markdown 渲染
- 完整 Markdown 支持（标题、列表、表格、引用、代码块）
- 代码语法高亮（highlight.js）
- 一键复制代码
- 流式打字机输出效果

## 技术架构

```
用户输入
  │
  ▼
查询扩展（同义词替换）──→ 多 Query 变体
  │
  ▼
向量检索（sentence-transformers + FAISS）──→ Top-K 相似片段
  │
  ▼
联网搜索（DuckDuckGo，可选）──→ 网络补充结果
  │
  ▼
质量判断 ──→ 匹配度高 → 模板直接回答（不调 LLM，快速省钱）
  │
  └──→ 匹配度低 → 构建 RAG Prompt → DeepSeek LLM 流式生成
  │
  ▼
前端流式渲染（SSE + Markdown）
```

## 项目结构

```
MindRAG/
├── app.py                    # Flask 主应用，API 路由
├── config.py                 # 全局配置（模型、检索参数、LLM 配置）
├── requirements.txt          # Python 依赖
├── .gitignore
├── models/
│   └── embedding.py          # Embedding 模型封装（sentence-transformers 单例）
├── services/
│   ├── retriever.py          # FAISS 向量检索器（多知识库支持）
│   ├── llm_service.py        # LLM 调用 + RAG Prompt 构建 + 模板降级
│   ├── kb_manager.py         # 知识库 CRUD 管理
│   ├── chunk_splitter.py     # 智能文本分块（段落优先 + 字符兜底）
│   ├── file_parser.py        # 多格式文件解析（txt/pdf/docx/md）
│   ├── query_augmentor.py    # 查询扩展（同义词词典）
│   └── web_search.py         # DuckDuckGo 联网搜索
├── templates/
│   └── chat.html             # 单页前端（6 套主题 + 流式渲染）
└── data/                     # 知识库数据目录（运行时自动生成）
    └── default/
        ├── meta.json
        ├── files/
        ├── index.faiss.npy
        └── chunks_meta.pkl
```

## 快速开始

### 环境要求
- Python 3.9+
- pip

### 安装

```bash
git clone https://github.com/xuj42820-maker/AI-Chat.git
cd AI-Chat
pip install -r requirements.txt
```

### 配置

编辑 `config.py`，填入你的 DeepSeek API Key：

```python
LLM_API_KEY = "sk-your-api-key-here"
```

> DeepSeek API 注册地址：https://platform.deepseek.com
> 
> 如果不填 API Key，系统会降级为模板引擎回答（功能正常，只是回答不够智能）

### 运行

```bash
python app.py
```

浏览器打开 http://localhost:5000

## 使用说明

1. **提问**：直接在输入框输入问题，Enter 发送
2. **知识库管理**：点击左下角"知识库管理"，可创建知识库、上传文件
3. **联网搜索**：点击顶栏"联网"开关，开启后会同时搜索网络
4. **切换主题**：点击顶栏"主题"按钮，选择喜欢的风格
5. **停止生成**：AI 回答时点击红色停止按钮可中断生成

## 配置说明

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `EMBEDDING_MODEL` | `shibing624/text2vec-base-chinese` | Embedding 模型 |
| `TOP_K` | 5 | 检索返回的最大结果数 |
| `SIMILARITY_THRESHOLD` | 0.25 | 最低相似度阈值 |
| `CHUNK_SIZE` | 500 | 文本分块大小（字符） |
| `CHUNK_OVERLAP` | 80 | 分块重叠长度 |
| `LLM_MODEL` | `deepseek-chat` | LLM 模型名称 |
| `LLM_MAX_TOKENS` | 2048 | 最大生成长度 |
| `LLM_TEMPERATURE` | 0.7 | 生成温度 |
| `LLM_AUTO_THRESHOLD` | 0.65 | 按需调用阈值（高于此用模板，低于此调 LLM） |

## 技术栈

- **后端**：Flask
- **Embedding**：sentence-transformers (text2vec-base-chinese)
- **向量数据库**：FAISS (faiss-cpu)
- **LLM**：DeepSeek API（OpenAI 兼容）
- **联网搜索**：duckduckgo-search
- **前端**：原生 HTML/CSS/JS + marked.js + highlight.js

## License

MIT
