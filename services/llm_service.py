"""智能回答生成模块：DeepSeek LLM + RAG + 流式输出"""
import re
import json
from openai import OpenAI


# ==================== 查询类型检测（保留） ====================

QUERY_PATTERNS = {
    "concept": [
        r"什么是", r".+是什么", r".+的意思", r".+含义", r"解释一下",
        r".+定义", r"介绍一?[下个]", r"说说.+是啥",
    ],
    "howto": [
        r"怎么", r"如何", r"怎样", r"咋", r"步骤",
        r"教程", r"指南", r"方法", r"流程",
    ],
    "compare": [
        r"区别", r"对比", r"vs", r"和.+有啥不同",
        r"哪个好", r"优劣", r"比较",
    ],
    "reason": [
        r"为什么", r"为啥", r"原因", r"为何",
    ],
    "list": [
        r"有哪些", r"什么.*都有", r"列举", r"包括.*什么",
    ],
}


def detect_query_type(query):
    """检测用户查询类型"""
    for qtype, patterns in QUERY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, query):
                return qtype
    return "general"


# ==================== 多chunk融合（保留） ====================

def fuse_chunks(search_results, web_results=None):
    """融合本地检索结果和网络搜索结果，去重排序"""
    all_chunks = []
    for r in search_results:
        all_chunks.append({
            "content": r["content"],
            "source": r.get("source", "未知"),
            "score": r.get("score", 0),
            "type": "local",
            "page": r.get("page"),
            "file_type": r.get("file_type"),
        })
    if web_results:
        for r in web_results:
            all_chunks.append({
                "content": r["content"],
                "source": r.get("title", "网络搜索"),
                "score": 0.5,
                "type": "web",
                "url": r.get("url"),
            })
    seen = set()
    unique = []
    for chunk in all_chunks:
        key = chunk["content"][:100]
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    unique.sort(key=lambda x: x["score"], reverse=True)
    return unique


# ==================== RAG Prompt 构建 ====================

def build_rag_context(chunks):
    """将检索到的chunks格式化为RAG上下文"""
    if not chunks:
        return ""
    parts = []
    for i, c in enumerate(chunks, 1):
        source = c.get("source", "未知")
        page = c.get("page")
        score = c.get("score", 0)
        ctype = c.get("type", "local")
        label = f"[{i}] 来源: {source}"
        if page:
            label += f" · 第{page}页"
        label += f" (相关度: {score*100:.1f}%)"
        if ctype == "web":
            label = f"[{i}] 来源: 网络搜索 - {source}"
        parts.append(f"{label}\n内容: {c['content']}")
    return "\n\n---\n\n".join(parts)


def build_messages(query, chunks, history=None, system_prompt=None):
    """构建发送给LLM的messages数组"""
    messages = []
    default_prompt = """你是一个专业的AI知识助手。根据提供的参考资料回答用户问题。
要求：
1. 优先使用参考资料中的信息回答
2. 如果参考资料不足，可以用你的知识补充，但要说明
3. 回答要自然、详细、有条理
4. 适当使用Markdown格式（标题、列表、代码块等）让回答更清晰
5. 如果问题不清楚，先理解用户意图再回答
6. 回答要有层次：先给核心答案，再展开细节"""
    messages.append({"role": "system", "content": system_prompt or default_prompt})
    if history:
        for msg in history[-10:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
    rag_context = build_rag_context(chunks)
    if rag_context:
        user_content = f"""参考资料：
{rag_context}

---

用户问题：{query}

请根据参考资料回答用户问题。如果参考资料与问题不太相关，可以用你的知识回答，但请说明。"""
    else:
        user_content = query
    messages.append({"role": "user", "content": user_content})
    return messages


# ==================== LLM 流式调用 ====================

def get_client(config=None):
    """获取OpenAI兼容客户端"""
    if config is None:
        from config import Config
        config = Config()
    return OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
    )


def chat_stream(query, search_results, web_results=None, history=None, config=None):
    """流式生成回答（生成器）"""
    if config is None:
        from config import Config
        config = Config()

    chunks = fuse_chunks(search_results, web_results)
    messages = build_messages(query, chunks, history, config.LLM_SYSTEM_PROMPT)

    sources = []
    for c in chunks:
        s = {"source": c["source"], "score": c["score"], "type": c["type"]}
        if c.get("page"):
            s["page"] = c["page"]
        if c.get("url"):
            s["url"] = c["url"]
        sources.append(s)

    try:
        client = get_client(config)
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield {"type": "delta", "content": chunk.choices[0].delta.content}
        yield {"type": "sources", "sources": sources}
        yield {"type": "done"}
    except Exception as e:
        error_msg = str(e)
        if "auth" in error_msg.lower() or "api_key" in error_msg.lower():
            error_msg = "API Key 无效，请检查 config.py 中的 LLM_API_KEY"
        elif "rate" in error_msg.lower():
            error_msg = "API 调用频率过高，请稍后再试"
        elif "timeout" in error_msg.lower():
            error_msg = "API 请求超时，请检查网络连接"
        yield {"type": "error", "message": f"LLM调用失败: {error_msg}"}


def chat_sync(query, search_results, web_results=None, history=None, config=None):
    """非流式生成回答（降级方案）"""
    if config is None:
        from config import Config
        config = Config()

    chunks = fuse_chunks(search_results, web_results)
    messages = build_messages(query, chunks, history, config.LLM_SYSTEM_PROMPT)

    sources = []
    for c in chunks:
        s = {"source": c["source"], "score": c["score"], "type": c["type"]}
        if c.get("page"):
            s["page"] = c["page"]
        if c.get("url"):
            s["url"] = c["url"]
        sources.append(s)

    try:
        client = get_client(config)
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
        )
        answer = response.choices[0].message.content
        return {"answer": answer, "sources": sources}
    except Exception as e:
        return _fallback_generate(query, chunks, sources)


# ==================== 模板降级方案 ====================

def _fallback_generate(query, chunks, sources):
    """LLM不可用时的模板降级"""
    if not chunks:
        return {
            "answer": "抱歉，知识库中没有找到相关内容。\n\n建议：\n- 换个方式提问\n- 上传相关文档到知识库\n- 开启联网搜索",
            "sources": [],
        }
    contents = [c["content"] for c in chunks]
    answer = contents[0] + "\n\n"
    if len(contents) > 1:
        answer += "---\n\n"
        for content in contents[1:3]:
            answer += content + "\n\n"
    answer += "---\n\n**参考来源：**\n"
    for c in chunks[:3]:
        label = c["source"]
        if c["type"] == "web":
            label = f"[网络] {c['source']}"
        page = f"·第{c['page']}页" if c.get("page") else ""
        answer += f"- {label}{page}\n"
    return {"answer": answer.strip(), "sources": sources}


# ==================== 主入口（兼容旧接口） ====================

def generate(query, search_results, web_results=None):
    """主函数：非流式生成（兼容旧版app.py调用）"""
    try:
        from config import Config
        config = Config()
        if config.LLM_ENABLED:
            return chat_sync(query, search_results, web_results, config=config)
    except Exception:
        pass
    chunks = fuse_chunks(search_results, web_results)
    sources = []
    for c in chunks:
        s = {"source": c["source"], "score": c["score"], "type": c["type"]}
        if c.get("page"):
            s["page"] = c["page"]
        sources.append(s)
    return _fallback_generate(query, chunks, sources)
