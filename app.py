import os
import json
from flask import Flask, render_template, request, jsonify, Response
from config import Config
from services.retriever import Retriever
from services.kb_manager import KBManager
from services import llm_service
from services.query_augmentor import augment_query
from services.web_search import search_web, format_web_results

app = Flask(__name__)
config = Config()
retriever = Retriever(config)
kb_manager = KBManager(config)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()
    kb_id = data.get("kb_id", "default")
    web_search = data.get("web_search", False)

    if not user_message:
        return jsonify({"answer": "请输入你的问题", "sources": []})

    # Step 1: 查询扩展
    queries = augment_query(user_message) if config.AUGMENTATION_ENABLED else [user_message]

    # Step 2: 多query检索，合并结果
    all_results = []
    seen_ids = set()
    for q in queries:
        results = retriever.search(kb_id, q)
        for r in results:
            cid = r.get("chunk_id", r["content"][:50])
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_results.append(r)

    # 按分数排序
    all_results.sort(key=lambda x: x["score"], reverse=True)
    all_results = all_results[:config.TOP_K]

    # Step 3: 联网搜索（可选）
    web_results = []
    if web_search and config.WEB_SEARCH_ENABLED:
        web_results = search_web(user_message, config.WEB_SEARCH_MAX_RESULTS)

    # Step 4: 判断是否需要调用LLM
    best_score = all_results[0]["score"] if all_results else 0
    use_llm = best_score < config.LLM_AUTO_THRESHOLD or bool(web_results)

    if use_llm and config.LLM_ENABLED:
        # 调用DeepSeek LLM
        response = llm_service.chat_sync(user_message, all_results, web_results, config=config)
    else:
        # 知识库匹配度高，用模板直接回答（不调LLM，省钱快速）
        response = llm_service._fallback_generate(
            user_message,
            llm_service.fuse_chunks(all_results, web_results),
            [{"source": r.get("source",""), "score": r.get("score",0), "type": "local", "page": r.get("page")} for r in all_results]
        )
        response["answer"] = f"📚 *（知识库直接匹配 · 匹配度 {best_score*100:.0f}%）*\n\n" + response["answer"]

    response["kb_id"] = kb_id
    return jsonify(response)


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """流式聊天端点（SSE）"""
    data = request.get_json()
    user_message = data.get("message", "").strip()
    kb_id = data.get("kb_id", "default")
    web_search = data.get("web_search", False)
    history = data.get("history", [])

    if not user_message:
        return jsonify({"error": "请输入你的问题"}), 400

    # Step 1: 查询扩展
    queries = augment_query(user_message) if config.AUGMENTATION_ENABLED else [user_message]

    # Step 2: 多query检索，合并结果
    all_results = []
    seen_ids = set()
    for q in queries:
        results = retriever.search(kb_id, q)
        for r in results:
            cid = r.get("chunk_id", r["content"][:50])
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_results.append(r)
    all_results.sort(key=lambda x: x["score"], reverse=True)
    all_results = all_results[:config.TOP_K]

    # Step 3: 联网搜索（可选）
    web_results = []
    if web_search and config.WEB_SEARCH_ENABLED:
        web_results = search_web(user_message, config.WEB_SEARCH_MAX_RESULTS)

    # Step 4: 判断是否需要调用LLM
    best_score = all_results[0]["score"] if all_results else 0
    use_llm = best_score < config.LLM_AUTO_THRESHOLD or bool(web_results)

    # Step 5: 生成回答
    def generate():
        try:
            if use_llm and config.LLM_ENABLED:
                # 调用DeepSeek LLM流式生成
                got_error = False
                for event in llm_service.chat_stream(
                    user_message, all_results, web_results, history, config
                ):
                    if event["type"] == "error":
                        # LLM失败，降级到模板
                        got_error = True
                        yield f"event: delta\ndata: {json.dumps({'type': 'delta', 'content': '⚠️ LLM调用失败，已降级为知识库模板回答\n\n'}, ensure_ascii=False)}\n\n"
                        break
                    yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                if got_error:
                    # 降级：用模板生成
                    _emit_fallback(yield, user_message, all_results, web_results, best_score)
            else:
                # 知识库匹配度高，用模板直接回答（不调LLM）
                _emit_fallback(yield, user_message, all_results, web_results, best_score)
        except Exception as e:
            # 全部失败，用模板兜底
            try:
                _emit_fallback(yield, user_message, all_results, web_results, best_score)
            except Exception:
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    def _emit_fallback(emit, query, results, web_results, best_score):
        fused = llm_service.fuse_chunks(results, web_results)
        sources = []
        for c in fused:
            s = {"source": c["source"], "score": c["score"], "type": c["type"]}
            if c.get("page"): s["page"] = c["page"]
            if c.get("url"): s["url"] = c["url"]
            sources.append(s)
        fallback = llm_service._fallback_generate(query, fused, sources)
        tag = f"📚 *（知识库直接匹配 · 匹配度 {best_score*100:.0f}%）*\n\n" if best_score >= config.LLM_AUTO_THRESHOLD else ""
        answer = tag + fallback["answer"]
        emit(f"event: delta\ndata: {json.dumps({'type': 'delta', 'content': answer}, ensure_ascii=False)}\n\n")
        emit(f"event: sources\ndata: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n")
        emit(f"event: done\ndata: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n")

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/api/web_search", methods=["POST"])
def web_search_api():
    """独立的联网搜索API"""
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"results": []})
    results = search_web(query)
    return jsonify({"results": results})


# ==================== 知识库管理 API ====================

@app.route("/api/kb/list")
def kb_list():
    """列出所有知识库"""
    kbs = kb_manager.list_kbs()
    for kb in kbs:
        stats = retriever.get_stats(kb["id"])
        kb["vector_count"] = stats["vectors"]
    return jsonify({"kbs": kbs})


@app.route("/api/kb/create", methods=["POST"])
def kb_create():
    """创建知识库"""
    data = request.get_json()
    kb_id = data.get("id", "").strip()
    name = data.get("name", "").strip()
    desc = data.get("description", "").strip()
    if not kb_id or not name:
        return jsonify({"status": "error", "message": "请填写ID和名称"}, 400)
    if kb_manager.create_kb(kb_id, name, desc):
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "知识库已存在"}, 400)


@app.route("/api/kb/<kb_id>", methods=["DELETE"])
def kb_delete(kb_id):
    """删除知识库"""
    if kb_manager.delete_kb(kb_id):
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "无法删除默认知识库"}, 400)


@app.route("/api/kb/<kb_id>/files")
def kb_files(kb_id):
    """列出知识库文件"""
    files = kb_manager.list_files(kb_id)
    stats = retriever.get_stats(kb_id)
    return jsonify({"files": files, "stats": stats})


@app.route("/api/kb/<kb_id>/upload", methods=["POST"])
def kb_upload(kb_id):
    """上传文件到知识库"""
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "没有文件"}, 400)

    file = request.files["file"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in config.SUPPORTED_FORMATS:
        return jsonify({"status": "error", "message": f"不支持 {ext} 格式"}, 400)

    try:
        chunks = kb_manager.upload_file(kb_id, file, file.filename)
        retriever.add_chunks(kb_id, chunks)
        return jsonify({"status": "ok", "chunks": len(chunks)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}, 500)


@app.route("/api/kb/<kb_id>/files/<filename>", methods=["DELETE"])
def kb_delete_file(kb_id, filename):
    """删除文件并重建索引"""
    if kb_manager.delete_file(kb_id, filename):
        chunks = kb_manager.load_all_chunks(kb_id)
        retriever.rebuild(kb_id, chunks)
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "文件不存在"}, 404)


@app.route("/api/kb/<kb_id>/rebuild", methods=["POST"])
def kb_rebuild(kb_id):
    """重建知识库索引"""
    chunks = kb_manager.load_all_chunks(kb_id)
    retriever.rebuild(kb_id, chunks)
    return jsonify({"status": "ok", "chunks": len(chunks)})


@app.route("/api/reload", methods=["POST"])
def reload_all():
    """重新加载所有知识库"""
    count = 0
    for kb in kb_manager.list_kbs():
        kb_id = kb["id"]
        chunks = kb_manager.load_all_chunks(kb_id)
        retriever.rebuild(kb_id, chunks)
        count += len(chunks)
    return jsonify({"status": "ok", "count": count})


# ==================== 启动 ====================

def init_app():
    """启动时加载所有知识库索引"""
    for kb in kb_manager.list_kbs():
        kb_id = kb["id"]
        if not retriever.load(kb_id):
            chunks = kb_manager.load_all_chunks(kb_id)
            if chunks:
                retriever.build_index(kb_id, chunks)
                retriever.save(kb_id)


if __name__ == "__main__":
    init_app()
    app.run(debug=config.DEBUG, host=config.HOST, port=config.PORT)
