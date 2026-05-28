"""联网搜索模块：使用DuckDuckGo搜索补充知识"""
import traceback


def search_web(query, max_results=3):
    """使用DuckDuckGo搜索，返回结果列表"""
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results, region='cn-zh'):
                results.append({
                    "title": r.get("title", ""),
                    "content": r.get("body", ""),
                    "url": r.get("href", ""),
                    "source": "web",
                })
        return results
    except ImportError:
        print("[WebSearch] duckduckgo-search 未安装")
        return []
    except Exception as e:
        print(f"[WebSearch] 搜索失败: {e}")
        return []


def format_web_results(results):
    """将搜索结果格式化为知识文本"""
    if not results:
        return ""
    texts = []
    for i, r in enumerate(results, 1):
        text = f"[网络搜索 {i}] {r['title']}\n{r['content']}"
        texts.append(text)
    return "\n\n".join(texts)
