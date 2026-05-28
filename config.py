import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # Embedding 模型
    EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"

    # 数据目录（多知识库存储）
    DATA_DIR = os.path.join(BASE_DIR, "data")

    # 检索参数
    TOP_K = 5
    SIMILARITY_THRESHOLD = 0.25

    # 文本切分参数
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 80

    # 支持的文件格式
    SUPPORTED_FORMATS = [".txt", ".pdf", ".docx", ".md"]

    # 查询扩展
    AUGMENTATION_ENABLED = True

    # 联网搜索
    WEB_SEARCH_ENABLED = True
    WEB_SEARCH_MAX_RESULTS = 3

    # LLM配置（DeepSeek API，OpenAI兼容）
    LLM_ENABLED = True
    LLM_BASE_URL = "https://api.deepseek.com"
    LLM_API_KEY = "sk-71345181b7654971826ccd7e3f82cbef"
    LLM_MODEL = "deepseek-chat"
    LLM_MAX_TOKENS = 2048
    LLM_TEMPERATURE = 0.7
    LLM_SYSTEM_PROMPT = """你是一个专业的AI知识助手。根据提供的参考资料回答用户问题。
要求：
1. 优先使用参考资料中的信息回答
2. 如果参考资料不足，可以用你的知识补充，但要说明
3. 回答要自然、详细、有条理
4. 适当使用Markdown格式（标题、列表、代码块等）让回答更清晰
5. 如果问题不清楚，先理解用户意图再回答
6. 回答要有层次：先给核心答案，再展开细节"""

    # 对话历史
    MAX_HISTORY_ROUNDS = 5  # 最多保留几轮对话

    # LLM按需调用：知识库匹配度高于此阈值时用模板回答，低于时调用LLM
    LLM_AUTO_THRESHOLD = 0.65

    # Flask
    HOST = "0.0.0.0"
    PORT = 5000
    DEBUG = False
