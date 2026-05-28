import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """sentence-transformers embedding 模型单例"""

    _instance = None
    _model = None

    def __new__(cls, model_name="shibing624/text2vec-base-chinese"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_name="shibing624/text2vec-base-chinese"):
        if self._model is None:
            print(f"[Embedding] 正在加载模型: {model_name}")
            self._model = SentenceTransformer(model_name)
            print("[Embedding] 模型加载完成")

    def encode(self, texts, batch_size=32):
        """批量编码文本为向量"""
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
        return np.array(embeddings, dtype=np.float32)

    def encode_query(self, query):
        """编码单条查询"""
        return self.encode([query])[0]
