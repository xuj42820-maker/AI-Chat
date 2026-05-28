"""多知识库向量检索器，支持 metadata"""
import os
import pickle
import faiss
import numpy as np
from models.embedding import EmbeddingModel


class Retriever:
    """基于 FAISS 的向量检索器，支持多知识库"""

    def __init__(self, config):
        self.config = config
        self.embedding_model = EmbeddingModel(config.EMBEDDING_MODEL)
        # 每个知识库独立的索引: {kb_id: {"index": ..., "chunks": [...]}}
        self._stores = {}

    def _store_paths(self, kb_id):
        """获取知识库的索引文件路径"""
        kb_dir = os.path.join(self.config.DATA_DIR, kb_id)
        return {
            "index": os.path.join(kb_dir, "index.faiss"),
            "meta": os.path.join(kb_dir, "chunks_meta.pkl"),
        }

    def build_index(self, kb_id, chunks):
        """为指定知识库构建 FAISS 索引"""
        if not chunks:
            self._stores[kb_id] = {"index": None, "chunks": []}
            return

        texts = [c["content"] for c in chunks]
        print(f"[Retriever] 正在编码 {len(texts)} 个文本块...")
        embeddings = self.embedding_model.encode(texts)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self._stores[kb_id] = {"index": index, "chunks": chunks}
        print(f"[Retriever] 知识库 [{kb_id}] 索引构建完成，共 {index.ntotal} 条")

    def save(self, kb_id):
        """持久化指定知识库的索引"""
        store = self._stores.get(kb_id)
        if not store or store["index"] is None:
            return
        paths = self._store_paths(kb_id)
        os.makedirs(os.path.dirname(paths["index"]), exist_ok=True)
        index_data = faiss.serialize_index(store["index"])
        np.save(paths["index"], index_data)
        with open(paths["meta"], "wb") as f:
            pickle.dump(store["chunks"], f)

    def load(self, kb_id):
        """加载指定知识库的索引"""
        paths = self._store_paths(kb_id)
        npy_path = paths["index"] + ".npy"
        if not os.path.exists(npy_path) or not os.path.exists(paths["meta"]):
            return False
        index_data = np.load(npy_path, allow_pickle=False)
        index = faiss.deserialize_index(index_data)
        with open(paths["meta"], "rb") as f:
            chunks = pickle.load(f)
        self._stores[kb_id] = {"index": index, "chunks": chunks}
        print(f"[Retriever] 已加载知识库 [{kb_id}]，共 {index.ntotal} 条")
        return True

    def add_chunks(self, kb_id, new_chunks):
        """增量添加 chunks 到知识库"""
        store = self._stores.get(kb_id, {"index": None, "chunks": []})
        all_chunks = store["chunks"] + new_chunks
        self.build_index(kb_id, all_chunks)
        self.save(kb_id)

    def search(self, kb_id, query, top_k=None):
        """在指定知识库中语义搜索"""
        store = self._stores.get(kb_id)
        if not store or store["index"] is None or store["index"].ntotal == 0:
            return []

        if top_k is None:
            top_k = self.config.TOP_K

        query_vec = self.embedding_model.encode_query(query)
        query_vec = np.array([query_vec], dtype=np.float32)

        scores, indices = store["index"].search(query_vec, min(top_k, store["index"].ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score < self.config.SIMILARITY_THRESHOLD:
                continue
            chunk = store["chunks"][idx]
            results.append({
                "content": chunk["content"],
                "source": chunk.get("source", ""),
                "file_type": chunk.get("file_type", ""),
                "page": chunk.get("page"),
                "chunk_id": chunk.get("chunk_id", ""),
                "score": round(float(score), 4),
            })

        return results

    def rebuild(self, kb_id, chunks):
        """重建知识库索引"""
        self.build_index(kb_id, chunks)
        self.save(kb_id)

    def get_stats(self, kb_id):
        """获取知识库统计信息"""
        store = self._stores.get(kb_id)
        if not store:
            return {"chunks": 0, "vectors": 0}
        return {
            "chunks": len(store["chunks"]),
            "vectors": store["index"].ntotal if store["index"] else 0,
        }
