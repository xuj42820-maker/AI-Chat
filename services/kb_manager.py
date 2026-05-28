"""多知识库管理器"""
import os
import json
import shutil
from datetime import datetime
from config import Config
from services.file_parser import parse_file, get_file_type
from services.chunk_splitter import split_chunks


class KBManager:
    """管理多个知识库的创建、删除、文件操作"""

    def __init__(self, config=None):
        self.config = config or Config()
        self.data_dir = self.config.DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True)
        self._ensure_default()

    def _ensure_default(self):
        """确保默认知识库存在"""
        if not self.list_kbs():
            self.create_kb("default", "默认知识库")

    def _kb_path(self, kb_id):
        return os.path.join(self.data_dir, kb_id)

    def _files_dir(self, kb_id):
        return os.path.join(self._kb_path(kb_id), "files")

    def _meta_path(self, kb_id):
        return os.path.join(self._kb_path(kb_id), "meta.json")

    def list_kbs(self):
        """列出所有知识库"""
        kbs = []
        if not os.path.exists(self.data_dir):
            return kbs
        for name in os.listdir(self.data_dir):
            meta_path = self._meta_path(name)
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                # 统计文件数和 chunk 数
                files_dir = self._files_dir(name)
                file_count = len(os.listdir(files_dir)) if os.path.exists(files_dir) else 0
                meta["file_count"] = file_count
                meta["id"] = name
                kbs.append(meta)
        return kbs

    def create_kb(self, kb_id, name="", description=""):
        """创建知识库"""
        kb_path = self._kb_path(kb_id)
        if os.path.exists(kb_path):
            return False
        os.makedirs(self._files_dir(kb_id), exist_ok=True)
        meta = {
            "name": name or kb_id,
            "description": description,
            "created_at": datetime.now().isoformat(),
            "chunk_count": 0,
        }
        with open(self._meta_path(kb_id), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return True

    def delete_kb(self, kb_id):
        """删除知识库"""
        if kb_id == "default":
            return False
        kb_path = self._kb_path(kb_id)
        if os.path.exists(kb_path):
            shutil.rmtree(kb_path)
        return True

    def get_meta(self, kb_id):
        """获取知识库元信息"""
        meta_path = self._meta_path(kb_id)
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        files_dir = self._files_dir(kb_id)
        meta["file_count"] = len(os.listdir(files_dir)) if os.path.exists(files_dir) else 0
        meta["id"] = kb_id
        return meta

    def _update_meta(self, kb_id, **kwargs):
        meta_path = self._meta_path(kb_id)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta.update(kwargs)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def list_files(self, kb_id):
        """列出知识库中的文件"""
        files_dir = self._files_dir(kb_id)
        if not os.path.exists(files_dir):
            return []
        files = []
        for name in os.listdir(files_dir):
            filepath = os.path.join(files_dir, name)
            files.append({
                "name": name,
                "size": os.path.getsize(filepath),
                "type": get_file_type(filepath),
                "modified": datetime.fromtimestamp(os.path.getmtime(filepath)).isoformat(),
            })
        return files

    def upload_file(self, kb_id, filepath, filename):
        """上传文件到知识库，解析并分块，返回 chunks"""
        save_path = os.path.join(self._files_dir(kb_id), filename)
        if isinstance(filepath, str):
            import shutil
            shutil.copy2(filepath, save_path)
        else:
            filepath.save(save_path)

        # 解析文件
        content = parse_file(save_path)
        file_type = get_file_type(save_path)

        # 分块
        chunks = split_chunks(
            content, source=filename, file_type=file_type,
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
        )

        # 更新 meta
        meta = self.get_meta(kb_id)
        if meta:
            self._update_meta(kb_id, chunk_count=meta.get("chunk_count", 0) + len(chunks))

        return chunks

    def delete_file(self, kb_id, filename):
        """删除文件"""
        filepath = os.path.join(self._files_dir(kb_id), filename)
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        return False

    def load_all_chunks(self, kb_id):
        """加载知识库所有文件的 chunks（用于重建索引）"""
        files_dir = self._files_dir(kb_id)
        if not os.path.exists(files_dir):
            return []
        all_chunks = []
        for name in os.listdir(files_dir):
            filepath = os.path.join(files_dir, name)
            try:
                content = parse_file(filepath)
                file_type = get_file_type(filepath)
                chunks = split_chunks(
                    content, source=name, file_type=file_type,
                    chunk_size=self.config.CHUNK_SIZE,
                    chunk_overlap=self.config.CHUNK_OVERLAP,
                )
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"[KB] 解析 {name} 失败: {e}")
        return all_chunks
