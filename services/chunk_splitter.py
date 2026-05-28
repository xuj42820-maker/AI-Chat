"""智能文本分块，支持 metadata"""
import hashlib
from datetime import datetime


def split_chunks(text, source, file_type="txt", page=None,
                 chunk_size=500, chunk_overlap=80):
    """将文本切分为带 metadata 的 chunks"""
    if isinstance(text, list):
        # PDF 多页格式：[{"page": 1, "text": "..."}, ...]
        all_chunks = []
        for item in text:
            page_chunks = _split_text(
                item["text"], source, file_type,
                chunk_size, chunk_overlap, page=item["page"]
            )
            all_chunks.extend(page_chunks)
        return all_chunks

    return _split_text(text, source, file_type, chunk_size, chunk_overlap, page)


def _split_text(text, source, file_type, chunk_size, chunk_overlap, page=None):
    """按段落优先、字符数兜底的方式切分"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # 超长段落先保存当前累积内容
            if current.strip():
                chunks.append(_make_chunk(current.strip(), source, file_type, page, len(chunks)))
                current = ""
            # 按字符数切分超长段落
            sub_chunks = _hard_split(para, chunk_size, chunk_overlap)
            for sc in sub_chunks:
                chunks.append(_make_chunk(sc, source, file_type, page, len(chunks)))
        elif len(current) + len(para) + 2 > chunk_size:
            # 累积内容 + 新段落超过阈值，保存当前
            if current.strip():
                chunks.append(_make_chunk(current.strip(), source, file_type, page, len(chunks)))
            current = para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(_make_chunk(current.strip(), source, file_type, page, len(chunks)))

    return chunks


def _hard_split(text, chunk_size, overlap):
    """按字符数硬切分，保留重叠"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def _make_chunk(text, source, file_type, page, idx):
    """创建带 metadata 的 chunk"""
    chunk_id = hashlib.md5(f"{source}:{page}:{idx}:{text[:50]}".encode()).hexdigest()[:12]
    return {
        "content": text,
        "source": source,
        "file_type": file_type,
        "page": page,
        "chunk_id": chunk_id,
        "created_at": datetime.now().isoformat(),
    }
