# -*- coding: utf-8 -*-
"""
local_kb — 进程内适配包（知微直连入口）
==========================================
方案 A：知微不再走 HTTP 端口，改为同进程 import 本包直接调用。

用法（在知微项目中）：
    import sys
    sys.path.insert(0, "<local-kb 项目根>")   # 与本包同级的那一层
    from local_kb import KBClient

    kb = KBClient()          # 冷启动加载 bge-m3（约 1-2s 首次）
    kb.query("用户问题", top_k=5)
    kb.upload("内容", source_type="conversation")

本包是薄门面：
  · 嵌入 = 本地 transformers bge-m3（无 Ollama / 无 HTTP）
  · 检索 = FAISS 粗筛 + 双曲重排（Retriever.use_hyperbolic=True）
  · 写   = 直接写 SphereStore（无 /upload 网络路径）
  · 装配方式与 api/main.py 的 AppState 完全一致
"""
from __future__ import annotations

import logging
import pathlib
import sys

logger = logging.getLogger(__name__)

# ★ local-kb **项目根**（= `local_kb/` 包目录的父级）。
#   本文件位于 `<root>/local_kb/__init__.py`，故取 parents[1]。
#
#   ⚠️ 这里原先是 `.parent`（= 包目录本身），于是：
#     · `sys.path` 插进去的是 `<root>/local_kb` 而不是 `<root>`，
#       `from core... import` 只能靠调用方**先自己把根加进 sys.path** 才不炸；
#     · 默认数据目录被算成 `<root>/local_kb/data`（**不存在**），
#       而真实数据在 `<root>/data` —— 单独 `KBClient()` 时会指向空目录。
_KB_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_KB_ROOT) not in sys.path:
    sys.path.insert(0, str(_KB_ROOT))

from core.repo.adapter import AdapterRepository  # noqa: E402
from core.kb import KnowledgeBase  # noqa: E402
from pipeline.embedder import Embedder  # noqa: E402
from retrieval.retriever import Retriever  # noqa: E402
from storage.faiss_store import FaissStore  # noqa: E402
from storage.registry import Registry  # noqa: E402
from storage.sphere_store import SphereStore  # noqa: E402

__all__ = ["KBClient"]


class KBClient:
    """知微 → local-kb 进程内客户端。

    对齐 HTTP /query + /upload 的语义，但全程无网络：
      - query  → kb.query(use_hyperbolic=True)（FAISS 粗筛 + 双曲重排）
      - upload → 去重后写入 SphereStore（对齐 /upload 行为）
    """

    def __init__(self, data_dir: str | None = None):
        self._data_dir = str(data_dir) if data_dir else str(_KB_ROOT / "data")
        # 延迟初始化（避免 import 即加载模型）
        self._kb: KnowledgeBase | None = None
        self._repo: AdapterRepository | None = None

    # ── 初始化装配（对齐 api/main.py 的 AppState） ──

    def _ensure(self):
        if self._kb is not None:
            return self._kb
        import os
        os.environ.setdefault("KB_DATA_DIR", self._data_dir)

        embedder = Embedder()
        faiss_store = FaissStore()
        registry = Registry()
        sphere_store = SphereStore()

        # 与 api/main.py 启动一致：从磁盘加载已有库
        for store in (faiss_store, registry, sphere_store):
            try:
                store.load()
            except Exception as e:
                logger.warning("KBClient load %s failed: %s", type(store).__name__, e)

        retriever = Retriever(
            embedder=embedder,
            faiss_store=faiss_store,
            registry=registry,
            sphere_store=sphere_store,
        )
        retriever.build_norms_from_spheres()  # 与 AppState 一致：预载 poincare 范数

        repo = AdapterRepository(sphere_store, faiss_store, registry)
        kb = KnowledgeBase(
            repo=repo,
            embedder=embedder,
            retriever=retriever,
        )
        self._repo = repo
        self._kb = kb
        logger.info("KBClient ready: %d spheres", kb.sphere_count)
        return kb

    # ── 检索 ───────────────────────────────────

    def query(self, query_text: str, top_k: int = 5,
              fetch_k: int = 50, exclude_ids: list[str] | None = None,
              use_hyperbolic: bool = True) -> list[dict]:
        """对齐 /query：返回与 HTTP 相同结构的结果列表。"""
        kb = self._ensure()
        result = kb.query(
            query_text=query_text,
            top_k=top_k,
            fetch_k=fetch_k,
            exclude_ids=exclude_ids or [],
            use_hyperbolic=use_hyperbolic,
        )
        out = []
        for idx, sid in enumerate(result.sphere_ids):
            sp = self._repo.get(sid)
            score = result.scores[idx] if idx < len(result.scores) else 0.0
            out.append({
                "text": sp.text if sp else "",
                "source_file": sp.source_file if sp else "",
                "source_type": sp.source_type if sp else "",
                "sphere_id": sid,
                "score": float(round(score, 4)),
                "cluster_id": sp.cluster_id if sp else -1,
                "poincare_norm": sp.poincare_norm if sp else None,
            })
        return out

    # ── 写入 ───────────────────────────────────

    def upload(self, content: str, source_type: str = "conversation",
               metadata: dict | None = None) -> bool:
        """对齐 /upload：kb.add_document 全管线入库（分块/嵌入/半径/WAL）。"""
        kb = self._ensure()
        try:
            source_file = (metadata or {}).get("source_file", "memory")
            n = kb.add_document(
                text=content,
                source_file=source_file,
                source_type=source_type,
                chunk=False,  # 对话记忆短文本，不分块
            )
            return n > 0
        except Exception as e:
            logger.error("KBClient.upload failed: %s", e)
            return False

    # ── 状态 ───────────────────────────────────

    @property
    def sphere_count(self) -> int:
        kb = self._ensure()
        return kb.sphere_count

    @property
    def embed_model(self) -> str:
        return "bge-m3 (transformers 本地)"
