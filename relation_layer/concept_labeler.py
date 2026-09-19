"""
concept_labeler.py — 记忆概念层级抽象（Phase 2 · 第 1 周）
============================================================
把零散的跨日记忆球体向上抽象出「概念层标签」。

流程（轻量，可复现，不堆模型）：
  1. 读活跃球体 + 文本
  2. bge-m3 对每条记忆做 embedding
  3. KMeans(K≈3~5) 聚类（复用 ClusterEngine，sklearn）
  4. 取每个簇的代表样本（距质心最近 + 随机抽样）
  5. 用本地 LLM（qwen2.5:7b）一次性生成簇概念标签
  6. 把 concept 标签写回每个球体的 metadata 字段，并保存簇→标签映射

用法：
  from relation_layer.concept_labeler import ConceptLabeler
  labeler = ConceptLabeler()
  result = labeler.run(sphere_store, embedder, faiss_store, registry)
  # → {"clusters": [...], "labels": {...}, "mapping": {...}}

设计说明（叙事）：
  KMeans 聚类 ≈ 负曲率空间分层展开的工程近似；
  簇中心向量 + LLM 概念标签 = 把「欧氏语义空间」向上抽象出概念层。
  这是「向量底座保底 + 上层关系层补能力」的 C 折中路线的第一步。
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import httpx

from config import paths as cfg_paths
from config import ollama as cfg_ollama
from config import clustering as cfg_clustering

from core.hyperbolic.radius_deriver import RadiusDeriver

# 垂直领域关键词表（知微场景：健康/记忆）——模块级，供实体→概念映射查表
DOMAIN_TERMS = [
    "运动", "血糖", "膝盖", "身体", "健康", "隐瞒", "没事",
    "睡眠", "饮食", "药物", "锻炼", "心情", "记忆", "复盘",
]

#: ★ 2026-09-19：**概念标签不得含动机判断词**。
#
#   起因（实测）：`_label_cluster()` 的提示词原本只要求「把具体事件向上抽象」，
#   没有任何口径约束 —— qwen2.5:7b 于是在 09-01 那批产物里生成了
#   概念标签 **「健康隐瞒」**，并写进 `data/clusters/concept_labels.json`。
#   而「隐瞒」是对**当事人动机**的命名：忘了 / 没觉得 / 怕麻烦 / 认知受损，
#   系统无从知道也无权知道 —— 这条口径是知微自己定的红线
#   （见 `docs/作品说明_进攻版_1500字_2026-09-13.md`，且 `tests/test_narrative_guard.py`
#   会扫描对外文案，出现动机词即判失败）。
#
#   ⚠️ 光靠改提示词**不够**：LLM 是概率的，提示词只是提高概率，不是保证。
#      所以这里再落一道**确定性闸门** —— 生成结果里出现禁词，一律丢弃并降级。
#
#   ⚠️ 同一个坑在 `cycle_detector` 的**矛盾环描述**上也出现过（描述里写着
#      "她仍然隐瞒了膝盖疼痛"）。两处的闸门现在是**同一个模块**：
#      `relation_layer/motive_guard.py`。改口径只需改那一处。
#
#   ⚠️ `DOMAIN_TERMS` 里的 `"隐瞒"` **保留**：它服务于「实体→概念映射」的**匹配**，
#      不是拿来当标签的。降级路径 `_keyword_label()` 会拼出「隐瞒相关」，
#      由同一道闸门拦下（见 `_keyword_label`）。
from relation_layer.motive_guard import (          # noqa: E402
    MOTIVE_WORDS, MOTIVE_SAFE_LABEL, sanitize_label as _sanitize_label_impl,
)

from retrieval.poincare_search import to_poincare_ball, poincare_distance

logger = logging.getLogger(__name__)

CONCEPT_MAPPING_FILE = "concept_labels.json"


# ──────────────────────────────────────────────
# 数据模型
# ──────────────────────────────────────────────

@dataclass
class ClusterConcept:
    """单个簇的概念抽象结果"""
    cluster_id: int
    concept: str                 # LLM 生成的概念标签（如 "日常活动/运动"）
    sphere_ids: List[str] = field(default_factory=list)   # 簇内球体 ID
    representative_text: str = ""  # 用于生成标签的代表文本
    score: float = 0.0            # 平均簇内相似度
    norm_mean: float = 0.0        # 簇平均 Poincaré 范数（小=抽象,大=具体）
    norm_min: float = 0.0
    norm_max: float = 0.0


# ──────────────────────────────────────────────
# 概念标签器
# ──────────────────────────────────────────────

class ConceptLabeler:
    """记忆概念层级抽象器

    KMeans 聚类 + LLM 概念标签，把簇（"簇0"）升级为可解释概念（"日常活动/运动"）。
    """

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        label_model: Optional[str] = None,
        representative_count: int = 3,
    ):
        self.n_clusters = n_clusters or cfg_clustering.n_clusters
        self.label_model = label_model or cfg_ollama.llm_model  # qwen2.5:7b
        self.representative_count = representative_count
        self._mapping: Dict[int, str] = {}

    # ── 主流程 ──────────────────────────────

    def run(
        self, sphere_store, embedder, faiss_store=None, registry=None
    ) -> dict:
        """执行概念层级抽象

        Args:
            sphere_store: SphereStore 实例（活跃球体来源）
            embedder: bge-m3 Embedder
            faiss_store: 可选，读取已有向量缓存（避免重复嵌入）
            registry: 可选，sphere_id → faiss_id 映射（配合 faiss_store）

        Returns:
            {"clusters": [ClusterConcept...], "labels": {id: concept},
             "mapping": {sphere_id: concept}, "timings": {...}}
        """
        t0 = time.time()
        timings = {}

        # ── 1. 收集球体 ─────────────────────
        spheres = [s for s in sphere_store.get_active() if s.text and s.text.strip()]
        if len(spheres) < 2:
            logger.warning("Need >= 2 active spheres to cluster")
            return {"clusters": [], "labels": {}, "mapping": {},
                    "timings": {"total": 0}}

        texts = [s.text for s in spheres]
        sphere_ids = [s.id for s in spheres]

        # ── 2. 向量 ─────────────────────────
        t1 = time.time()
        # 优先用 faiss 缓存的向量，避免重复嵌入
        vectors = self._collect_vectors(spheres, faiss_store, registry)
        if vectors is None or vectors.shape[0] == 0:
            vectors = embedder.embed_documents(texts)
        timings["embed"] = time.time() - t1

        # ── 2.5 范数推导（双曲层级信号，负曲率） ──
        # 范数 = 球体在 Poincaré Ball 中的径向距离：0=球心=最抽象, 1=球面=最具体。
        # 三路信号：hierarchy(level) + hubness(连接度) + density(局部密度)。
        # 推导失败则降级为平面模式（范数 None），不影响聚类主流程。
        norms = None
        if faiss_store is not None and registry is not None:
            try:
                from core.repo.adapter import AdapterRepository
                repo = AdapterRepository(sphere_store, faiss_store, registry)
                repo.load()
                norms = RadiusDeriver(repo).derive_all()
                for sid, n in norms.items():
                    sphere_store.set_poincare_norm(sid, n, "radius_deriver_v3")
                sphere_store.save()
                norm_vals = list(norms.values())
                logger.info(
                    f"Hyperbolic norms derived: {len(norms)} spheres "
                    f"range=[{min(norm_vals):.3f}, {max(norm_vals):.3f}]"
                )
            except Exception as e:
                norms = None
                logger.warning(
                    f"Hyperbolic norm derivation failed, fallback flat mode: {e}"
                )
        timings["norm"] = time.time() - t1

        # ── 3. KMeans 聚类 ─────────────────
        t2 = time.time()
        centroids, labels, scores = self._cluster(vectors)
        timings["cluster"] = time.time() - t2

        k = centroids.shape[0]
        logger.info(f"Cluster: {len(spheres)} memories → {k} concepts")

        # ── 4. 每个簇生成概念标签 ──────────
        t3 = time.time()
        cluster_concepts: List[ClusterConcept] = []
        self._mapping = {}

        for cid in range(k):
            members = [i for i, lab in enumerate(labels) if int(lab) == cid]
            if not members:
                continue

            rep = self._select_representatives(
                texts, vectors, labels, members, cid, sphere_ids, norms
            )
            concept = self._label_cluster(rep)
            # 三级降级仍失败 → 安全占位（不阻塞聚类流程，也不写 None）
            if not concept:
                concept = f"未分类簇{cid}"
                logger.warning(
                    f"Cluster {cid} label fully failed, safe placeholder used"
                )

            member_norms = (
                [norms.get(sphere_ids[i], 0.5) for i in members]
                if norms is not None else []
            )

            concept_obj = ClusterConcept(
                cluster_id=cid,
                concept=concept,
                sphere_ids=[sphere_ids[i] for i in members],
                representative_text="\n---\n".join(rep),
                score=float(np.mean([scores[i] for i in members])),
                norm_mean=float(np.mean(member_norms)) if member_norms else 0.0,
                norm_min=float(np.min(member_norms)) if member_norms else 0.0,
                norm_max=float(np.max(member_norms)) if member_norms else 0.0,
            )
            cluster_concepts.append(concept_obj)
            for i in members:
                self._mapping[sphere_ids[i]] = concept

        timings["label"] = time.time() - t3

        # ── 5. 写回球体 + 持久化映射 ───────
        t4 = time.time()
        for sid, concept in self._mapping.items():
            sphere = sphere_store.get(sid)
            if sphere:
                sphere.concept = concept
                sphere.cluster_concept = concept
        sphere_store.save()
        self._save_mapping(
            {c.cluster_id: c.concept for c in cluster_concepts},
            cluster_concepts=cluster_concepts,
        )
        timings["writeback"] = time.time() - t4

        timings["total"] = time.time() - t0

        return {
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "concept": c.concept,
                    "sphere_ids": c.sphere_ids,
                    "representative_text": c.representative_text,
                    "score": round(c.score, 4),
                    "norm_mean": round(c.norm_mean, 4),
                    "norm_min": round(c.norm_min, 4),
                    "norm_max": round(c.norm_max, 4),
                }
                for c in cluster_concepts
            ],
            "labels": {c.cluster_id: c.concept for c in cluster_concepts},
            "mapping": self._mapping,
            "timings": {k: round(v, 3) for k, v in timings.items()},
        }

    # ── 内部 ────────────────────────────────

    def _collect_vectors(self, spheres, faiss_store, registry):
        """从 faiss 缓存收集向量，失败返回 None"""
        if faiss_store is None or registry is None:
            return None
        vecs = []
        for s in spheres:
            fid = registry.faiss_id(s.id)
            if fid is not None and fid in getattr(faiss_store, "_vectors", {}):
                vecs.append(faiss_store._vectors[fid])
        if len(vecs) == 0:
            return None
        return np.stack(vecs, axis=0)

    def _cluster(self, vectors: np.ndarray):
        """KMeans 聚类，返回 (centroids, labels, scores)"""
        from analysis.deprecated_pipeline.cluster_engine import ClusterEngine
        engine = ClusterEngine(n_clusters=self.n_clusters)
        centroids, labels, scores = engine.fit_predict(vectors)
        return centroids, labels, scores

    def _select_representatives(self, texts, vectors, labels, members, cid,
                                sphere_ids=None, norms=None):
        """选择代表样本

        双曲模式（norms 非空）：把簇内向量映射到 Poincaré Ball（范数编码层级），
        用测地线距离到近似中心排序，取最近的代表 —— 层级由几何深度参与。
        平面模式（norms 为空）：按到质心余弦相似度排序（旧行为）。
        """
        if norms is not None and sphere_ids is not None:
            member_vecs = np.stack([vectors[i] for i in members])
            member_norms = np.array(
                [norms.get(sphere_ids[i], 0.5) for i in members]
            )
            ball = to_poincare_ball(member_vecs, norms=member_norms)
            center = ball.mean(axis=0)  # 近似中心（轻量，非严格 Frechet 均值）
            dists = np.array([
                poincare_distance(center, ball[k])
                for k in range(len(members))
            ])
            ordered = [members[i] for i in np.argsort(dists)]
        else:
            ordered = sorted(
                members,
                key=lambda i: -vectors[i] @ self._label_centroid(vectors, labels, cid),
            )
        rep = [texts[i] for i in ordered[:self.representative_count]]
        # 截断每个代表文本，避免 prompt 过长
        rep = [t[:400] for t in rep]
        return rep

    @staticmethod
    def _label_centroid(vectors, labels, cid):
        """簇中心向量（L2 归一化均值）"""
        members = np.array([i for i, lab in enumerate(labels) if int(lab) == cid])
        if len(members) == 0:
            return np.zeros(vectors.shape[1])
        centroid = vectors[members].mean(axis=0)
        norm = np.linalg.norm(centroid)
        return centroid / norm if norm > 0 else centroid

    def _label_cluster(self, representative_texts: List[str]) -> Optional[str]:
        """用本地 LLM 生成概念标签（一次性，不在线跑）

        三级降级（保证 Ollama 不可用时聚类流程不崩）：
          1. LLM 生成（正常路径，带超时 + 1 次重试）
          2. LLM 失败 → 基于簇内样本关键词的简单标签
          3. 仍失败 → 返回 None（run() 会用安全占位，不阻塞）

        ★ 2026-09-19：**三级出口全部过 `_sanitize_label()`**。
          提示词里写口径是为了提高概率，闸门才是保证 —— LLM 是概率的，提示词不是契约。

        Returns:
            概念标签字符串，或 None（彻底失败）
        """
        prompt = (
            "你是一个记忆系统概念抽象器。下面是一组相关的记忆片段（来自同一个人"
            "的跨日记录）。请用一个简短的中文概念标签概括它们共同的主题/概念层。\n\n"
            "要求：\n"
            "1. 标签 4-12 个中文字符，形如『日常活动/运动』『健康状态/身体不适』\n"
            "2. 体现『概念层次』——把具体事件向上抽象，而不是复述细节\n"
            "3. 只输出标签本身，不要解释、不要引号\n"
            "4. ★ 标签只能描述**可观察到的事实**，**不得对本人的动机、品性或诚信作任何判断**。\n"
            "   禁止出现：隐瞒、说谎、撒谎、骗人、嘴硬、掩饰、狡辩、故意、存心、不老实。\n"
            "   正例：『健康状态/自述与记录不一致』（只陈述两句话对不上这个事实）\n"
            "   反例：『健康隐瞒』（在说本人有意不说 —— 系统无从知道，也无权判断）\n\n"
            "记忆片段：\n" + "\n---\n".join(representative_texts) + "\n\n概念标签："
        )

        # ── 第 1 级：LLM 生成（超时 + 1 次重试） ──
        for attempt in range(2):
            try:
                resp = httpx.post(
                    f"{cfg_ollama.host}/api/generate",
                    json={
                        "model": self.label_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.2, "num_predict": 32},
                    },
                    timeout=30,  # 固定 30s，避免 qwen2.5:7b 生成超时
                )
                resp.raise_for_status()
                label = resp.json().get("response", "").strip()
                # 清洗：去掉引号/换行
                label = label.strip('"\'“” \n\t').split("\n")[0].strip()
                if label:
                    label = self._sanitize_label(label)
                    if label is None:
                        logger.warning("概念标签含动机判断词，已丢弃 → 走关键词降级")
                        break
                    return label
                if attempt == 0:
                    logger.warning("LLM label empty, retrying once")
                    continue
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"LLM label failed ({e}), retrying once")
                    continue
                logger.warning(f"LLM label failed after retry ({e})")

        # ── 第 2 级：关键词简单标签 ────────────
        kw_label = self._keyword_label(representative_texts)
        if kw_label:
            logger.warning(f"LLM unavailable, fallback keyword label: {kw_label}")
            return kw_label

        # ── 第 3 级：彻底失败，返回 None ───────
        return None

    @staticmethod
    def _sanitize_label(label: str) -> Optional[str]:
        """概念标签的**确定性闸门**：含动机判断词一律不收。

        实现已抽到 `relation_layer/motive_guard.py` —— 矛盾环描述用的是**同一个**闸门，
        免得同一个坑改一处漏一处（这个坑 09-01 批次一次出现了两处）。
        """
        return _sanitize_label_impl(label)

    def _keyword_label(self, texts: List[str]) -> Optional[str]:
        """基于簇内样本高频关键词的简单标签（Ollama 不可用时的降级）"""
        joined = "".join(texts)
        hits = [t for t in DOMAIN_TERMS if t in joined]
        if hits:
            # 取出现最多的关键词
            top = max(hits, key=joined.count)
            # ★ 降级路径同样要过闸门：DOMAIN_TERMS 里含"隐瞒"（供实体→概念匹配用），
            #   直接拼会造出「隐瞒相关」这种动机判断标签。
            return self._sanitize_label(f"{top}相关")
        # 无领域词命中，取第一个文本的短前缀
        if texts and texts[0].strip():
            first = texts[0].strip().replace("#", "").replace("\n", " ")[:8]
            if first:
                return self._sanitize_label(f"{first}...")
        return None

    # ── 持久化 ──────────────────────────────

    def _save_mapping(self, labels: Dict[int, str],
                      cluster_concepts: Optional[list] = None):
        """保存簇→概念标签映射（含代表领域词，供知微概念化层查表）。

        terms: 每个概念的代表文本中命中的领域关键词——
        这是「实体词 → 概念标签」的桥：用户说「膝盖」，
        知微 ConceptMapper 查 terms 命中「健康状态/身体不适」。
        """
        path = Path(cfg_paths.clusters_dir if hasattr(cfg_paths, "clusters_dir")
                    else str(Path(cfg_paths.spheres_data).parent.parent / "clusters"))
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        mapping_path = path / CONCEPT_MAPPING_FILE

        terms_map: Dict[str, list[str]] = {}
        if cluster_concepts:
            for c in cluster_concepts:
                rep_text = (getattr(c, "representative_text", "") or "")
                hits = [t for t in DOMAIN_TERMS if t in rep_text]
                if hits:
                    terms_map[str(c.cluster_id)] = hits

        data = {
            "version": 2,
            # ★ 2026-09-19：**写盘前再拦一道**。生成侧已经过闸门，这里再拦的理由是：
            #   这个文件是知微侧直接读的对外产物（概念面板就渲染它），
            #   而 `labels` 是调用方传进来的 —— 把"写出去的标签一定不含动机判断词"
            #   做成结构性质，而不是依赖每个调用方都记得先清洗。
            "labels": {str(k): (self._sanitize_label(v) or MOTIVE_SAFE_LABEL)
                       for k, v in labels.items()},
            "terms": terms_map,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": self.label_model,
        }
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved concept labels → {mapping_path} ({len(terms_map)} with terms)")

    def load_mapping(self) -> Dict[int, str]:
        """加载已保存的簇→概念标签映射"""
        path = Path(cfg_paths.clusters_dir if hasattr(cfg_paths, "clusters_dir")
                    else str(Path(cfg_paths.spheres_data).parent.parent / "clusters"))
        path = Path(path) / CONCEPT_MAPPING_FILE
        if not path.exists():
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {int(k): v for k, v in data.get("labels", {}).items()}
        except Exception as e:
            logger.warning(f"Failed to load concept labels: {e}")
            return {}
