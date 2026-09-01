"""
cycle_detector.py — 记忆循环/矛盾关系检测（Phase 2 · 第 2 周）
==============================================================
在向量底座 + 概念层之上，构建轻量图并检测「矛盾环」「持续性问题环」。

流程：
  1. 垂直实体抽取（规则+关键词，不做通用 NER）
  2. 构建有向图 networkx.DiGraph
     三种边：
       · 共现边      — 两条记忆共享实体
       · 时间先后边  — 相邻记忆早→晚
       · 语义相似边  — bge-m3 余弦相似度 > 阈值
  3. networkx.simple_cycles 检测基本环，过滤长度 < 2
  4. 语义规则区分 cycle_type：
       · contradiction      — 矛盾环（"说没事" vs "身体不适"）
       · recurring_issue    — 持续性问题环（跨多天同一实体未好转）
  5. LLM 生成自然语言描述（三级降级，不阻塞）

核心原则：LLM 只是锦上添花。cycle_type / entities / memories 等
结构化字段不依赖 LLM，即使 LLM 全挂也必须完整。

输出：
  CycleReport = {
      "cycle_id": "C001",
      "cycle_type": "contradiction" | "recurring_issue",
      "entities": ["膝盖", "没事", "血糖"],
      "memories": ["2026-08-22_身体.md", "2026-08-24_复盘.md"],
      "description": "用户多次表示身体没事，但历史记忆显示膝盖持续疼痛...",
      "confidence": 0.85,
  }
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import httpx

from config import ollama as cfg_ollama
from config import paths as cfg_paths

logger = logging.getLogger(__name__)

CYCLES_FILE = "cycles_report.json"


# ──────────────────────────────────────────────
# 垂直实体规则表（知微场景：老年糖尿病慢病监护）
# ──────────────────────────────────────────────

# 身体部位 / 症状
BODY_TERMS = [
    "膝盖", "血糖", "腰", "腿", "头", "头痛", "头晕", "脚", "手",
    "心", "血压", "血脂", "关节", "骨", "眼睛", "视力", "睡眠", "精神",
]
# 行为
ACTION_TERMS = [
    "运动", "吃药", "散步", "休息", "快走", "慢跑", "锻炼", "检查",
    "复查", "体检", "门诊", "住院", "就医", "打针", "测量", "记录",
]
# 状态 / 情感
STATUS_TERMS = [
    "没事", "疼", "痛", "好", "难受", "晕", "累", "不适", "舒服",
    "担心", "放心", "隐瞒", "老毛病", "没啥", "还行", "能吃", "睡得好",
]
# 时间
TIME_PATTERN = re.compile(r"(?:20\d{2}-)?\d{1,2}-\d{1,2}")
TIME_WORD_TERMS = ["昨天", "今天", "明天", "上周", "前天", "这周", "下周", "最近"]


def extract_entities(text: str) -> List[str]:
    """垂直规则抽取实体：身体部位 + 行为 + 状态词 + 时间"""
    entities = set()
    for term in BODY_TERMS:
        if term in text:
            entities.add(term)
    for term in ACTION_TERMS:
        if term in text:
            entities.add(term)
    for term in STATUS_TERMS:
        if term in text:
            entities.add(term)
    for term in TIME_WORD_TERMS:
        if term in text:
            entities.add(term)
    # 显式日期格式（如 08-20、2026-08-20）
    for m in TIME_PATTERN.findall(text):
        entities.add(m)
    return sorted(entities)


# ──────────────────────────────────────────────
# 数据模型
# ──────────────────────────────────────────────

@dataclass
class CycleReport:
    """单个检测到的循环关系"""
    cycle_id: str
    cycle_type: str                     # contradiction | recurring_issue
    entities: List[str] = field(default_factory=list)
    memories: List[str] = field(default_factory=list)   # source_file 列表
    description: str = ""               # LLM 描述（可空）
    confidence: float = 0.0
    norm_span: float = 0.0              # 环内 Poincaré 范数跨度（跨层级证据）
    cross_level: bool = False           # 是否跨层级（范数跨度 >= 0.30）


# ──────────────────────────────────────────────
# 循环检测器
# ──────────────────────────────────────────────

class CycleDetector:
    def __init__(
        self,
        similarity_threshold: float = 0.85,
        recurring_min_span_days: int = 3,
        label_model: Optional[str] = None,
    ):
        self.similarity_threshold = similarity_threshold
        self.recurring_min_span_days = recurring_min_span_days
        self.label_model = label_model or cfg_ollama.llm_model

    # ── 主流程 ──────────────────────────────

    def run(self, sphere_store, embedder=None, faiss_store=None, registry=None) -> dict:
        """执行循环/矛盾关系检测

        Args:
            sphere_store: 球体库（活跃球体）
            embedder: 可选，bge-m3（语义相似边用）
            faiss_store/registry: 可选，读取已有向量

        Returns:
            {"cycles": [CycleReport...], "nodes": n, "edges": n,
             "timings": {...}}
        """
        t0 = time.time()
        timings = {}

        spheres = [s for s in sphere_store.get_active() if s.text and s.text.strip()]
        if len(spheres) < 2:
            return {"cycles": [], "nodes": 0, "edges": 0,
                    "timings": {"total": 0}}

        # ── 1. 实体抽取 ─────────────────────
        t1 = time.time()
        # 每个球体 → (id, source_file, text, entities, concept, date, vector)
        mems = []
        for s in spheres:
            ents = extract_entities(s.text)
            mems.append({
                "id": s.id,
                "file": s.source_file,
                "text": s.text,
                "entities": ents,
                "concept": getattr(s, "concept", "") or "",
                "date": self._extract_date(s),
                "norm": getattr(s, "poincare_norm", 0.5) or 0.5,
            })
        timings["extract"] = time.time() - t1

        # ── 2. 语义向量（可选） ─────────────
        vectors = None
        if embedder is not None:
            t1b = time.time()
            vectors = self._collect_vectors(spheres, faiss_store, registry)
            if vectors is None or vectors.shape[0] != len(spheres):
                vectors = embedder.embed_documents([m["text"] for m in mems])
            timings["embed"] = time.time() - t1b

        # ── 3. 建图 ─────────────────────────
        t2 = time.time()
        import networkx as nx
        G = nx.DiGraph()
        for i, m in enumerate(mems):
            G.add_node(i, **m)
        self._add_cooccurrence_edges(G, mems)
        self._add_temporal_edges(G, mems)
        if vectors is not None:
            self._add_semantic_edges(G, mems, vectors)
        timings["graph"] = time.time() - t2

        # ── 4. simple_cycles ────────────────
        t3 = time.time()
        raw_cycles = list(nx.simple_cycles(G))
        # 过滤长度 < 2 的自环
        raw_cycles = [c for c in raw_cycles if len(c) >= 2]
        timings["cycles"] = time.time() - t3

        # ── 5. 归一化去重 + 分类 + LLM 描述 ──
        t4 = time.time()
        # 大量语法环（密集图会指数爆炸）。按「涉及的记忆文件集合」归一化去重，
        # 同一组记忆只保留一个代表环，避免 LLM 对 409 个语法环重复调用。
        dedup = {}   # frozenset(distinct_files) → cyc
        for cyc in raw_cycles:
            # 只保留跨文件环（同文件内多球体的环信息量低，跨文件才有叙事价值）
            files = tuple(sorted({mems[i]["file"] for i in cyc}))
            if len(set(files)) < 2:
                continue
            if files not in dedup:
                dedup[files] = cyc
        dedup_cycles = list(dedup.values())

        # 先全量分类（不调 LLM），再按类型筛出有意义的报告
        classified = [self._classify_cycle(c, mems) for c in dedup_cycles]

        # 矛盾环优先保留；持续性问题环按记忆数降序保留 Top-N
        reports = []
        seen_files = set()
        contradiction = [r for r in classified if r.cycle_type == "contradiction"]
        recurring = [r for r in classified if r.cycle_type == "recurring_issue"]
        recurring.sort(key=lambda r: (len(set(r.memories)), r.confidence), reverse=True)

        for r in contradiction + recurring[:6]:
            key = frozenset(r.memories)
            if key in seen_files:
                continue  # 同组记忆不重复报告
            seen_files.add(key)
            reports.append(r)

        # 分配 ID + LLM 描述（只对最终报告，量可控）
        for idx, report in enumerate(reports):
            report.cycle_id = f"C{idx + 1:03d}"
            report.description = self._describe_cycle(report, mems)
        timings["classify"] = time.time() - t4

        timings["total"] = time.time() - t0

        # 持久化
        self._save_report(reports)

        return {
            "cycles": [self._to_dict(r) for r in reports],
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "timings": {k: round(v, 3) for k, v in timings.items()},
        }

    # ── 建图 ────────────────────────────────

    def _add_cooccurrence_edges(self, G, mems):
        """共现边：共享实体的记忆相连（无向→双向）"""
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                shared = set(mems[i]["entities"]) & set(mems[j]["entities"])
                if shared:
                    G.add_edge(i, j, type="cooccurrence", entities=list(shared))
                    G.add_edge(j, i, type="cooccurrence", entities=list(shared))

    def _add_temporal_edges(self, G, mems):
        """时间先后边：有日期的相邻记忆早→晚连有向边"""
        dated = [(i, mems[i]["date"]) for i in range(len(mems))
                 if mems[i]["date"] is not None]
        dated.sort(key=lambda x: x[1])
        for k in range(len(dated) - 1):
            i, _ = dated[k]
            j, _ = dated[k + 1]
            G.add_edge(i, j, type="temporal")

    def _add_semantic_edges(self, G, mems, vectors):
        """语义相似边：余弦相似度 > 阈值（双向）"""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vectors / norms
        sim = vecs @ vecs.T
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                if sim[i][j] > self.similarity_threshold:
                    G.add_edge(i, j, type="semantic", weight=float(sim[i][j]))
                    G.add_edge(j, i, type="semantic", weight=float(sim[i][j]))

    # ── 分类 ────────────────────────────────

    def _classify_cycle(self, cycle: List[int], mems: List[dict]) -> CycleReport:
        """语义规则 + 几何信号分类：矛盾环 vs 持续性问题环

        几何信号（混合曲率）：环内记忆的 Poincaré 范数跨度。
        范数小 = 近球心 = 抽象陈述（如“说没事”），范数大 = 近球面 = 具体事实
        （如“血糖偏高”）。跨层级的环（跨度大）是更强的一级矛盾证据 ——
        正曲率闭合回路 × 负曲率层级交叉。
        """
        cyc_mems = [mems[i] for i in cycle]
        entities_in_cycle = set()
        for m in cyc_mems:
            entities_in_cycle.update(m["entities"])

        concepts = [m["concept"] for m in cyc_mems if m["concept"]]

        # 几何信号：环内范数跨度
        norms_in_cycle = [m["norm"] for m in cyc_mems]
        norm_span = max(norms_in_cycle) - min(norms_in_cycle)
        cross_level = norm_span >= 0.30

        # 矛盾环：存在「健康隐瞒/隐瞒」类 concept + 「身体不适/健康问题/状态」类 concept，
        #          且共享实体
        contradiction_keywords = ["隐瞒", "没事", "隐藏", "不想让他们担心", "不敢说"]
        issue_keywords = ["身体不适", "健康问题", "疼", "不适", "疾病", "问题", "异常"]

        has_hiding = any(
            c and any(k in c for k in contradiction_keywords) for c in concepts
        ) or any(
            m and any(k in m["text"] for k in contradiction_keywords)
            for m in cyc_mems
        )
        has_issue = any(
            c and any(k in c for k in issue_keywords) for c in concepts
        ) or any(
            m and any(k in m["text"] for k in ["疼", "痛", "不适", "难受", "异常", "高"])
            for m in cyc_mems
        )

        if has_hiding and has_issue:
            # 跨层级矛盾 = 更强的证据：抽象陈述与具体事实冲突
            confidence = 0.90 if cross_level else 0.85
            return CycleReport(
                cycle_id="",
                cycle_type="contradiction",
                entities=sorted(entities_in_cycle),
                memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
                confidence=confidence,
                norm_span=round(norm_span, 4),
                cross_level=cross_level,
            )

        # 持续性问题环：共享实体 + 时间跨度 > 阈值 + 涉及身体不适
        span = self._cycle_span_days(cyc_mems)
        if span >= self.recurring_min_span_days and (
            has_issue or len(cyc_mems) >= 3
        ):
            return CycleReport(
                cycle_id="",
                cycle_type="recurring_issue",
                entities=sorted(entities_in_cycle),
                memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
                confidence=0.75,
                norm_span=round(norm_span, 4),
                cross_level=cross_level,
            )

        # 兜底：普通循环
        return CycleReport(
            cycle_id="",
            cycle_type="recurring_issue",
            entities=sorted(entities_in_cycle),
            memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
            confidence=0.5,
            norm_span=round(norm_span, 4),
            cross_level=cross_level,
        )

    def _cycle_span_days(self, cyc_mems: List[dict]) -> int:
        """环内记忆的时间跨度（天）"""
        dates = [m["date"] for m in cyc_mems if m["date"] is not None]
        if len(dates) < 2:
            return 0
        return (max(dates) - min(dates)).days

    # ── LLM 描述（三级降级） ────────────────

    def _describe_cycle(self, report: CycleReport, mems: List[dict]) -> str:
        """生成自然语言描述（三级降级，LLM 只是锦上添花）"""
        # 第 1 级：LLM
        try:
            prompt = self._build_description_prompt(report, mems)
            for attempt in range(2):
                try:
                    resp = httpx.post(
                        f"{cfg_ollama.host}/api/generate",
                        json={
                            "model": self.label_model,
                            "prompt": prompt,
                            "stream": False,
                            "options": {"temperature": 0.3, "num_predict": 120},
                        },
                        timeout=30,
                    )
                    resp.raise_for_status()
                    desc = resp.json().get("response", "").strip()
                    if desc:
                        return desc
                except Exception:
                    if attempt == 0:
                        continue
            logger.warning("LLM cycle description failed, fallback to template")
        except Exception as e:
            logger.warning(f"LLM cycle description error: {e}")

        # 第 2 级：规则拼接模板
        etype = "矛盾环" if report.cycle_type == "contradiction" else "持续性问题环"
        ents = "、".join(report.entities[:5])
        files = "、".join(report.memories[:5])
        return f"{etype}: 实体「{ents}」涉及记忆 {files}"

    def _build_description_prompt(self, report, mems) -> str:
        """构造 LLM 描述 prompt"""
        cyc_texts = []
        for f in report.memories:
            for m in mems:
                if m["file"] == f:
                    cyc_texts.append(f"{f}: {m['text'][:200]}")
        etype_cn = "矛盾关系" if report.cycle_type == "contradiction" else "持续性问题"
        return (
            "你是慢病监护记忆系统。下面的记忆之间检测到一个" + etype_cn + "。\n"
            f"实体: {'、'.join(report.entities)}\n"
            "涉及记忆:\n" + "\n".join(cyc_texts) + "\n\n"
            "请用 1-2 句中文自然语言描述这个关系（说明矛盾点或持续性问题）。\n"
            "描述："
        )

    # ── 辅助 ────────────────────────────────

    def _extract_date(self, sphere):
        """从 source_file 或 created_at 提取日期，返回 datetime 或 None"""
        from datetime import datetime
        src = getattr(sphere, "source_file", "") or ""
        m = re.search(r"(20\d{2})[-/](\d{1,2})[-/](\d{1,2})", src)
        if m:
            try:
                return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass
        m = re.search(r"(\d{1,2})-(\d{1,2})", src)
        if m:
            try:
                return datetime(2026, int(m.group(1)), int(m.group(2)))
            except ValueError:
                pass
        created = getattr(sphere, "created_at", "") or ""
        if created:
            try:
                return datetime.fromisoformat(created[:10])
            except (ValueError, TypeError):
                pass
        return None

    def _collect_vectors(self, spheres, faiss_store, registry):
        if faiss_store is None or registry is None:
            return None
        vecs = []
        for s in spheres:
            fid = registry.faiss_id(s.id)
            if fid is not None and fid in getattr(faiss_store, "_vectors", {}):
                vecs.append(faiss_store._vectors[fid])
        if not vecs:
            return None
        return np.stack(vecs, axis=0)

    def _to_dict(self, r: CycleReport) -> dict:
        return {
            "cycle_id": r.cycle_id,
            "cycle_type": r.cycle_type,
            "entities": r.entities,
            "memories": r.memories,
            "description": r.description,
            "confidence": r.confidence,
            "norm_span": r.norm_span,
            "cross_level": r.cross_level,
        }

    def _save_report(self, reports: List[CycleReport]):
        path = Path(cfg_paths.clusters_dir if hasattr(cfg_paths, "clusters_dir")
                    else str(Path(cfg_paths.spheres_data).parent.parent / "clusters"))
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        out = {
            "version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cycles": [self._to_dict(r) for r in reports],
        }
        with open(path / CYCLES_FILE, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved cycle report → {path / CYCLES_FILE}")
