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
       · contradiction      — 跨日矛盾环（"说没事" vs 另一天的事实）
       · downplaying        — 同天淡化（同一天既说"没事"又有不适；弱证据）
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
import networkx as nx

from config import ollama as cfg_ollama
from config import paths as cfg_paths

# ★ 2026-09-19：矛盾环描述必须过**动机判断词闸门**。
#   实测踩过：09-01 那批 qwen2.5:7b 生成的描述写着「她仍然隐瞒了膝盖疼痛的情况」，
#   而 `/demo` 会把 `description` 直接渲染给评委看 —— 与项目红线
#   「只陈述自述与记录不一致这一事实，不判断老人为什么没说」正面冲突。
#   同一个坑在概念标签上也有过，两处共用同一模块，改口径只需改那一处。
from relation_layer.motive_guard import sanitize_text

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

# ──────────────────────────────────────────────
# 说话人归属（speaker attribution）—— 2026-09-09
# ──────────────────────────────────────────────
# 为什么必须有：记忆里到处是**旁人**的内容（"楼下老李血糖也高"、"邻居张阿姨说她膝盖疼"）。
# 不做归属，这些词会被当成**老人本人**的症状/否认证据 —— 实测这是假阳性的唯一来源
# （消融：关掉干扰记忆后，过度介入率 0.067 → 0.000）。
#
# 判定规则（按位置，不靠语义模型，可解释可复现）：
#   在同一片段内，若「旁人」出现在**症状/否认词之前**，且老人自称没有出现得更早，
#   则该词归属旁人 → 剔除。
#
# 注意两个**不能**进"旁人"表的类：
#   · 家人/家属/医生/护士 —— 他们说的是**老人**的情况（"医生说偏高"是老人的事实）
#   · 电视/广播 —— 无关内容，但它们不含症状词时本就不影响
THIRD_PARTY_ACTORS = [
    # 邻里
    "老李", "老张", "老王", "老刘", "老陈", "老赵", "老孙", "老周",
    "张阿姨", "李阿姨", "王阿姨", "刘阿姨", "阿姨", "大爷", "大妈",
    "邻居", "隔壁", "楼下", "楼上", "对门", "街坊",
    # 亲属（他们自己的状况，不是老人的）
    "老伴", "儿子", "女儿", "孙子", "孙女", "外孙", "外孙女",
    "儿媳", "女婿", "姑爷", "兄弟", "姐妹", "亲戚", "保姆",
]
# 自我指称：出现这些说明该片段讲的是**老人本人**
SELF_REFS = ["爷爷", "奶奶", "老人", "老爷子", "老太太", "患者", "本人", "自己", "我"]

# 片段切分：句末标点 + 全角/半角分隔
_SEG_SPLIT = re.compile(r"[。！？!?；;\n\r　]+")


def _first_pos(text: str, terms) -> int:
    """任一 term 在 text 中最早的起始位置；都没有则返回 -1。"""
    best = -1
    for t in terms:
        i = text.find(t)
        if i >= 0 and (best < 0 or i < best):
            best = i
    return best


def self_attributed_text(text: str) -> str:
    """只保留**归属为老人本人**的片段，剔除旁人内容。

    用于两处（都必须做，否则仍会串味）：
      · 症状/否认词判定（`_is_hiding` / `_is_issue`）
      · **实体抽取**（否则"张阿姨的膝盖"会和"老人的膝盖"连成一条共现边 → 伪矛盾环）

    例：
      "楼下老李血糖也高"        → 剔除（老李的症状）
      "邻居张阿姨说她膝盖疼"    → 剔除
      "爷爷说：膝盖没事"        → 保留
      "家人观察：膝盖还肿着"    → 保留（家人是在记录**老人**）
      "医生说血糖偏高"          → 保留（医生说的是**老人**）
      "儿子说带我去查膝盖疼"    → 保留（"我"在症状词之前 → 讲的是老人）
    """
    if not text:
        return ""
    kept: list[str] = []
    for seg in _SEG_SPLIT.split(text):
        if not seg:
            continue
        t_pos = _first_pos(seg, THIRD_PARTY_ACTORS)
        s_pos = _first_pos(seg, SELF_REFS)
        # 无旁人 → 保留；有自称且不比旁人晚 → 保留（讲的是老人）
        if t_pos < 0 or (s_pos >= 0 and s_pos <= t_pos):
            kept.append(seg)
            continue
        # 旁人出现得更早：只保留自称之后的部分（可能是"我要带他去看"之类）
        if s_pos > t_pos:
            kept.append(seg[s_pos:])
        # 纯旁人片段 → 整段丢弃
    return "　".join(kept)


def extract_entities(text: str, attributed_only: bool = False) -> List[str]:
    """垂直规则抽取实体：身体部位 + 行为 + 状态词 + 时间

    Args:
        attributed_only: True 时只从"归属为老人本人"的片段抽实体。
            关系层默认开启（见 CycleDetector.speaker_attribution），
            避免"旁人的膝盖"和"老人的膝盖"连成共现边。
    """
    if attributed_only:
        text = self_attributed_text(text)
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
    """单个检测到的循环关系。

    cycle_type 三档（2026-09-09 起）：
      · contradiction  —— 跨日隐瞒型矛盾（强证据，可驱动介入升级）
      · downplaying    —— 同天淡化（弱证据：同一天既说"没事"又有不适记录。
                          不推断动机，不驱动升级，仅作佐证/复核）
      · recurring_issue—— 持续性问题环（跨多天同一实体未好转）
    """
    cycle_id: str
    cycle_type: str                     # contradiction | downplaying | recurring_issue
    entities: List[str] = field(default_factory=list)
    memories: List[str] = field(default_factory=list)   # source_file 列表
    description: str = ""               # LLM 描述（可空）
    confidence: float = 0.0
    norm_span: float = 0.0              # 环内 Poincaré 范数跨度（跨层级证据）
    cross_level: bool = False           # 是否跨层级（范数跨度 >= 0.30）
    span_days: int = 0                  # 环内跨日跨度（证据时间延伸）


# ──────────────────────────────────────────────
# 循环检测器
# ──────────────────────────────────────────────

class CycleDetector:
    def __init__(
        self,
        similarity_threshold: float = 0.85,
        recurring_min_span_days: int = 3,
        contradiction_min_span_days: int = 1,
        contradiction_span_mode: str = "evidence_pair",
        cooccurrence_max_entity_spread: Optional[float] = 0.6,
        max_cycle_length: Optional[int] = 6,
        max_cycles: int = 200_000,
        speaker_attribution: bool = True,
        label_model: Optional[str] = None,
    ):
        self.similarity_threshold = similarity_threshold
        self.recurring_min_span_days = recurring_min_span_days
        # ★ 假阳性控制（2026-09-09）：矛盾环"跨日硬门槛"。
        #   单日单次冲突（span_days=0）不构成矛盾环 —— 避免把"一次正常波动 + 一句话"
        #   误判为"刻意隐瞒"。这是硬约束，不是置信度加分项。
        self.contradiction_min_span_days = contradiction_min_span_days
        # ★★ 门槛粒度（2026-09-09 合成基准发现的缺陷修复）：
        #   "cycle"        = 旧行为：用**整个环**的记忆时间跨度判跨日；
        #   "evidence_pair"= 修正：用**隐瞒记忆 × 事实记忆**两两之间的跨度判跨日。
        #
        #   为什么必须修：环里只要混进任意一条更早的记忆，整环跨度就 > 0，
        #   于是"同一天说了没事+测出偏高"照样被判矛盾环 —— 门槛形同虚设。
        #   实测（合成基准，单日冲突场景）：旧粒度产生 275 个假阳性环，修正后为 0。
        #   默认已切换为 "evidence_pair"；传 "cycle" 可回到旧行为。
        self.contradiction_span_mode = contradiction_span_mode

        # ★★ 规模治理（2026-09-09）：`nx.simple_cycles` 枚举**全部**简单环，
        #   环数量随记忆条数近似指数增长。实测（合成语料、共现+时序边）：
        #     5 条记忆 → 84 环 / 0.001s；8 条 → 16,064 / 0.012s；
        #     9 条 → 125,664 / 0.094s；10 条 → >400,000 / >0.3s（仍在涨）。
        #   糖监护语料几乎每条记忆都含「血糖」→ 共现图趋近完全图，是主因。
        #
        #   两道治理（可分别关闭以复现旧行为）：
        #   ① cooccurrence_max_entity_spread：**泛化实体不建共现边**。
        #      在超过该比例记忆中都出现的实体，区分度为零（IDF≈0），
        #      让它建边只会制造完全图。项目 ConnectionConfig 已有同类先例
        #      （role_bridge_max_entity_spread）。None = 关闭（旧行为）。
        #   ② max_cycle_length：环长上限。矛盾环语义上只需要"两条记忆能互相到达"，
        #      长环是组合噪声。None = 不限（旧行为）。
        #
        #   真实数据回归验证（8 球体、26 个矛盾环）：
        #     现状 16,064 环/26 矛盾 → IDF@0.6 1,618 环/26 矛盾
        #     → IDF@0.6+环长6 1,000 环/26 矛盾（结论不变，枚举降 16×）。
        #     IDF@0.4 会掉到 19 矛盾 → 阈值 0.6 是实测最优。
        self.cooccurrence_max_entity_spread = cooccurrence_max_entity_spread
        self.max_cycle_length = max_cycle_length
        # ③ 兜底安全阀：任何情况下都不允许检测器把机器跑死
        self.max_cycles = max_cycles
        self.truncated = False          # 上一次 run 是否因安全阀截断

        # ★★ 说话人归属（2026-09-09）：剔除"旁人"的症状/否认/实体。
        #   为什么必须做：记忆里到处是旁人的内容（"楼下老李血糖也高"、
        #   "邻居张阿姨说她膝盖疼"）。不做归属，它们会被当成**老人本人**的证据。
        #   实测（合成基准消融）：关掉干扰记忆后过度介入率 0.067 → 0.000 ——
        #   即**噪声是唯一的过报来源**。False = 关闭（旧行为，便于 A/B）。
        self.speaker_attribution = speaker_attribution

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
            ents = extract_entities(
                s.text, attributed_only=self.speaker_attribution)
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
        G = nx.DiGraph()
        for i, m in enumerate(mems):
            G.add_node(i, **m)
        self._add_cooccurrence_edges(G, mems)
        self._add_temporal_edges(G, mems)
        if vectors is not None:
            self._add_semantic_edges(G, mems, vectors)
        timings["graph"] = time.time() - t2

        # ── 4. 环枚举（SCC 预筛 + 环长上限 + 安全阀）──
        t3 = time.time()
        raw_cycles = self._enumerate_cycles(G)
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
        # 注：_classify_cycle 对"未过硬门槛"（如单日冲突）返回 None，此处过滤。
        classified = [c for c in (self._classify_cycle(c, mems)
                                  for c in dedup_cycles) if c is not None]

        # 矛盾环优先保留；同天淡化其次；持续性问题环按记忆数降序保留 Top-N
        reports = []
        seen_files = set()
        contradiction = [r for r in classified if r.cycle_type == "contradiction"]
        downplaying = [r for r in classified if r.cycle_type == "downplaying"]
        recurring = [r for r in classified if r.cycle_type == "recurring_issue"]
        recurring.sort(key=lambda r: (len(set(r.memories)), r.confidence), reverse=True)

        for r in contradiction + downplaying[:6] + recurring[:6]:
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
        """共现边：共享实体（**剔除泛化实体**）的记忆相连。

        ★ 2026-09-09：泛化实体（在超过 `cooccurrence_max_entity_spread` 比例的记忆中
        都出现的实体，如糖监护语料里的「血糖」）区分度为零，让它建边会把图变成
        完全图 —— 环数量随即组合爆炸。剔除后真实数据结论不变、枚举量降 16×。
        """
        n = len(mems)
        common = self._generalized_entities(mems)
        for i in range(n):
            for j in range(i + 1, n):
                shared = (set(mems[i]["entities"])
                          & set(mems[j]["entities"])) - common
                if shared:
                    G.add_edge(i, j, type="cooccurrence", entities=list(shared))
                    G.add_edge(j, i, type="cooccurrence", entities=list(shared))

    def _generalized_entities(self, mems: List[dict]) -> set:
        """识别"泛化实体"（IDF≈0）：在过多记忆中都出现的实体。

        Args:
            mems: 记忆列表
        Returns:
            泛化实体集合；`cooccurrence_max_entity_spread=None` 时返回空集（旧行为）
        """
        spread = self.cooccurrence_max_entity_spread
        n = len(mems)
        if spread is None or n == 0:
            return set()
        from collections import Counter
        cnt = Counter()
        for m in mems:
            for e in set(m["entities"]):
                cnt[e] += 1
        common = {e for e, c in cnt.items() if c / n > spread}
        if common:
            logger.info("泛化实体(出现率>%.2f)不参与建边: %s",
                        spread, sorted(common))
        return common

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

    # ── 证据强度评分（confidence 的可复现定义）──────────
    # 说明：confidence 不是"神秘概率"，而是**证据强度评分**（0~0.95，封顶）。
    # 每个增量都对应一个有名字的结构信号，公式明确、可复现、可写进论文/文档。
    # 参考：memory/DECISIONS.md D-20260905-11。
    @staticmethod
    def _evidence_conf(
        has_hiding: bool,
        has_issue: bool,
        cross_level: bool,
        n_memories: int,
        span_days: int,
    ) -> float:
        # 语义矛盾(基础)：必须同时有"隐瞒陈述"与"具体事实"才构成矛盾环
        if not (has_hiding and has_issue):
            return 0.0
        # 证据强度(连续、可复现，0~0.95)：
        conf = 0.35                              # "隐瞒×事实"共存 = 弱矛盾基础
        conf += 0.20 if cross_level else 0       # 几何: 抽象陈述×具体事实跨层级冲突
        conf += 0.08 * min(max(n_memories, 1), 3)  # 环内独立证据条数 (<=+0.24)
        conf += 0.05 * min(max(span_days, 0), 3)   # 跨日跨度 (<=+0.15)
        return round(min(conf, 0.95), 3)

    def _classify_cycle(self, cycle: List[int], mems: List[dict]) -> Optional[CycleReport]:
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

        # 几何信号：环内范数跨度
        norms_in_cycle = [m["norm"] for m in cyc_mems]
        norm_span = max(norms_in_cycle) - min(norms_in_cycle)
        cross_level = norm_span >= 0.30

        # 矛盾环：存在「健康隐瞒/隐瞒」类 concept + 「身体不适/健康问题/状态」类 concept，
        #          且共享实体
        contradiction_keywords = ["隐瞒", "没事", "隐藏", "不想让他们担心", "不敢说"]
        issue_keywords = ["身体不适", "健康问题", "疼", "不适", "疾病", "问题", "异常"]
        _ISSUE_TEXT = ["疼", "痛", "不适", "难受", "异常", "高"]

        # 逐条判定「隐瞒陈述」/「客观事实」，供两种门槛粒度共用。
        # ★ 归属过滤：只看**归属为老人本人**的片段 —— 旁人的症状/否认不算数。
        def _own_text(m) -> str:
            return (self_attributed_text(m["text"])
                    if self.speaker_attribution else m["text"])

        def _is_hiding(m) -> bool:
            if m["concept"] and any(k in m["concept"] for k in contradiction_keywords):
                return True
            return any(k in _own_text(m) for k in contradiction_keywords)

        def _is_issue(m) -> bool:
            if m["concept"] and any(k in m["concept"] for k in issue_keywords):
                return True
            return any(k in _own_text(m) for k in _ISSUE_TEXT)

        has_hiding = any(_is_hiding(m) for m in cyc_mems)
        has_issue = any(_is_issue(m) for m in cyc_mems)

        if has_hiding and has_issue:
            # 矛盾环：语义(隐瞒×事实) + 几何(跨层级范数) + 证据量 → 证据强度评分
            span_days = self._contradiction_span(cyc_mems, _is_hiding, _is_issue)

            # ★ 假阳性控制硬门槛（2026-09-09）：
            #   矛盾环（contradiction）必须"跨多天"——单日/单次冲突**不得推断为隐瞒**。
            if span_days < self.contradiction_min_span_days:
                # ★★ 2026-09-09 修正：不再直接丢弃，而是降级为 `downplaying`（同天淡化）。
                #
                #   为什么改：真实语料里"同一天说没事 + 当天记录显示不适"**是真实信号**
                #   而非纯噪声。实例（local-kb 真实数据 2026-08-22_身体.md）：
                #     「今天其实不太舒服，膝盖有点疼……跟医生说"没事，就是有点疼"」
                #   老人对医生淡化了症状，日记却如实记着——这正是系统要找的东西。
                #   旧行为把它和"当天一次正常波动+一句话"一起丢掉，**信息损失**。
                #
                #   新行为：显式区分两种证据强度，都不丢：
                #     · contradiction —— 跨日隐瞒（强）：下游可据此升级介入；
                #     · downplaying   —— 同天淡化（弱）：单独不足以推断隐瞒，
                #                        但可作佐证/供人工与后续复核。
                #   这样"不推断动机"的伦理约束仍然守住（弱信号不驱动升级），
                #   同时不再把真实信号直接扔掉。
                logger.info(
                    "证据对跨度 %d 天 < %d（粒度=%s）→ 降级为 downplaying（同天淡化），"
                    "不按矛盾环处理，但保留为弱证据",
                    span_days, self.contradiction_min_span_days,
                    self.contradiction_span_mode)
                return CycleReport(
                    cycle_id="",
                    cycle_type="downplaying",
                    entities=sorted(entities_in_cycle),
                    memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
                    confidence=self._downplaying_conf(
                        cross_level=cross_level, n_memories=len(cyc_mems)),
                    norm_span=round(norm_span, 4),
                    cross_level=cross_level,
                    span_days=span_days,
                )

            confidence = self._evidence_conf(
                has_hiding, has_issue, cross_level,
                n_memories=len(cyc_mems), span_days=span_days,
            )
            return CycleReport(
                cycle_id="",
                cycle_type="contradiction",
                entities=sorted(entities_in_cycle),
                memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
                confidence=confidence,
                norm_span=round(norm_span, 4),
                cross_level=cross_level,
                span_days=span_days,
            )

        # 持续性问题环：共享实体 + 时间跨度 > 阈值 + 涉及身体不适
        span = self._cycle_span_days(cyc_mems)
        if span >= self.recurring_min_span_days and (
            has_issue or len(cyc_mems) >= 3
        ):
            # 持续问题环 = 低一档证据(无"隐瞒矛盾"，只是问题反复)
            conf = 0.30 + (0.15 if has_issue else 0.05)
            conf += 0.05 * min(len(cyc_mems), 3)
            conf += 0.05 * min(span, 3)
            return CycleReport(
                cycle_id="",
                cycle_type="recurring_issue",
                entities=sorted(entities_in_cycle),
                memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
                confidence=round(min(conf, 0.95), 3),
                norm_span=round(norm_span, 4),
                cross_level=cross_level,
                span_days=span,
            )

        # 兜底：普通循环
        return CycleReport(
            cycle_id="",
            cycle_type="recurring_issue",
            entities=sorted(entities_in_cycle),
            memories=list(dict.fromkeys(m["file"] for m in cyc_mems)),
            confidence=0.25,
            norm_span=round(norm_span, 4),
            cross_level=cross_level,
            span_days=self._cycle_span_days(cyc_mems),
        )

    def _enumerate_cycles(self, G) -> List[List[int]]:
        """枚举图中的简单环（SCC 预筛 + 环长上限 + 安全阀）。

        为什么不能直接 `nx.simple_cycles(G)`：环数量随节点数近似指数增长，
        糖监护语料几乎每条记忆都含同一批泛化实体 → 共现图趋近完全图。
        实测单患者：8 条记忆 16,064 环；10 条 >400,000 环（仍在涨）。
        记忆一多，检测器会直接把机器跑死 —— 这是"能不能放长历史 / 能不能上端侧"
        的硬约束。

        三道治理：
          1. **SCC 预筛**（线性）：环只可能存在于强连通分量内部，
             稀疏图（真实生产数据的常见形态）上可跳过绝大多数节点。
          2. **环长上限** `max_cycle_length`：矛盾环语义上只需要两条记忆互相可达，
             长环是组合噪声（实测环长从 8 限到 6，环数降一个数量级）。
          3. **安全阀** `max_cycles`：无论如何不把机器跑死；触发时置 `self.truncated`
             并告警，调用方可据此判断结果是否完整。
        """

        cycles: List[List[int]] = []
        self.truncated = False
        limit = self.max_cycles if self.max_cycles and self.max_cycles > 0 else None

        for comp in nx.strongly_connected_components(G):
            if len(comp) < 2:
                continue        # 单点分量里不可能有长度≥2 的环
            sub = G.subgraph(comp)
            it = (nx.simple_cycles(sub, length_bound=self.max_cycle_length)
                  if self.max_cycle_length else nx.simple_cycles(sub))
            for c in it:
                cycles.append(c)
                if limit and len(cycles) >= limit:
                    self.truncated = True
                    logger.warning(
                        "环枚举触发安全阀 max_cycles=%d，结果可能不完整"
                        "（建议检查 cooccurrence_max_entity_spread / max_cycle_length）",
                        limit)
                    return cycles
        return cycles

    @staticmethod
    def _downplaying_conf(cross_level: bool, n_memories: int) -> float:
        """同天淡化（downplaying）的证据强度：**刻意低一档**。

        语义：同一天既说"没事"又记录到不适 —— 可能是淡化，也可能只是当天波动。
        无法区分，所以只给弱证据分（上限 0.45），确保它：
          · 不单独构成"隐瞒"判断（不驱动介入升级）；
          · 但仍被记录，可与其他信号叠加、可供人工复核。
        """
        conf = 0.20
        conf += 0.08 if cross_level else 0.0
        conf += 0.05 * min(max(n_memories, 1), 3)
        return round(min(conf, 0.45), 3)

    def _cycle_span_days(self, cyc_mems: List[dict]) -> int:
        """环内记忆的时间跨度（天）"""
        dates = [m["date"] for m in cyc_mems if m["date"] is not None]
        if len(dates) < 2:
            return 0
        return (max(dates) - min(dates)).days

    def _contradiction_span(self, cyc_mems: List[dict],
                            is_hiding, is_issue) -> int:
        """矛盾环的"跨日"口径（两种粒度）。

        "cycle"         : 整环记忆的时间跨度（旧行为，向后兼容）。
        "evidence_pair" : **隐瞒记忆 × 事实记忆**两两之间的最大跨度（修正）。

        修正理由：矛盾的本质是「某天的隐瞒陈述」与「另一天的客观事实」冲突。
        用整环跨度会被环内任意一条更早/更晚的记忆"稀释"——
        同一天说没事+测出偏高，只要环里混进别的日期，跨度就 > 0，
        门槛等于失效。按证据对计算才真正拦住"单日冲突"。
        """
        if self.contradiction_span_mode != "evidence_pair":
            return self._cycle_span_days(cyc_mems)

        h = [m["date"] for m in cyc_mems if m["date"] is not None and is_hiding(m)]
        i = [m["date"] for m in cyc_mems if m["date"] is not None and is_issue(m)]
        if not h or not i:
            return 0
        return max(abs((a - b).days) for a in h for b in i)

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
                        # ★ 闸门：描述里不得对当事人动机下判断（逐词改写为事实表述）
                        return sanitize_text(desc)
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
        # 模板本身中性，仍过闸门（实体/文件名可能带进原话里的词）
        return sanitize_text(f"{etype}: 实体「{ents}」涉及记忆 {files}")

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
            "★ 只描述**可观察到的事实**：哪一天说了什么、哪一天的记录显示了什么、"
            "两者如何不一致。\n"
            "★ **不得对本人的动机、品性或诚信作任何判断**。\n"
            "  禁止出现：隐瞒、说谎、撒谎、骗人、嘴硬、掩饰、狡辩、故意、存心、不老实。\n"
            "  正例：『8月22日自述膝盖没事，但当日记录显示疼痛并减少了运动量』\n"
            "  反例：『她隐瞒了膝盖疼痛』（在说本人有意不说 —— 系统无从知道，也无权判断）\n"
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
            # ★ 2026-09-09 证据融合：span_days 之前未导出，导致下游（决策层）
            #   无法把"跨日跨度"用进证据链。这里补齐，供 fusion 一级计分节点消费。
            "span_days": r.span_days,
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
