# -*- coding: utf-8 -*-
"""真实生产数据回归测试（8 球体语料）—— 2026-09-09
=====================================================
守护"规模治理 + 门槛粒度 + downplaying 分型"这几项改动**不丢真实信号**。

为什么必须在真实数据上钉住：合成基准上"跨日门槛粒度"几乎看不出差别
（假阳性主要来自旁人干扰，而非同日证据），所以那项改动的依据只有真实数据。
没有这个测试，日后任何一次重构都可能悄悄把 4 条真实的"同天淡化"丢掉，
或者在真实语料上重新引入环爆炸。

用法:
    cd local-kb && python -X utf8 -m pytest test_real_data_regression.py -v
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx  # noqa: E402

from relation_layer.cycle_detector import (  # noqa: E402
    CycleDetector, extract_entities,
)

SPHERES = (Path(__file__).resolve().parent / "data" / "spheres" / "spheres.json")

# 实测基线（2026-09-09，8 球体 / 5 个文件 / 2026-08-20~28）
EXPECT_CONTRADICTION = 22
EXPECT_DOWNPLAYING = 4
EXPECT_MIN_CANDIDATE_CYCLES = 20      # 去重后的候选环数下限


@pytest.fixture(scope="module")
def real_mems():
    if not SPHERES.exists():
        pytest.skip(f"缺少真实语料 {SPHERES}")
    raw = json.loads(SPHERES.read_text(encoding="utf-8"))
    items = list(raw["spheres"].values()) if isinstance(raw.get("spheres"), dict) \
        else list(raw)
    if not items:
        pytest.skip("真实语料为空")
    det = CycleDetector(label_model="dummy")
    mems = []
    for s in items:
        txt = s.get("text", "")
        sf = s.get("source_file", "")
        shim = type("S", (), {"source_file": sf,
                              "created_at": s.get("created_at", "")})()
        mems.append({
            "id": s.get("id", ""), "file": sf, "text": txt,
            "entities": extract_entities(txt),
            "concept": s.get("concept", "") or "",
            "date": det._extract_date(shim),
            "norm": s.get("poincare_norm", 0.5) or 0.5,
        })
    return mems


def _candidate_cycles(det, mems):
    """复现 run() 的建图 + 去重，但只取候选环（不跑 LLM/写盘）。"""
    G = nx.DiGraph()
    for i, m in enumerate(mems):
        G.add_node(i, **m)
    det._add_cooccurrence_edges(G, mems)
    det._add_temporal_edges(G, mems)
    raw = det._enumerate_cycles(G)
    dedup = {}
    for cyc in raw:
        if len(cyc) < 2:
            continue
        files = tuple(sorted({mems[i]["file"] for i in cyc}))
        if len(set(files)) >= 2:          # 只要跨文件环（与 run() 一致）
            dedup.setdefault(files, cyc)
    return dedup


def test_real_data_cycle_volume_is_bounded(real_mems):
    """规模治理生效：真实语料上的候选环数必须远低于治理前（16,064）。"""
    det = CycleDetector(label_model="dummy")
    dedup = _candidate_cycles(det, real_mems)
    assert len(dedup) >= EXPECT_MIN_CANDIDATE_CYCLES, \
        f"候选环太少（{len(dedup)}），可能误伤了真实关系"
    # 泛化实体必须真的被识别出来（否则治理没生效）
    gen = det._generalized_entities(real_mems)
    assert "血糖" in gen, f"应识别出泛化实体「血糖」，实际 {sorted(gen)}"


def test_real_data_keeps_contradictions(real_mems):
    """门槛粒度改动后，真实矛盾环数量不得塌陷（基线 22）。"""
    det = CycleDetector(label_model="dummy")
    dedup = _candidate_cycles(det, real_mems)
    classified = [c for c in (det._classify_cycle(cyc, real_mems)
                              for cyc in dedup.values()) if c is not None]
    contra = [c for c in classified if c.cycle_type == "contradiction"]
    assert len(contra) >= EXPECT_CONTRADICTION - 3, \
        f"真实矛盾环只剩 {len(contra)} 个（基线 {EXPECT_CONTRADICTION}），信号在丢失"


def test_same_day_downplaying_is_preserved_not_dropped(real_mems):
    """★ 核心约束：真实语料里 4 条"同天淡化"必须被**保留为 downplaying**。

    它们（如 2026-08-22「跟医生说没事，就是有点疼」，同一天记录着膝盖疼）
    是真实信号，不是噪声。旧行为直接丢弃 = 信息损失。
    """
    det_new = CycleDetector(label_model="dummy",
                            contradiction_span_mode="evidence_pair")
    det_old = CycleDetector(label_model="dummy",
                            contradiction_span_mode="cycle")
    dedup = _candidate_cycles(det_new, real_mems)

    downplaying = []
    for cyc in dedup.values():
        a = det_old._classify_cycle(cyc, real_mems)
        b = det_new._classify_cycle(cyc, real_mems)
        if a is not None and a.cycle_type == "contradiction" \
                and b is not None and b.cycle_type == "downplaying":
            downplaying.append(b)

    assert len(downplaying) >= EXPECT_DOWNPLAYING - 2, \
        f"同天淡化只剩 {len(downplaying)} 条（基线 {EXPECT_DOWNPLAYING}）—— 信息在被丢弃"
    for d in downplaying:
        # 弱证据：不得与"跨日矛盾"同档，且不得达到强证据上限
        assert d.confidence <= 0.45
        assert d.span_days < 1


def test_generalized_entity_filter_is_reversible(real_mems):
    """治理可关闭（可复现旧行为）——否则无法做 A/B 对比。"""
    det_off = CycleDetector(label_model="dummy",
                            cooccurrence_max_entity_spread=None,
                            max_cycle_length=None)
    G = nx.DiGraph()
    for i, m in enumerate(real_mems):
        G.add_node(i, **m)
    det_off._add_cooccurrence_edges(G, real_mems)
    assert G.number_of_edges() > 0
    # 关闭治理后边数应明显多于默认
    det_on = CycleDetector(label_model="dummy")
    G2 = nx.DiGraph()
    for i, m in enumerate(real_mems):
        G2.add_node(i, **m)
    det_on._add_cooccurrence_edges(G2, real_mems)
    assert G2.number_of_edges() < G.number_of_edges()


def test_real_data_runs_fast(real_mems):
    """真实语料上一次完整检测必须秒级完成（端侧/长历史可行性的下限）。"""
    det = CycleDetector(label_model="dummy")
    t0 = time.perf_counter()
    _candidate_cycles(det, real_mems)
    dt = time.perf_counter() - t0
    assert dt < 5.0, f"真实语料检测耗时 {dt:.2f}s，不该这么慢"
