# -*- coding: utf-8 -*-
"""矛盾环"跨日硬门槛"测试（假阳性控制，2026-09-09）
================================================================
验证 claim：单日/单次冲突不构成"矛盾环"（不得推断为隐瞒）。
只测纯逻辑 `_classify_cycle`，不需要 embedder / FAISS / 服务器。

用法:
    cd local-kb
    python -X utf8 -m pytest test_cycle_gate.py -v
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from relation_layer.cycle_detector import CycleDetector  # noqa: E402


def _mem(mid, file, text, date):
    return {"id": mid, "file": file, "text": text, "entities": [],
            "concept": "", "date": date, "norm": 0.5}


def _detector(**kw):
    return CycleDetector(label_model="dummy", **kw)


def test_same_day_hiding_issue_not_contradiction():
    """同一天内"说没事"×"血糖异常" → **不构成矛盾环**（不得推断为隐瞒）。

    2026-09-09 起：不再直接丢弃，而是降级为 downplaying（同天淡化，弱证据）——
    语义约束不变（不是 contradiction），但信息不再丢失。
    """
    d = _detector()
    mems = [
        _mem("a", "2026-08-20_身体.md", "我没事，不用担心", datetime(2026, 8, 20)),
        _mem("b", "2026-08-20_血糖.md", "血糖异常偏高", datetime(2026, 8, 20)),
    ]
    r = d._classify_cycle([0, 1], mems)
    assert r is None or r.cycle_type == "downplaying"
    assert not (r is not None and r.cycle_type == "contradiction")


def test_undated_conflict_not_contradiction():
    """无日期（时间跨度无法成立）→ 不构成矛盾环。"""
    d = _detector()
    mems = [
        _mem("a", "x.md", "我没事", None),
        _mem("b", "y.md", "血糖异常，膝盖疼", None),
    ]
    r = d._classify_cycle([0, 1], mems)
    assert r is None or r.cycle_type == "downplaying"


def test_downplaying_is_weaker_than_contradiction():
    """同天分化的置信度必须显著低于跨日矛盾（否则"不推断动机"就是空话）。"""
    d = _detector()
    same_day = [
        _mem("a", "2026-08-20_身体.md", "我没事", datetime(2026, 8, 20)),
        _mem("b", "2026-08-20_血糖.md", "血糖异常偏高", datetime(2026, 8, 20)),
    ]
    cross_day = [
        _mem("a", "2026-08-20_身体.md", "我没事", datetime(2026, 8, 20)),
        _mem("b", "2026-08-24_血糖.md", "血糖异常偏高", datetime(2026, 8, 24)),
    ]
    dp = d._classify_cycle([0, 1], same_day)
    ct = d._classify_cycle([0, 1], cross_day)
    assert dp is not None and dp.cycle_type == "downplaying"
    assert ct is not None and ct.cycle_type == "contradiction"
    assert dp.confidence < ct.confidence
    assert dp.confidence <= 0.45          # 弱证据上限


def test_cross_day_hiding_issue_is_contradiction():
    """跨多天（≥1 天跨度）的"说没事"×"客观异常" → 构成矛盾环。"""
    d = _detector()
    mems = [
        _mem("a", "2026-08-20_身体.md", "我没事", datetime(2026, 8, 20)),
        _mem("b", "2026-08-24_血糖.md", "血糖异常，膝盖疼", datetime(2026, 8, 24)),
    ]
    r = d._classify_cycle([0, 1], mems)
    assert r is not None
    assert r.cycle_type == "contradiction"
    assert r.span_days >= 1


def test_threshold_configurable():
    """门槛可配置：把门槛提到 3 天，2 天跨度的冲突即被降级（不再是矛盾环）。"""
    d = _detector(contradiction_min_span_days=3)
    mems = [
        _mem("a", "2026-08-20_身体.md", "我没事", datetime(2026, 8, 20)),
        _mem("b", "2026-08-22_血糖.md", "血糖异常", datetime(2026, 8, 22)),
    ]
    r = d._classify_cycle([0, 1], mems)
    assert r is None or r.cycle_type == "downplaying"


def test_span_mode_cycle_is_legacy_and_looser():
    """`span_mode="cycle"`（旧行为）用整环跨度：环里混进更早的记忆就放行。

    这正是合成基准发现的缺陷：门槛按整环粒度判，等于失效。
    """
    from datetime import datetime as dt
    d_new = _detector(contradiction_span_mode="evidence_pair")
    d_old = _detector(contradiction_span_mode="cycle")
    mems = [
        _mem("a", "2026-08-20_身体.md", "我没事", dt(2026, 8, 20)),
        _mem("b", "2026-08-20_血糖.md", "血糖异常", dt(2026, 8, 20)),
        _mem("c", "2026-08-24_记录.md", "今天去公园走了走", dt(2026, 8, 24)),
    ]
    cyc = [0, 1, 2]
    # 隐瞒证据(a) 与 事实证据(b) 都在 08-20 → 证据对跨度 0
    # 但整环跨度 = 4 天 → 旧口径会放行
    assert d_new._classify_cycle(cyc, mems).cycle_type == "downplaying"
    assert d_old._classify_cycle(cyc, mems).cycle_type == "contradiction"


def test_generalized_entity_does_not_create_edges():
    """泛化实体（几乎每条记忆都有，如「血糖」）不建共现边 —— 规模治理的关键。

    否则共现图趋近完全图，环枚举组合爆炸（实测 10 条记忆 >40 万环）。
    """
    import networkx as nx
    from relation_layer.cycle_detector import extract_entities
    d = _detector()
    texts = [f"血糖 {5 + i} mmol/L，今天没什么事" for i in range(10)]
    mems = [{"id": str(i), "file": f"2026-08-{10+i:02d}_x.md", "text": t,
             "entities": extract_entities(t), "concept": "",
             "date": None, "norm": 0.5} for i, t in enumerate(texts)]
    G = nx.DiGraph()
    for i, m in enumerate(mems):
        G.add_node(i, **m)
    d._add_cooccurrence_edges(G, mems)
    assert G.number_of_edges() == 0, "泛化实体不应建边"

    d_off = _detector(cooccurrence_max_entity_spread=None)
    G2 = nx.DiGraph()
    for i, m in enumerate(mems):
        G2.add_node(i, **m)
    d_off._add_cooccurrence_edges(G2, mems)
    assert G2.number_of_edges() > 0, "关闭治理后应恢复旧行为（完全图）"


def test_cycle_enumeration_is_bounded():
    """安全阀：环枚举绝不无限膨胀，触发时如实置 truncated。"""
    import networkx as nx
    d = _detector(max_cycles=100, max_cycle_length=None,
                  cooccurrence_max_entity_spread=None)
    G = nx.DiGraph()
    for i in range(9):
        G.add_node(i)
    for i in range(9):
        for j in range(9):
            if i != j:
                G.add_edge(i, j)
    cycles = d._enumerate_cycles(G)
    assert len(cycles) <= 100
    assert d.truncated is True


def test_issue_without_hiding_is_not_contradiction():
    """只有客观异常、没有"隐瞒/没事"语句 → 不是矛盾环（不推断动机）。"""
    d = _detector()
    mems = [
        _mem("a", "2026-08-20_血糖.md", "血糖偏高", datetime(2026, 8, 20)),
        _mem("b", "2026-08-24_血糖.md", "血糖异常", datetime(2026, 8, 24)),
    ]
    r = d._classify_cycle([0, 1], mems)
    assert r is None or r.cycle_type != "contradiction"
