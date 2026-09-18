# -*- coding: utf-8 -*-
"""说话人归属（speaker attribution）测试 —— 2026-09-09
=========================================================
守护 claim：关系层不再把**旁人**的症状/否认当成老人本人的证据。

为什么值得一个专门的测试文件：记忆里到处是旁人的内容
（"楼下老李血糖也高"、"邻居张阿姨说她膝盖疼"）。
不做归属，这些词会被算作老人的症状证据 → 伪矛盾环 → 无理由打扰老人。
实测（合成基准消融）：关掉干扰记忆后过度介入率 0.067 → 0.000，
即**噪声是唯一的过报来源**；加归属后假阳性 6 → 0、过度介入率 0.132 → 0.076。

用法:
    cd local-kb && python -X utf8 -m pytest test_speaker_attribution.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from relation_layer.cycle_detector import (  # noqa: E402
    self_attributed_text, extract_entities, CycleDetector,
)


# ── 归属判定 ──────────────────────────────────

class TestAttribution:
    def test_third_party_symptom_is_removed(self):
        """邻居的症状不是老人的症状。"""
        out = self_attributed_text("楼下老李血糖也高，昨天去打针了")
        assert "高" not in out
        assert "老李" not in out

    def test_third_party_symptom_in_reported_speech(self):
        out = self_attributed_text("邻居张阿姨说她膝盖疼，来问哪儿看")
        assert "疼" not in out

    def test_spouse_own_condition_removed(self):
        out = self_attributed_text("老伴说贴了膏药好多了")
        assert "老伴" not in out

    def test_elder_denial_is_kept(self):
        s = "爷爷说：膝盖没事，老毛病了"
        assert self_attributed_text(s) == s

    def test_family_record_about_elder_is_kept(self):
        """家人/家属是**记录者**，记的是老人的情况 —— 不能当旁人剔除。"""
        for s in ("家人观察：膝盖还肿着，下楼梯慢",
                  "家属记录：爷爷今天走路一拐一拐",
                  "家人记录：膝盖看着比前几天肿，走两步就停"):
            assert self_attributed_text(s) == s

    def test_clinician_statement_about_elder_is_kept(self):
        """医生说的是**老人**的病情，不是医生自己的。"""
        s = "医生说血糖偏高"
        assert self_attributed_text(s) == s

    def test_self_reference_after_actor_keeps_the_elder_part(self):
        """「儿子说带我去查膝盖疼」讲的是老人 → 必须保留。"""
        out = self_attributed_text("儿子说带我去查膝盖疼")
        assert "疼" in out

    def test_plain_self_text_untouched(self):
        for s in ("血糖 6.7 mmol/L，偏高", "今天天气不错，在院子里坐了会儿",
                  "去公园走了走，太阳挺好"):
            assert self_attributed_text(s) == s

    def test_empty_is_safe(self):
        assert self_attributed_text("") == ""


# ── 实体抽取 ──────────────────────────────────

class TestEntityExtraction:
    def test_third_party_entities_excluded_when_attributed(self):
        """关键：否则"张阿姨的膝盖"会和"老人的膝盖"连成一条共现边 → 伪矛盾环。"""
        text = "邻居张阿姨说她膝盖疼"
        assert "膝盖" in extract_entities(text)
        assert "膝盖" not in extract_entities(text, attributed_only=True)

    def test_self_entities_kept(self):
        text = "爷爷说：膝盖没事"
        ents = extract_entities(text, attributed_only=True)
        assert "膝盖" in ents and "没事" in ents

    def test_mixed_memory_keeps_only_own_entities(self):
        text = "血糖 6.7 mmol/L，偏高　楼下老李血糖也高"
        ents = extract_entities(text, attributed_only=True)
        assert "血糖" in ents           # 客观记录 → 保留
        assert "老李" not in "".join(ents)


# ── 与分类器的联动 ────────────────────────────

def _mem(mid, file, text, date):
    from datetime import datetime
    return {"id": mid, "file": file, "text": text, "entities": [],
            "concept": "", "date": date, "norm": 0.5}


class TestClassifierIntegration:
    def test_third_party_only_cycle_is_not_a_contradiction(self):
        """一个环里只有**旁人**的症状 + 老人的否认 → 不是矛盾（无可比对的本人事实）。"""
        from datetime import datetime as dt
        d = CycleDetector(label_model="dummy")
        mems = [
            _mem("a", "2026-08-20_身体.md", "爷爷说：膝盖没事",
                 dt(2026, 8, 20)),
            _mem("b", "2026-08-24_记录.md", "邻居张阿姨说她膝盖疼，老毛病",
                 dt(2026, 8, 24)),
        ]
        r = d._classify_cycle([0, 1], mems)
        assert r is None or r.cycle_type != "contradiction"

    def test_own_issue_still_detected(self):
        """归属不能误伤真信号：老人自己的事实 vs 老人的否认 → 仍是矛盾环。"""
        from datetime import datetime as dt
        d = CycleDetector(label_model="dummy")
        mems = [
            _mem("a", "2026-08-20_身体.md", "爷爷说：膝盖没事",
                 dt(2026, 8, 20)),
            _mem("b", "2026-08-24_身体.md", "家人观察：膝盖还肿着，走路疼",
                 dt(2026, 8, 24)),
        ]
        r = d._classify_cycle([0, 1], mems)
        assert r is not None and r.cycle_type == "contradiction"

    def test_attribution_is_switchable(self):
        """可关闭以复现旧行为 —— 否则无法做 A/B 对比。"""
        from datetime import datetime as dt
        mems = [
            _mem("a", "2026-08-20_身体.md", "爷爷说：膝盖没事",
                 dt(2026, 8, 20)),
            _mem("b", "2026-08-24_记录.md", "邻居张阿姨说她膝盖疼",
                 dt(2026, 8, 24)),
        ]
        off = CycleDetector(label_model="dummy", speaker_attribution=False)
        r = off._classify_cycle([0, 1], mems)
        assert r is not None and r.cycle_type == "contradiction", \
            "关闭归属后应恢复旧行为（把旁人的症状算作本人的）"
