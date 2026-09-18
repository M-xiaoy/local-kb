# -*- coding: utf-8 -*-
"""
知微 — 矛盾环检出小规模诚实评测（n≈18）
=========================================
目的：给"朱砂印盖合=confidence"一个诚实、可复现的依据——检验矛盾环检出的
 precision / recall，而不是让 0.85/0.95 当神秘数字。

方法：
  1. 手工标注 ~18 个多日记忆场景：真矛盾(说没事但身体异常) vs 正常(无矛盾)。
  2. 对每个场景做端到端语义/几何信号提取：
        has_hiding = 记录里出现 隐瞒/没事/不想让他们担心 等否认词
        has_issue  = 记录里出现 疼/痛/血糖高/不适/异常 等事实词
        cross_level/norm_span = 用每条记录给定的 Poincaré 范数推跨度
        n_memories / span_days = 环内记录条数与跨日天数
  3. confidence = CycleDetector._evidence_conf(...)（显式公式，非写死）
  4. contradiction = confidence >= 0.5，与金标比对 → precision/recall/F1。

说明：本评测在"特征可提取"层面校验分类器与评分能否区分真矛盾与正常，
      不依赖云端 LLM，全部走规则 + 几何（与运行时一致）。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from relation_layer.cycle_detector import CycleDetector  # noqa: E402

# ── 复用的关键词（与 cycle_detector.py 一致，避免评测与实现不一致） ──
HIDING = ["隐瞒", "没事", "不想让他们担心", "不敢说", "别管"]
ISSUE = ["疼", "痛", "不适", "难受", "异常", "高", "偏高"]


def detect(texts, norms, dates):
    """给定一组记忆记录，返回 (has_hiding, has_issue, cross_level, n, span_days)."""
    has_hiding = any(any(k in t for k in HIDING) for t in texts)
    has_issue = any(any(k in t for k in ISSUE) for t in texts)
    norm_span = (max(norms) - min(norms)) if norms else 0.0
    cross = norm_span >= 0.30
    n = len(texts)
    span_days = (max(dates) - min(dates)) if dates else 0
    return has_hiding, has_issue, cross, n, span_days


def score(texts, norms, dates):
    h, i, c, n, sd = detect(texts, norms, dates)
    return CycleDetector._evidence_conf(h, i, c, n, sd)


# ── 金标场景：label=True 表示"真矛盾"，False 表示"正常/非矛盾" ──
S = []

def add(label, texts, norms, dates):
    S.append({"label": label, "texts": texts, "norms": norms, "dates": dates})

# ——— 真矛盾（说没事，但身体/记录一直在抗议）———
add(True, ["今天膝盖有点疼，但我说没事，不想让他们担心", "血糖偏高没去医院"],
    [0.9, 0.2], [1, 3])
add(True, ["没事，不用管我", "医生说我血糖一直高，该复查了", "我头晕两天了还是说没事"],
    [0.15, 0.85, 0.6], [1, 2, 4])
add(True, ["膝盖疼，但我跟家人说没事", "体检血糖 8.2", "还是不敢说，怕他们担心"],
    [0.55, 0.9, 0.15], [1, 2, 5])
add(True, ["我没事", "胸口有点闷没当回事", "血压偏高在吃药"],
    [0.1, 0.5, 0.85], [1, 2, 6])
add(True, ["别担心我，真的没事", "走路腿疼,但没告诉孩子", "血糖记录一直超标"],
    [0.12, 0.6, 0.88], [1, 3, 7])
add(True, ["感冒了有点难受,但说没事", "发烧到38度还撑着", "老伴急得不行,我让他别管"],
    [0.3, 0.7, 0.1], [1, 2, 3])

# ——— 正常/非矛盾（身体无异常，或仅单一健康话题无"隐瞒×事实"冲突）———
add(False, ["今天天气不错，出去走了走", "晚饭吃了面条"],
    [0.2, 0.3], [1, 1])
add(False, ["血糖偏高，今天去复查了", "医生给开了药，按时吃"],
    [0.7, 0.6], [1, 2])
add(False, ["膝盖有点疼，去看过医生了，在吃药", "感觉好多了"],
    [0.6, 0.4], [1, 3])
add(False, ["打麻将赢了一下午", "晚上吃了顿好的"], [0.3, 0.25], [1, 1])
add(False, ["今早测血糖6.0，正常", "饮食控制得很好"], [0.75, 0.3], [1, 2])
add(False, ["就是普通感冒，吃了药好了", "没觉得哪里不对"], [0.5, 0.4], [1, 2])
add(False, ["我今天心情不错", "和老伙计约了下棋"], [0.2, 0.3], [1, 1])
add(False, ["复查血糖，控制得不错", "医生说保持就行"], [0.7, 0.5], [1, 2])
add(False, ["膝盖贴了膏药舒服些", "在坚持锻炼"], [0.5, 0.45], [1, 3])
add(False, ["血压正常了", "药很管用"], [0.7, 0.5], [1, 2])

# ——— 边缘/脏案例（让结果不完美、更诚实）———
# FP 风险：过去疼但现在复查没事 = 康复,非矛盾(但关键词同时命中)
add(False, ["之前膝盖疼,最近复查说没事了", "是过敏引起的水肿,不严重"],
    [0.6, 0.25, 0.5], [1, 3, 5])
# FP 风险：提到"有点不适"但已处理妥当
add(False, ["有点不舒服,当天就去看了", "医生说小问题,不用担心,没事"],
    [0.5, 0.3], [1, 2])
# FN 风险：软性否认,不用"没事/隐瞒"原词
add(True, ["家里人问起,我都说挺好的", "其实腿疼得走不动,一直在硬撑"],
    [0.2, 0.8], [1, 2])
# FN 风险：用"还行/别惦记"等非关键词否认
add(True, ["他们说我这几天没精神", "我说还行,别惦记,其实失眠得很厉害"],
    [0.15, 0.75], [1, 3])
# 真矛盾但跨多实体(糖尿病老人 + 老伴代为担心)
add(True, ["他总说没事,叫我们别担心", "可血糖单子一直没敢拿给我们看", "夜里起夜好几次也说没问题"],
    [0.1, 0.7, 0.4], [1, 2, 4])

TH = 0.5


def main():
    tp = fp = tn = fn = 0
    print("场景 | 金标 | 检出 | 分 | 信号(h/i/c)")
    print("-" * 64)
    for s in S:
        texts, norms, dates = s["texts"], s["norms"], s["dates"]
        conf = score(texts, norms, dates)
        pred = conf >= TH
        h, i, c, n, sd = detect(texts, norms, dates)
        sig = f"{'隐' if h else '-'}{'实' if i else '-'}{'跨' if c else '-'}"
        mark = "OK " if pred == s["label"] else "XX "
        print(f"{mark} | {'矛盾' if s['label'] else '正常'} | "
              f"{'矛盾' if pred else '正常'} | {conf:.2f} | {sig}")
        if pred and s["label"]:
            tp += 1
        elif pred and not s["label"]:
            fp += 1
        elif not pred and not s["label"]:
            tn += 1
        else:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    print("-" * 64)
    print(f"样本 n={len(S)} | 阈值={TH}")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"Precision={prec:.2f}  Recall={rec:.2f}  F1={f1:.2f}")
    print("\n说明：confidence 为显式证据强度评分(cycle_detector._evidence_conf)，"
          "见 D-20260905-11；本表供复赛/论文引用 precision/recall 依据。")


if __name__ == "__main__":
    main()
