# -*- coding: utf-8 -*-
"""知微 — 动机判断词护栏（生成器与展示端**共用**的一道确定性闸门）
=================================================================

**为什么要单独一个模块**：这个坑在同一个批次里**出现了两次**，两次都是"改了一处、
另一处还在"：

  ① 概念标签：`concept_labeler` 的 LLM 提示词没有口径约束 →
     产出 **「健康隐瞒」**，写进 `data/clusters/concept_labels.json`；
  ② 矛盾环描述：`cycle_detector` 的描述提示词同样没有约束 →
     产出 **「她仍然隐瞒了膝盖疼痛的情况」**，写进 `data/clusters/cycles_report.json`。

两处都是 2026-09-01 那一批 `qwen2.5:7b` 的产物，**都会被 `/demo` 渲染给评委看**。

★ 口径（项目自己定的红线，不是本模块新加的）：
  系统只承认「自述与记录不一致」这一**事实**，不判断老人**为什么**没说 ——
  是忘了、没觉得、怕麻烦，还是认知受损，系统无从知道，也无权知道。
  见 `docs/作品说明_进攻版_1500字_2026-09-13.md`；`tests/test_narrative_guard.py`
  在知微侧扫描对外文案，出现动机词即判失败。

⚠️ 光改提示词**不够**：LLM 是概率的，提示词只提高概率，不构成保证。
   所以真实约束必须落成**确定性的字符串闸门** —— 就是本模块。

⚠️ 本模块**没有重依赖**（不 import numpy/httpx），这样 `cycle_detector`
   与 `concept_labeler` 都能安全引它，不会引入新的加载顺序问题。
"""

from __future__ import annotations

import re

#: 动机判断词：一旦出现，系统就在暗示"当事人在骗人" —— 而这既无据也无权推断。
MOTIVE_WORDS = (
    "隐瞒", "说谎", "撒谎", "骗人", "骗子", "嘴硬", "掩饰", "狡辩",
    "故意", "存心", "不老实", "瞒着",
)

#: 命中禁词时的**事实描述**替代标签（用于概念标签这种"整串即标签"的场景）。
MOTIVE_SAFE_LABEL = "健康状态/自述与记录不一致"

#: 句子内部的**逐词替换表**：把动机词换成同位的**事实表述**，保持句子通顺。
#: 用于描述性长句（矛盾环 description）—— 整串替换会把整句话丢掉，
#: 而这里只需要把"动机"改成"事实"，句子的信息量（谁、什么时候、什么没被提及）全部保留。
#:
#: ⚠️ **顺序敏感**：`str.replace` 是逐条顺序执行的，长模式必须排在短模式**前面**，
#:    否则「隐瞒了」会先被「隐瞒」吃掉，留下一个突兀的「了」。
MOTIVE_REWRITE = (
    # —— 长模式优先 ——
    ("隐瞒真实状况", "未提及真实状况"),
    ("隐瞒行为", "记录不一致"),
    ("掩饰行为", "记录不一致"),
    ("隐瞒了", "未提及"),
    ("瞒着了", "未提及"),
    ("故意不", "未"),
    # —— 短模式兜底 ——
    ("隐瞒", "未提及"),
    ("瞒着", "未提及"),
    ("说谎", "与记录不一致"),
    ("撒谎", "与记录不一致"),
    ("骗人", "与记录不一致"),
    ("骗子", "与记录不一致"),
    ("嘴硬", "未承认"),
    ("掩饰", "未提及"),
    ("狡辩", "与记录不一致"),
    ("存心", ""),
    ("不老实", "与记录不一致"),
)

_MOTIVE_RE = re.compile("|".join(re.escape(w) for w in MOTIVE_WORDS))


def has_motive_word(text: str) -> bool:
    """文本里是否出现动机判断词。"""
    return bool(text) and bool(_MOTIVE_RE.search(str(text)))


def sanitize_label(label: str) -> str | None:
    """概念标签闸门：含动机词 → 换成事实描述标签；空 → None。

    整串即标签，没有"句子"可保留，所以用统一的事实描述替代。
    """
    text = (label or "").strip()
    if not text:
        return None
    if has_motive_word(text):
        return MOTIVE_SAFE_LABEL
    return text


def sanitize_text(text: str) -> str:
    """描述性长句闸门：**逐词改写**为事实表述，保留句子其余信息。

    例：「她仍然隐瞒了膝盖疼痛的情况」
        → 「她仍然未提及膝盖疼痛的情况」
    信息（主体、时间、被略过的症状）一个不丢，只是不再对动机下判断。
    """
    text = str(text or "")
    if not text or not has_motive_word(text):
        return text
    for bad, good in MOTIVE_REWRITE:
        text = text.replace(bad, good)
    # 兜底：替换表没覆盖到的动机词，一律抹成中性词，绝不让它留在产物里
    return _MOTIVE_RE.sub("未提及", text)
