# -*- coding: utf-8 -*-
"""清洗已产出的关系层产物里的动机判断词（原地改写 + 留备份）。

为什么必须单独做这一步：生成器已经修好（`cycle_detector` / `concept_labeler` 都过
`motive_guard`），但**09-01 那批产物已经在盘上** —— 26 条环里有 22 条描述含动机词，
`/demo` 会把它们直接渲染给评委看。不重跑整条流水线（要 Ollama + 几十分钟），
就地按**同一道闸门**改写即可：只把"动机"改成"事实"，句子信息一条不丢。

用法：
    python -X utf8 scripts/sanitize_cycles_motive.py [--apply]
"""
import io
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from relation_layer.motive_guard import (  # noqa: E402
    has_motive_word, sanitize_text,
)

TARGET = os.path.join("data", "clusters", "cycles_report.json")


def main():
    apply = "--apply" in sys.argv
    path = TARGET
    if not os.path.exists(path):
        print(f"找不到 {path}")
        return 2

    data = json.load(io.open(path, encoding="utf-8"))
    cycles = data.get("cycles", [])
    changed_desc = changed_ent = 0
    samples = []

    for c in cycles:
        d0 = c.get("description", "") or ""
        if has_motive_word(d0):
            d1 = sanitize_text(d0)
            if d1 != d0:
                changed_desc += 1
                if len(samples) < 3:
                    samples.append((d0[:90], d1[:90]))
            c["description"] = d1
        ents = c.get("entities", []) or []
        ents1 = [sanitize_text(e) for e in ents]
        if ents1 != ents:
            changed_ent += 1
            c["entities"] = ents1

    print(f"环总数        : {len(cycles)}")
    print(f"描述被改写    : {changed_desc}")
    print(f"实体表被改写  : {changed_ent}")
    print("\n样例（前 → 后）：")
    for a, b in samples:
        print(f"  原：{a}")
        print(f"  新：{b}\n")

    left = [c.get("cycle_id") for c in cycles
            if has_motive_word(json.dumps(c, ensure_ascii=False))]
    print(f"清洗后仍含动机词的环：{len(left)}  {left[:8]}")

    if not apply:
        print("\n（预览模式，未写盘。加 --apply 才写。）")
        return 0

    shutil.copy2(path, path + ".bak")
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n已写回 {path}（备份 {path}.bak）")
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
