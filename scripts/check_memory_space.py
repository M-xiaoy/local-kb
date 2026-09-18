# -*- coding: utf-8 -*-
"""检查生成的 memory_space.html 数据完整性"""
import json
import pathlib
import re

# ★ 相对本脚本定位仓库根（scripts/ → <repo>），不写死本机路径。
REPO = pathlib.Path(__file__).resolve().parent.parent
html = (REPO / "docs" / "memory_space.html").read_text(encoding="utf-8")
print("文件大小:", len(html))

m = re.search(r"const CONCEPTS = (\[.*?\]);", html, re.S)
if m:
    c = json.loads(m.group(1))
    print("CONCEPTS:", len(c), "个 ->", [x["name"] for x in c])

m2 = re.search(r"const RINGS = (\[.*?\]);", html, re.S)
if m2:
    r = json.loads(m2.group(1))
    print("RINGS:", len(r), "个, 记忆点总数:", sum(len(x["pts"]) for x in r))
    for ring in r[:3]:
        print(f"  {ring['id']} conf={ring['conf']} pts={len(ring['pts'])}")
