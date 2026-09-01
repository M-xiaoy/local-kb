# -*- coding: utf-8 -*-
"""进程内灌库：把 local-kb/data/demo/*.md 灌进正式库（免 HTTP）"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, r"C:\Users\lc202\.openclaw\workspace\local-kb")

from local_kb import KBClient

DEMO_DIR = pathlib.Path(r"C:\Users\lc202\.openclaw\workspace\local-kb\data\demo")

kb = KBClient()  # 正式库（local-kb/data）
print(f"灌库前球体数: {kb.sphere_count}")

for fp in sorted(DEMO_DIR.glob("*.md")):
    text = fp.read_text(encoding="utf-8")
    n = kb._ensure().add_document(
        text=text,
        source_file=fp.name,
        source_type="记忆",
        chunk=True,
    )
    print(f"  + {fp.name}: +{n} 球体")

print(f"灌库后球体数: {kb.sphere_count}")
# 验证检索
hits = kb.query("体检结果 骨关节炎 糖尿病前期", top_k=3)
print("验证检索:")
for h in hits:
    print(f"  - {h['score']:.4f} {str(h['text'])[:40]}")
