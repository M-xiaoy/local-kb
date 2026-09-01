# -*- coding: utf-8 -*-
"""local_kb 进程内适配层冒烟测试：query + upload + 双曲模式"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# 用临时 data 目录，不污染真实库
import tempfile

tmp = tempfile.mkdtemp(prefix="local_kb_smoke_")

from local_kb import KBClient

kb = KBClient(data_dir=tmp)
print("embed_model:", kb.embed_model)

ok1 = kb.upload("今天体检，医生说骨关节炎和糖尿病前期，要控制饮食", source_type="conversation")
ok2 = kb.upload("患者对家人隐瞒说没事，老毛病了，不用管我", source_type="conversation")
print("upload1:", ok1, "upload2:", ok2)

hits = kb.query("体检结果怎么样", top_k=3)
print("query hits:", len(hits))
for h in hits:
    print("  -", round(h["score"], 4), h["text"][:30])

hits_hyp = kb.query("身体不适", top_k=3, use_hyperbolic=True)
print("hyperbolic hits:", len(hits_hyp))
print("sphere_count:", kb.sphere_count)
print("SMOKE OK")
