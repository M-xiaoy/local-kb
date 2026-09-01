# -*- coding: utf-8 -*-
"""扩充最小演示集：新增抽象级(月度总结)与具体级(体检用药)记忆，并全量重推范数。

用途：给 radius_deriver 提供真实的层级/主题差异，让 Poincaré 范数拉开分布，
     使「跨层级矛盾环」(norm_span >= 0.30) 在最小集上可演示。
"""
import sys
from pathlib import Path

KB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KB))

from storage.sphere_store import SphereStore
from storage.registry import Registry
from storage.faiss_store import FaissStore
from core.repo.adapter import AdapterRepository
from core.kb import KnowledgeBase
from pipeline.embedder import Embedder
from core.hyperbolic.radius_deriver import RadiusDeriver


def main():
    ss = SphereStore()
    reg = Registry()
    fs = FaissStore()
    ss.load()
    reg.load()
    fs.load()
    repo = AdapterRepository(ss, fs, reg)
    repo.load()

    kb = KnowledgeBase(repo, embedder=Embedder())
    demo = KB / "data" / "demo"
    for fname in ["2026-08-26_体检用药.md", "2026-08-28_月度总结.md"]:
        text = (demo / fname).read_text(encoding="utf-8")
        n = kb.add_document(text, fname, source_type="demo")
        print(f"{fname}: added {n} spheres")

    # 补向量：add_document 只写内存，faiss_cache/registry 需显式落盘
    missing = [s for s in ss.get_active() if reg.faiss_id(s.id) is None]
    if missing:
        texts = [s.text for s in missing]
        vecs = kb._embedder.embed_documents(texts)
        repo.add_vectors([s.id for s in missing], vecs)
        fs.save_cache()
        reg.save()
        print(f"backfilled vectors for {len(missing)} spheres")

    # 手动设置层级：月度总结=概念级(level 1, 抽象)，体检用药细节=子概念级(level 3, 具体)
    for s in ss.get_active():
        if s.source_file == "2026-08-28_月度总结.md":
            s.level = 1
            print(f"  set level=1 (abstract): {s.id}")
        elif s.source_file == "2026-08-26_体检用药.md" and "细节" in s.text:
            s.level = 3
            print(f"  set level=3 (concrete): {s.id}")
    ss.save()

    # 全量重推范数（新数据有主题/粒度差异，信号应能拉开）
    # 攻坚场景强调层级信号：density 在小数据集上会把层级差异稀释掉
    norms = RadiusDeriver(
        repo, weights={"hierarchy": 0.5, "hubness": 0.25, "density": 0.25}
    ).derive_all()
    for sid, n in norms.items():
        repo.set_poincare_norm(sid, n, "radius_deriver_v3")
    ss.save()

    vals = list(norms.values())
    print(
        f"norms: n={len(vals)} "
        f"range=[{min(vals):.3f}, {max(vals):.3f}] "
        f"mean={sum(vals)/len(vals):.3f}"
    )
    for s in ss.get_active():
        print(f"  {s.source_file[:30]:32s} norm={s.poincare_norm:.3f} level={s.level}")


if __name__ == "__main__":
    main()
