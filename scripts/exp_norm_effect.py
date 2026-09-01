# -*- coding: utf-8 -*-
"""归一化对语义边/环检出的影响实验

对比:未归一化内积 vs L2归一化余弦,在 cycle_detector 的 0.85 阈值下
语义边的数量差异,以及这对矛盾环检出的潜在影响。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from storage.sphere_store import SphereStore
from storage.faiss_store import FaissStore
from storage.registry import Registry
from core.repo.adapter import AdapterRepository


def load_repo():
    sphere_store = SphereStore()
    faiss_store = FaissStore()
    registry = Registry()
    sphere_store.load()
    faiss_store.load()
    registry.load()
    repo = AdapterRepository(sphere_store, faiss_store, registry)
    repo.load()
    return repo, sphere_store, faiss_store, registry


def main():
    repo, sphere_store, faiss_store, registry = load_repo()
    spheres = [s for s in sphere_store.get_active() if s.text and s.text.strip()]
    print("active spheres:", len(spheres))

    vecs, ids = [], []
    for s in spheres:
        fid = registry.faiss_id(s.id)
        if fid is not None and fid in getattr(faiss_store, "_vectors", {}):
            vecs.append(faiss_store._vectors[fid])
            ids.append(s.id)
    if not vecs:
        print("no vectors")
        return
    vecs = np.stack(vecs)
    n = len(ids)
    print("vectors:", vecs.shape, "dim:", vecs.shape[1])

    # 未归一化内积 vs 归一化余弦
    sim_raw = vecs @ vecs.T
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    sim_norm = (vecs / norms) @ (vecs / norms).T

    print("\n=== 语义相似度分布 ===")
    thr = 0.85
    print(f"threshold: {thr}")
    print(f"raw   sim range: [{sim_raw.min():.3f}, {sim_raw.max():.3f}]")
    print(f"norm  sim range: [{sim_norm.min():.3f}, {sim_norm.max():.3f}]")
    print(f"vector norm range: [{norms.min():.3f}, {norms.max():.3f}]")

    # 矩阵下半三角统计(不含对角线)
    tri = np.triu_indices(n, k=1)
    raw_vals = sim_raw[tri]
    norm_vals = sim_norm[tri]
    n_pairs = len(raw_vals)
    n_raw = int((raw_vals > thr).sum())
    n_norm = int((norm_vals > thr).sum())
    print(f"\npairs: {n_pairs}")
    print(f"semantic edges (raw,  >{thr}): {n_raw}")
    print(f"semantic edges (norm, >{thr}): {n_norm}")
    changed = int(((raw_vals > thr) != (norm_vals > thr)).sum())
    print(f"pairs changed by normalization: {changed}")

    # 归一化使相似度变化的方向
    up = int((norm_vals > raw_vals).sum())
    down = int((norm_vals < raw_vals).sum())
    print(f"norm raises sim: {up}, lowers sim: {down}")

    # 阈值敏感性:0.75~0.95 扫描
    print("\n=== 阈值扫描(归一化后边数 vs 未归一化) ===")
    print("thr    raw   norm  delta")
    for t in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        a = int((raw_vals > t).sum())
        b = int((norm_vals > t).sum())
        print(f"{t:.2f}  {a:4d}  {b:4d}  {b-a:+4d}")


if __name__ == "__main__":
    main()
