# -*- coding: utf-8 -*-
"""记忆空间可视化:Poincaré Ball 投影

- 半径 = poincare_norm(抽象度:小=球心抽象,大=球面具体)
- 方向 = 语义 PCA 前两维
- 连线 = 矛盾环(红) / 持续性问题环(橙),跨层级环加粗
"""
import json
import sys
from pathlib import Path

KB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KB))

import numpy as np

from storage.sphere_store import SphereStore
from storage.registry import Registry
from storage.faiss_store import FaissStore


def main():
    ss = SphereStore()
    reg = Registry()
    fs = FaissStore()
    ss.load()
    reg.load()
    fs.load()

    spheres = [s for s in ss.get_active() if s.text and s.text.strip()]
    vecs, ids = [], []
    for s in spheres:
        fid = reg.faiss_id(s.id)
        if fid is not None and fid in getattr(fs, "_vectors", {}):
            vecs.append(fs._vectors[fid])
            ids.append(s.id)
    vecs = np.stack(vecs)

    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    proj = pca.fit_transform(vecs)

    norms = np.array([s.poincare_norm for s in spheres])
    labels = [Path(s.source_file).stem for s in spheres]

    cycles_path = KB / "data" / "clusters" / "cycles_report.json"
    cycles = []
    if cycles_path.exists():
        cycles = json.loads(cycles_path.read_text(encoding="utf-8"))["cycles"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", lw=1.5))
    ax.add_patch(plt.Circle((0, 0), 0.5, fill=False, color="lightgray", lw=0.8, ls="--"))

    # 环连线(先画,垫底)
    colors = {"contradiction": "#d62728", "recurring_issue": "#ff7f0e"}
    for c in cycles:
        mem_files = set(c["memories"])
        pts = []
        for i, s in enumerate(spheres):
            if s.source_file in mem_files:
                r = norms[i]
                ang = np.arctan2(proj[i, 1], proj[i, 0])
                pts.append((r * np.cos(ang), r * np.sin(ang)))
        if len(pts) >= 2:
            xs = [p[0] for p in pts] + [pts[0][0]]
            ys = [p[1] for p in pts] + [pts[0][1]]
            lw = 3.0 if c.get("cross_level") else 1.2
            ax.plot(xs, ys, color=colors.get(c["cycle_type"], "gray"),
                    lw=lw, alpha=0.65, zorder=1)

    # 记忆点(半径=抽象度,大点=具体近球面)
    for i in range(len(spheres)):
        r = norms[i]
        ang = np.arctan2(proj[i, 1], proj[i, 0])
        x, y = r * np.cos(ang), r * np.sin(ang)
        ax.plot(x, y, "o", color="#1f77b4", markersize=8 + 26 * r, zorder=3)
        ax.annotate(labels[i].split("_")[-1], (x, y),
                    fontsize=9, zorder=4,
                    textcoords="offset points", xytext=(6, 6))

    ax.text(0, 0.92, "球心 = 抽象(概念)", ha="center", fontsize=9, color="gray")
    ax.text(0.72, 0.06, "球面 = 具体(事实)", ha="center", fontsize=9, color="gray")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.title("知微记忆空间 (Poincare Ball) — 半径=抽象度, 粗红线=跨层级矛盾环",
              fontsize=12)
    out = KB / "data" / "clusters" / "memory_ball.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
