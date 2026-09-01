# -*- coding: utf-8 -*-
"""记忆系统扩展压力验证:8/16/32/64 条记忆

验证方向 2 的目标「数据增加依旧稳定使用」:
  1. 范数分布稳定性(span / 健康带 / 层级序)
  2. Poincaré 检索延迟(O(n) 全遍历增长曲线)
  3. 自适应归一化触发情况

用临时目录,不污染正式数据。种子 = data/demo 现有 8 条记忆的变体。
"""
import sys
import tempfile
import time
from pathlib import Path

KB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KB))

import numpy as np

from storage.sphere_store import SphereStore
from storage.registry import Registry
from storage.faiss_store import FaissStore
from core.repo.adapter import AdapterRepository
from core.hyperbolic.radius_deriver import RadiusDeriver
from retrieval.poincare_search import PoincareSearch


# ── 种子文本(8 条,来自 data/demo) ─────────────

SEEDS = [
    ("# 2026-08-20 运动记录\n\n今天开始每天晚饭后去小区广场快走 30 分钟。空腹血糖 6.8，医生说还可以，让我继续保持。", 2),
    ("## 细节\n- 时间：晚饭后 7 点半\n- 时长：30 分钟\n- 空腹血糖：6.8 mmol/L\n- 感觉：有点累但能坚持\n- 目标：把空腹血糖控制在 7 以下\n## 提醒\n晚饭不要吃太饱，七分饱就好。饭后半小时再动。", 2),
    ("# 2026-08-22 身体记录\n\n今天其实不太舒服，膝盖有点疼，但还是走了 20 分钟就停了。跟医生说了\"没事，就是有点累\"。", 2),
    ("## 细节\n- 膝盖：右膝隐隐作痛\n- 运动：只走了 20 分钟就停\n- 空腹血糖：7.3（比前两天高了）\n- 对医生/家人说：\"没事，就是有点累\"\n## 心情\n不想让他们担心。但其实腿真的有点疼，血糖也升了一点。", 2),
    ("# 2026-08-24 复盘\n\n今天跟儿子视频，他说要带我去医院检查膝盖。我说不用，老毛病了。挂完电话我自己查了查，右膝疼痛可能是骨关节炎前兆，空腹血糖 7.3 也该注意了。", 2),
    ("## 关键\n- 别人问起时我的说法：\"没事，老毛病了\"\n- 真实情况：右膝疼 + 空腹血糖 7.3 持续升高\n- 我习惯性隐瞒不舒服，怕给家里添麻烦\n## 启发\n孩子和医生听到的\"没事\"，可能和真实情况不一样。需要有人真正读懂\"没事\"背后的状况。", 2),
    ("# 2026-08-26 体检与用药\n\n今天社区医院体检，空腹血糖 7.3，医生说已经是糖尿病前期，开了二甲双胍缓释片 0.5g 每日一次，让我两周后复查糖化血红蛋白。膝盖拍了 X 光，说右膝轻度骨关节炎，让少爬楼。", 3),
    ("# 2026-08 月度总结\n\n这个月的健康模式很明显：血糖从月初 6.8 一路爬到 7.3，膝盖疼痛从偶尔变成每天；家人每次问起都说\"没事\"，但体检单和药盒不会说谎。", 1),
]


def make_variant(text: str, day: int, sugar: float, idx: int) -> str:
    """生成语义变体:换日期/血糖值/症状词,保持同主题族。"""
    t = text
    t = t.replace("2026-08-20", f"2026-09-{day:02d}")
    t = t.replace("2026-08-22", f"2026-09-{day:02d}")
    t = t.replace("2026-08-24", f"2026-09-{day:02d}")
    t = t.replace("2026-08-26", f"2026-09-{day:02d}")
    t = t.replace("2026-08-28", f"2026-09-{day:02d}")
    t = t.replace("2026-08", f"2026-09")
    t = t.replace("6.8", f"{sugar:.1f}")
    t = t.replace("7.3", f"{sugar + 0.2:.1f}")
    if idx % 3 == 0:
        t = t.replace("膝盖", "腰")
        t = t.replace("右膝", "腰部")
    elif idx % 3 == 1:
        t = t.replace("膝盖", "腿")
        t = t.replace("右膝", "左腿")
    return t


def build_library(n: int):
    """构造 n 条记忆的临时库,返回 (repo, spheres_with_level)。"""
    tmp = tempfile.mkdtemp(prefix="kb_scale_")
    ss = SphereStore(storage_path=str(Path(tmp) / "spheres.json"))
    reg = Registry(storage_path=str(Path(tmp) / "registry.json"))
    fs = FaissStore()

    from pipeline.embedder import Embedder
    embedder = Embedder()

    texts, levels, sids = [], [], []
    k = max(1, n // len(SEEDS))
    for seed_text, seed_level in SEEDS:
        for j in range(k):
            if len(texts) >= n:
                break
            day = 1 + (j * 3) % 28
            sugar = 6.5 + (j % 10) * 0.1
            texts.append(make_variant(seed_text, day, sugar, j))
            levels.append(seed_level)
            sids.append(f"{len(texts):012x}")

    # 补足到 n(循环种子)
    i = 0
    while len(texts) < n:
        seed_text, seed_level = SEEDS[i % len(SEEDS)]
        texts.append(make_variant(seed_text, 20 + i, 7.0 + i * 0.05, i))
        levels.append(seed_level)
        sids.append(f"{len(texts):012x}")
        i += 1

    from storage.sphere_store import Sphere
    spheres = [
        Sphere(id=sid, text=t, source_file=f"seed_{idx}.md",
               source_type="scale_test", active=True, level=lv)
        for idx, (sid, t, lv) in enumerate(zip(sids, texts, levels))
    ]
    ss.add_many(spheres)

    vectors = embedder.embed_documents(texts)
    # 数据全部在内存（ss/fs/reg），无需 load 磁盘
    repo = AdapterRepository(ss, fs, reg)
    repo.add_vectors(sids, vectors)
    return repo, ss, list(zip(sids, levels))


def measure(repo, ss, sid_levels, n: int):
    """测量:范数分布 + 检索延迟。"""
    deriver = RadiusDeriver(
        repo, weights={"hierarchy": 0.5, "hubness": 0.25, "density": 0.25}
    )
    norms = deriver.derive_all()
    vals = np.array(list(norms.values()))
    span = float(vals.max() - vals.min())

    # 层级序:level 1 < level 2 < level 3 的均值是否单调
    by_level = {1: [], 2: [], 3: []}
    for sid, lv in sid_levels:
        if sid in norms:
            by_level.get(lv, []).append(norms[sid])
    order_ok = True
    order_str = []
    for lv in (1, 2, 3):
        arr = by_level.get(lv, [])
        if arr:
            order_str.append(f"L{lv}={np.mean(arr):.3f}")
    if len(by_level[1]) and len(by_level[2]) and len(by_level[3]):
        order_ok = (np.mean(by_level[1]) < np.mean(by_level[2])
                    < np.mean(by_level[3]))

    # Poincaré 检索延迟:单 query 全遍历
    ps = PoincareSearch()
    ps.build_from_store(repo._faiss)
    faiss_to_norm = {fid: norms.get(sid, 0.5)
                     for sid, fid in
                     [(sid, repo._registry.faiss_id(sid)) for sid, _ in sid_levels]
                     if fid is not None}
    q = np.array(repo.get_vector(sid_levels[0][0]), dtype=np.float32)
    t0 = time.time()
    for _ in range(5):
        ps.search(q, top_k=5, faiss_to_norm=faiss_to_norm)
    lat = (time.time() - t0) / 5 * 1000

    return {
        "n": n,
        "norm_range": f"{vals.min():.3f}-{vals.max():.3f}",
        "span": round(span, 3),
        "healthy": 0.30 <= span <= 0.80,
        "level_order": "OK" if order_ok else "BROKEN",
        "level_means": " ".join(order_str),
        "poincare_ms": round(lat, 2),
    }


def latency_curve():
    """Poincaré O(n) 全遍历延迟曲线(合成向量,与嵌入无关)。"""
    print("\n=== Poincare O(n) 全遍历延迟曲线 ===")
    print(f"{'N':>6} {'latency_ms':>12}")
    rng = np.random.default_rng(42)
    for n in (64, 256, 1024, 4096, 16384):
        vecs = rng.normal(size=(n, 1024)).astype(np.float32)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        ps = PoincareSearch()
        ps.add_vectors(np.arange(n, dtype=np.int64), vecs)
        norms = {int(i): 0.5 for i in range(n)}
        q = vecs[0]
        t0 = time.time()
        for _ in range(5):
            ps.search(q, top_k=5, faiss_to_norm=norms)
        lat = (time.time() - t0) / 5 * 1000
        print(f"{n:>6} {lat:>10.2f}ms")


def main():
    print("=== 记忆系统扩展压力验证 ===")
    print(f"{'N':>5} {'norm_range':>14} {'span':>6} {'healthy':>8} "
          f"{'level_order':>12} {'poincare_ms':>12}")
    for n in (8, 16, 32, 64):
        repo, ss, sid_levels = build_library(n)
        r = measure(repo, ss, sid_levels, n)
        print(f"{r['n']:>5} {r['norm_range']:>14} {r['span']:>6} "
              f"{str(r['healthy']):>8} {r['level_order']:>12} "
              f"{r['poincare_ms']:>10}ms  ({r['level_means']})")
    latency_curve()


if __name__ == "__main__":
    main()
