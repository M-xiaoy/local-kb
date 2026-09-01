# -*- coding: utf-8 -*-
"""自适应范数归一化验证

1. 单元级:塌缩/健康/溢出三种分布下 _adaptive_normalize 的行为
2. 集成级:8 条真实数据重推,确认健康分布不被误伤
"""
import sys
from pathlib import Path

KB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KB))

import numpy as np

from core.hyperbolic.radius_deriver import RadiusDeriver


def unit_test():
    rd = RadiusDeriver.__new__(RadiusDeriver)  # 绕过 __init__
    print("=== 单元级:三种分布 ===")

    # 塌缩分布(全挤球心,跨度 0.01)
    collapse = {f"s{i}": 0.260 + i * 0.001 for i in range(8)}
    out = rd._adaptive_normalize(collapse)
    vals = list(out.values())
    span = max(vals) - min(vals)
    ordered = all(out[f"s{i}"] <= out[f"s{i+1}"] for i in range(7))
    print(f"collapse : span_in=0.007 -> span_out={span:.3f} ordered={ordered}")

    # 健康分布(跨度 0.40,不干预)
    healthy = {f"s{i}": 0.30 + i * 0.05 for i in range(8)}
    out2 = rd._adaptive_normalize(healthy)
    same = all(abs(out2[k] - v) < 1e-9 for k, v in healthy.items())
    print(f"healthy  : span_in=0.350 -> untouched={same}")

    # 溢出分布(全贴球面,跨度 0.05)
    overflow = {f"s{i}": 0.850 + i * 0.005 for i in range(8)}
    out3 = rd._adaptive_normalize(overflow)
    vals3 = list(out3.values())
    span3 = max(vals3) - min(vals3)
    ordered3 = all(out3[f"s{i}"] <= out3[f"s{i+1}"] for i in range(7))
    print(f"overflow : span_in=0.035 -> span_out={span3:.3f} ordered={ordered3}")

    # 精度:输出 6 位小数
    sample = list(out.values())[0]
    frac = len(str(sample).split(".")[1]) if "." in str(sample) else 0
    print(f"precision: sample={sample} decimals={frac}")

    # 极端:全部相同
    same_all = {f"s{i}": 0.5 for i in range(8)}
    out4 = rd._adaptive_normalize(same_all)
    print(f"all-same : untouched={all(abs(out4[k]-0.5) < 1e-9 for k in out4)}")


def integration_test():
    print("\n=== 集成级:8 条真实数据重推 ===")
    from storage.sphere_store import SphereStore
    from storage.registry import Registry
    from storage.faiss_store import FaissStore
    from core.repo.adapter import AdapterRepository

    ss = SphereStore()
    reg = Registry()
    fs = FaissStore()
    ss.load()
    reg.load()
    fs.load()
    repo = AdapterRepository(ss, fs, reg)
    repo.load()

    # 默认权重(与攻坚脚本一致的层级强调)
    norms = RadiusDeriver(
        repo, weights={"hierarchy": 0.5, "hubness": 0.25, "density": 0.25}
    ).derive_all()
    vals = list(norms.values())
    span = max(vals) - min(vals)
    print(f"n={len(vals)} range=[{min(vals):.6f}, {max(vals):.6f}] span={span:.3f}")
    print(f"span in healthy band (0.30~0.80)? {0.30 <= span <= 0.80}")
    for s in ss.get_active():
        print(f"  {s.source_file[:26]:28s} norm={norms.get(s.id, 0):.6f} level={s.level}")


if __name__ == "__main__":
    unit_test()
    integration_test()
