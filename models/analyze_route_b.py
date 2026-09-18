"""
训练后分析器 — Route B Gating 架构生成器
===========================================
输入: TripleMonitor 产出的训练日志 + 检查点
输出: concrete Route B gating architecture spec + PyTorch 代码骨架

流程:
    1. 读取 monitor log → 各空间分化度/层次涌现度
    2. 测定数据固有曲率分布 (基于训练数据)
    3. 生成 Route B gating block 代码
    4. 输出架构设计文档

用法:
    python local-kb/models/analyze_route_b.py
    python local-kb/models/analyze_route_b.py --log_dir models/checkpoints/logs
"""

import argparse
import json
from pathlib import Path
from typing import Optional


# ══════════════════════════════════════════════
#  Route B Gating Block 代码生成
# ══════════════════════════════════════════════

GATING_BLOCK_TEMPLATE = '''
"""
Route B: 混合曲率 Gating Transformer Block
============================================
由 train_triple.py 的 Route A 训练数据分析生成。

源数据: {source_data}
生成时间: {timestamp}

架构:
    每个 token → 三个注意力 (球面/欧氏/双曲)
              → softmax gating (学出该 token 的曲率偏好)
              → 混合 hidden state → 下一层

空间权重初始化:
    sphere={sphere_w:.2f}, euclidean={euclidean_w:.2f}, hyperbolic={hyperbolic_w:.2f}
双曲层次: {"可用" if hierarchy else "不可用"}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperbolicAttention(nn.Module):
    """
    双曲空间注意力
    用 Poincaré 距离替代内积做 attention score
    
    score(q, k) = -d_P(q, k)  # 距离越小, 权重越大
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        
    def _poincare_score(self, q, k):
        """在 Poincaré Ball 里算 attention score"""
        q_norm = q.norm(dim=-1, keepdim=True)
        k_norm = k.norm(dim=-1, keepdim=True)
        
        # 投影到球内
        q = q / (q_norm + 1e-8) * 0.999
        k = k / (k_norm + 1e-8) * 0.999
        
        diff = q.unsqueeze(2) - k.unsqueeze(1)
        uv_norm = diff.norm(dim=-1) ** 2
        u_norm = q_norm.squeeze(-1).unsqueeze(-1)
        v_norm = k_norm.squeeze(-1).unsqueeze(-2)
        
        denom = (1 - u_norm) * (1 - v_norm)
        arg = 1 + 2 * uv_norm / (denom + 1e-8)
        dists = torch.acosh(torch.clamp(arg, min=1+1e-8))
        
        return -dists  # 负距离 = 相似度
    
    def forward(self, x):
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        
        # 双曲 score
        score = self._poincare_score(q, k)  # (B, H, L, L)
        attn = F.softmax(score / self.scale, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, L, D)
        return self.o_proj(out)


class SphericalAttention(nn.Module):
    """
    球面空间注意力
    score(q, k) = cos(q, k) — 球面的内积即 cosine 相似度
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        # 同上, 但 score 改用 cosine
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        B, L, D = x.shape
        q = F.normalize(self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim), dim=-1)
        k = F.normalize(self.k_proj(x).reshape(B, L, self.num_heads, self.head_dim), dim=-1)
        v = self.v_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        
        score = q @ k.transpose(-2, -1) * self.scale  # cosine
        attn = F.softmax(score, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, L, D)
        return self.o_proj(out)


class GatingMLP(nn.Module):
    """
    曲率 gating: 对每个 token 学出三维权重
    [w_sphere, w_euclid, w_hyper]
    """
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 3),  # 三个空间
        )
        
    def forward(self, x):
        logits = self.gate(x)  # (B, L, 3)
        return F.softmax(logits, dim=-1)  # (B, L, 3)


class MixedCurvatureBlock(nn.Module):
    """
    混合曲率 Transformer Block
    
    每个 token: 
        s_attn = SphericalAttention(x)
        e_attn = StandardAttention(x)   # 欧氏 (原始 attention)
        h_attn = HyperbolicAttention(x)
        g = GatingMLP(x)                # (B, L, 3)
        
        x' = FFN(g[0]*s_attn + g[1]*e_attn + g[2]*h_attn)
    """
    def __init__(self, dim, num_heads=8, ff_dim=None):
        super().__init__()
        ff_dim = ff_dim or dim * 4
        
        self.sphere_attn = SphericalAttention(dim, num_heads)
        self.euclid_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.hyper_attn = HyperbolicAttention(dim, num_heads)
        self.gating = GatingMLP(dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
    def forward(self, x):
        # 三路 attention
        s_out = self.sphere_attn(x)
        e_out, _ = self.euclid_attn(x, x, x)
        h_out = self.hyper_attn(x)
        
        # Gating 融合
        g = self.gating(x)  # (B, L, 3)
        mixed = (g[:, :, 0:1] * s_out + 
                 g[:, :, 1:2] * e_out + 
                 g[:, :, 2:3] * h_out)
        
        x = self.norm1(x + mixed)
        x = self.norm2(x + self.ffn(x))
        return x
'''


# ══════════════════════════════════════════════
#  分析器
# ══════════════════════════════════════════════

def analyze(log_dir: str = "models/checkpoints/logs"):
    """读取 monitor 数据, 生成 Route B 代码"""
    log_path = Path(__file__).parent / log_dir
    
    # 1. 读取分析数据
    route_b_dir = log_path / 'route_b_design'
    analysis_path = route_b_dir / 'analysis.json'
    gating_path = route_b_dir / 'gating_proposal.json'
    
    if not analysis_path.exists():
        print("⚠️ 未找到分析数据. 请先运行 train_triple.py")
        return
    
    with open(analysis_path) as f:
        analysis = json.load(f)
    
    with open(gating_path) as f:
        gating = json.load(f)
    
    print("📊 Route A 训练结果分析")
    print("=" * 60)
    print(f"  空间分化度:     {analysis.get('specialization_score', 'N/A')}")
    print(f"  双曲层次涌现:   {analysis.get('hierarchy_emergence', 'N/A')}")
    print(f"  当前 Gating 建议: {analysis.get('gating_hint', {})}")
    print()
    
    # 2. 判断 Route B 是否可行
    spec = analysis.get('specialization_score', 0)
    hier = analysis.get('hierarchy_emergence', 0)
    
    if spec > 0.4 and hier > 0.4:
        readiness = "✅ 完全可行"
    elif spec > 0.3 or hier > 0.3:
        readiness = "⚡ 接近, 建议再多训几轮"
    else:
        readiness = "⏳ 分化不足, 建议检查 LoRA 或增大 rank"
    
    print(f"  Route B 可行性: {readiness}")
    print()
    
    # 3. 生成代码
    hint = gating.get('space_weights', {})
    code = GATING_BLOCK_TEMPLATE.format(
        source_data=str(route_b_dir),
        timestamp=__import__('datetime').datetime.now().isoformat(),
        sphere_w=hint.get('sphere', 0.33),
        euclidean_w=hint.get('euclidean', 0.33),
        hyperbolic_w=hint.get('hyperbolic', 0.34),
        hierarchy=hier > 0.4,
    )
    
    # 4. 输出
    output_path = Path(__file__).parent / 'route_b_block.py'
    with open(output_path, 'w') as f:
        f.write(code)
    
    print(f"🔧 Route B Gating Block 已生成: {output_path}")
    print()
    print(f"  包含:")
    print(f"    - HyperbolicAttention (双曲 score)")
    print(f"    - SphericalAttention (cosine score)")
    print(f"    - GatingMLP (token 级曲率偏好)")
    print(f"    - MixedCurvatureBlock (完整 block)")
    print()
    
    # 5. 总结
    total_epochs = gating.get('epochs_trained', 0)
    print(f"  训练总 epoch: {total_epochs}")
    print(f"  建议 Gating 类型: {gating.get('recommended_gating', 'N/A')}")
    print(f"  空间权重 (初始化建议): {hint}")
    print(f"  {gating.get('note', '')}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, default='checkpoints/logs')
    args = parser.parse_args()
    
    analyze(args.log_dir)
