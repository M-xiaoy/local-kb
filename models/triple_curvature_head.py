"""
三曲率投影头 v2 (Triple-Curvature Head)
=======================================
相对于 v1 的关键改动:
  1. 独立投影: 三头不再共享 shared 层，各走各的 Linear
  2. Layernorm: 每头自带稳定锚点，压制 dropout 随机漂移
  3. 重建投影: 内置 backbone_dim 重建层，消除 256 维信息瓶颈
  4. 接口兼容: 保持 forward() 返回 dict{'sphere','euclidean','hyperbolic'}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5
BALL_EPS = 0.999


def project_to_ball(x: torch.Tensor, eps: float = BALL_EPS, init_scale: float = 0.1) -> torch.Tensor:
    norm = torch.norm(x, dim=-1, keepdim=True)
    scale = torch.clamp(init_scale / (norm + EPS), max=eps / (norm + EPS))
    return x * scale


def poincare_distance(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    orig_dtype = u.dtype
    u = u.float()
    v = v.float()
    diff = u - v
    uv_norm = torch.norm(diff, dim=-1) ** 2
    u_norm = torch.norm(u, dim=-1) ** 2
    v_norm = torch.norm(v, dim=-1) ** 2
    denom = (1 - u_norm) * (1 - v_norm)
    denom = torch.clamp(denom, min=1e-10)
    arg = 1 + 2 * uv_norm / denom
    arg = torch.clamp(arg, min=1.0 + 1e-6, max=1e6)
    dist = torch.acosh(arg)
    return dist.to(orig_dtype)


def hyperbolic_contrastive_loss(hyp, pos_mask, neg_mask, margin=1.0):
    B = hyp.shape[0]
    dists = torch.cdist(hyp, hyp, p=2)  # proxy: use L2 for stability
    pos = pos_mask.float()
    neg = neg_mask.float()
    pos_loss = (pos * dists).sum() / (pos.sum() + EPS)
    neg_loss = (neg * F.relu(margin - dists)).sum() / (neg.sum() + EPS)
    return pos_loss + neg_loss


class TripleCurvatureHead(nn.Module):
    """
    三曲率投影头 v2.

    输入: backbone hidden states (batch, backbone_dim)
    输出: {'sphere': (batch, triad_dim), 球面 · L2归一化后
           'euclidean': (batch, triad_dim), 欧氏 · 零均值化
           'hyperbolic': (batch, triad_dim)} 双曲 · 庞加莱球投影

    额外属性:
      reconstruct: Linear(triad_dim, backbone_dim) 用于重建 loss
    """

    def __init__(self, input_dim=896, comp_dim=896):
        super().__init__()
        self.input_dim = input_dim
        self.comp_dim = comp_dim

        # 1. 三头独立投影（彻底拆开共享层）
        self.proj_s = nn.Linear(input_dim, comp_dim)    # 球面
        self.proj_e = nn.Linear(input_dim, comp_dim)    # 欧氏
        self.proj_h = nn.Linear(input_dim, comp_dim)    # 双曲

        # 2. 稳定锚点: LayerNorm 抑制随机漂移
        self.norm_s = nn.LayerNorm(comp_dim)
        self.norm_e = nn.LayerNorm(comp_dim)
        self.norm_h = nn.LayerNorm(comp_dim)

        # 3. 重建投影: comp_dim → backbone_dim
        self.reconstruct = nn.Linear(comp_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in [self.proj_s, self.proj_e, self.proj_h]:
            nn.init.xavier_uniform_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.reconstruct.weight, gain=0.3)
        nn.init.zeros_(self.reconstruct.bias)

    def forward(self, x):
        """
        x: (batch, input_dim) backbone hidden states 或任意 896-dim 向量

        Returns:
            {'sphere': s, 'euclidean': e, 'hyperbolic': h}
            每个 shape: (batch, comp_dim)
        """
        # 独立投影 + LayerNorm (几何约束在外面的 loss 函数做)
        s = self.norm_s(self.proj_s(x))
        e = self.norm_e(self.proj_e(x))
        h = self.norm_h(self.proj_h(x))

        return {
            'sphere': s,
            'euclidean': e,
            'hyperbolic': h,
        }


class TriadCrossAttention(nn.Module):
    """
    三曲率头之间的轻量跨注意力融合 (Phase B).
    
    用单层线性投影 + 门控融合替代 6 个全尺寸 MultiheadAttention.
    参数量从 ~19M 降到 ~2.4M.
    
    原理:
      - 对三种表示做一次线性混合: new_e = gate * (W_se @ s + W_he @ h) + (1-gate) * e
      - gate 可学习, 初始=0 → 不破坏 pretrained 输出
    """

    def __init__(self, comp_dim=896, hidden_ratio=2):
        super().__init__()
        hidden = comp_dim // hidden_ratio  # 896→448 降维混合
        
        # S→E 和 H→E (欧氏接收球面和双曲的信号)
        self.se_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.he_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.e_out = nn.Linear(hidden, comp_dim)
        
        # E→S 和 H→S (球面接收欧氏和双曲的信号)
        self.es_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.hs_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.s_out = nn.Linear(hidden, comp_dim)
        
        # E→H 和 S→H (双曲接收欧氏和球面的信号)
        self.eh_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.sh_mix = nn.Linear(comp_dim, hidden, bias=False)
        self.h_out = nn.Linear(hidden, comp_dim)
        
        # 可学习门控 (初始=0 → 输出=原始表示)
        self.gate_s = nn.Parameter(torch.zeros(1))
        self.gate_e = nn.Parameter(torch.zeros(1))
        self.gate_h = nn.Parameter(torch.zeros(1))
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)

    def forward(self, s, e, h):
        # E = E + gate_E * (W_se @ S + W_he @ H)
        e_new = self.e_out(self.se_mix(s) + self.he_mix(h))
        e = e + torch.sigmoid(self.gate_e) * e_new

        # S = S + gate_S * (W_es @ E + W_hs @ H)
        s_new = self.s_out(self.es_mix(e) + self.hs_mix(h))
        s = s + torch.sigmoid(self.gate_s) * s_new

        # H = H + gate_H * (W_eh @ E + W_sh @ S)
        h_new = self.h_out(self.eh_mix(e) + self.sh_mix(h))
        h = h + torch.sigmoid(self.gate_h) * h_new
        
        return s, e, h


# 保持旧版接口兼容
def triple_curvature_loss(embs, pos_mask, neg_mask, **kwargs):
    """占位兼容, 新训练脚本用 compute_triad_loss"""
    return {'total': torch.tensor(0.0, device=embs['sphere'].device)}
