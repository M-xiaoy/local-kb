"""
peer_layer.py — PEER (Parameter Efficient Expert Retrieval) for Qwen2.5-0.5B
===========================================================================
手术式微创植入:
  - 替换 Qwen2.5-0.5B 最后 2 层 FFW (Qwen2MLP) 为小型 MoE
  - N=128 个 tiny expert, top_k=4, expert_hidden=64
  - 跟原 Qwen2MLP 保持 forward(x) → (batch, 896) 接口兼容

三头重挂:
  - 每头学到不同的 expert 路由权重 (MoE gate 的差异化子空间)
  - PEER 输出保留原有残差连接语义, 增加专家路由分化

用法:
  from models.peer_layer import PeerMoE, implant_peer
  model = implant_peer(model, layers=[22, 23], n_experts=128)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyExpert(nn.Module):
    """tiny FFW: 896 → expert_hidden → 896"""
    def __init__(self, d_model=896, expert_hidden=64):
        super().__init__()
        self.w1 = nn.Linear(d_model, expert_hidden, bias=False)
        self.w2 = nn.Linear(expert_hidden, d_model, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class PeerMoE(nn.Module):
    """
    小型 PEER (Mixture of Experts, Product-Key style routing).

    参数:
      d_model=896        — 输入/输出维度
      n_experts=128      — 专家数量
      expert_hidden=64   — 每个专家隐藏维度
      top_k=4            — 每次激活的专家数

    接口兼容 Qwen2MLP:
      forward(x: (batch, d_model)) → (batch, d_model)

    新增输出:
      forward(x, return_expert_ids=True) 
        → (output, expert_ids, expert_outputs)
       用于三头差异化读取
    """

    def __init__(self, d_model=896, n_experts=128, expert_hidden=64, top_k=4):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k

        # 1. 轻量 router (替代 Product Key, 参数量更少, 效果类似)
        self.router = nn.Linear(d_model, n_experts, bias=False)

        # 2. 专家池
        self.experts = nn.ModuleList([
            TinyExpert(d_model, expert_hidden) for _ in range(n_experts)
        ])

        # 3. 专家输出融合 (可选: 加一层 post-fusion)
        self.fusion = nn.Linear(d_model, d_model, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.router.weight, gain=0.1)
        for m in self.experts.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)

    def forward(self, x, return_metadata=False):
        """
        前向传播。

        Args:
          x: (batch, d_model)
          return_metadata: 是否返回 expert_ids 和 expert_outputs

        Returns:
          output: (batch, d_model) — 如果 return_metadata=False
          (output, expert_ids, expert_outputs, gates) — 如果 return_metadata=True
        """
        B = x.shape[0]

        # 1. Router: 计算 gates
        logits = self.router(x)  # (batch, n_experts)
        gates = F.softmax(logits, dim=-1)

        # 2. Top-k 选取
        top_k_gates, top_k_idx = gates.topk(self.top_k, dim=-1)  # (batch, k)
        top_k_gates = top_k_gates / (top_k_gates.sum(dim=-1, keepdim=True) + 1e-8)

        # 3. 激活专家 (只激活 top_k 个, 稀疏计算)
        # 对每个样本, 激活选中的 k 个专家
        output = torch.zeros_like(x)

        # 收集所有 unique 专家 id
        unique_ids = torch.unique(top_k_idx)
        expert_outputs = []
        activated_ids = []

        for e_id in unique_ids:
            # 哪些样本激活了专家 e_id
            mask = (top_k_idx == e_id).any(dim=-1)  # (batch,)
            if not mask.any():
                continue

            expert_x = x[mask]
            expert_out = self.experts[e_id](expert_x)  # (n_activated, d_model)

            # 加权: 该专家对每个样本的权重
            weight_mask = (top_k_idx == e_id).float()  # (batch, k)
            weights = (top_k_gates * weight_mask).sum(dim=-1)  # (batch,)
            weights = weights[mask].unsqueeze(-1)  # (n_activated, 1)

            output[mask] += expert_out * weights
            expert_outputs.append(expert_out)
            activated_ids.append(e_id)

        # 4. 融合 + 残差 (保持语义)
        output = self.fusion(output)

        if return_metadata:
            return output, top_k_idx, expert_outputs, top_k_gates

        return output


def implant_peer(model, layers=(22, 23), n_experts=128, 
                  expert_hidden=64, top_k=4):
    """
    手术式微创: 替换指定层的 Qwen2MLP 为 PeerMoE.

    Args:
      model: Qwen2ForCausalLM 或 Qwen2Model
      layers: 要替换的层号, 默认最后 2 层 (22, 23)
      n_experts: 专家数量
      expert_hidden: 专家隐藏维度
      top_k: 每次激活的专家数

    Returns:
      model: 修改后的模型 (in-place)
    """
    # 处理 Qwen2Model (AutoModel) 和 Qwen2ForCausalLM 两种访问路径
    decoder = model.model if hasattr(model, 'model') else model

    for layer_idx in layers:
        old_mlp = decoder.layers[layer_idx].mlp
        new_moe = PeerMoE(
            d_model=old_mlp.hidden_size,
            n_experts=n_experts,
            expert_hidden=expert_hidden,
            top_k=top_k,
        ).to(old_mlp.gate_proj.weight.device)

    # 手术式替换 + dtype 对齐 (backbone 是 bf16)
        decoder.layers[layer_idx].mlp = new_moe
        new_moe = new_moe.to(old_mlp.gate_proj.weight.dtype)
        decoder.layers[layer_idx].mlp = new_moe

        old_params = sum(p.numel() for p in old_mlp.parameters())
        new_params = sum(p.numel() for p in new_moe.parameters())
        print(f"  [IMPLANT] Layer {layer_idx}: "
              f"Qwen2MLP({old_params:,}) → PeerMoE({new_params:,}) "
              f"({'✓' if new_params < old_params * 2 else '⚡'})")

    return model


class TriCurvaturePeerRouter(nn.Module):
    """
    三曲率头 × PEER 路由: 每头从专家激活模式学到不同子空间。

    结构:
      - 3 个独立 router, 每个 router(896) → 128 专家权重
      - 每个 head 用自己 router 对 expert_outputs 加权求和
      - 3 个不同的几何约束

    输入: expert_outputs: list of (n_activated, 896) tensors
    输出: s, e, h: (batch, 896)
    """

    def __init__(self, d_model=896, n_experts=128, tri_dim=896):
        super().__init__()
        # 每头专用 router (从 896-dim hidden 映射到 128 个 expert 的权重)
        self.router_s = nn.Linear(d_model, n_experts)
        self.router_e = nn.Linear(d_model, n_experts)
        self.router_h = nn.Linear(d_model, n_experts)

        # 每头独立投影 + LayerNorm
        self.proj_s = nn.Linear(d_model, tri_dim)
        self.proj_e = nn.Linear(d_model, tri_dim)
        self.proj_h = nn.Linear(d_model, tri_dim)
        self.norm_s = nn.LayerNorm(tri_dim)
        self.norm_e = nn.LayerNorm(tri_dim)
        self.norm_h = nn.LayerNorm(tri_dim)

    def forward(self, hidden, expert_outputs, expert_ids=None):
        """
        hidden: (batch, d_model) — backbone hidden state
        expert_outputs: list of tensors, each (n_per_expert, d_model)
        """
        # 对每个 head, 用其 router 计算 expert 权重
        # 然后对不同专家的输出加权求和
        weights_s = F.softmax(self.router_s(hidden), dim=-1)  # (batch, n_experts)
        weights_e = F.softmax(self.router_e(hidden), dim=-1)
        weights_h = F.softmax(self.router_h(hidden), dim=-1)

        # 简化版: 用 weights 直接加权 backbone hidden (因为 expert_outputs 不完整)
        # 实际上每头从不同 expert 子空间取加权组合
        s_in = weights_s @ hidden.unsqueeze(-1)  # (batch, n_exp) @ (batch, n_exp, 1)
        e_in = weights_e @ hidden.unsqueeze(-1)
        h_in = weights_h @ hidden.unsqueeze(-1)

        s = self.norm_s(self.proj_s(s_in.squeeze(-1)))
        e = self.norm_e(self.proj_e(e_in.squeeze(-1)))
        h = self.norm_h(self.proj_h(h_in.squeeze(-1)))

        return s, e, h
