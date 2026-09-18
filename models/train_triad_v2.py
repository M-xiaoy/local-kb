"""
三曲率对抗训练 v4 — 跨注意力融合 (Phase B)
===========================================
改动相对于 v3:
  1. 架构: 添加 TriadCrossAttention 跨头融合
  2. Stab: 第二次 forward 加高斯噪声 (修复 stab_loss=0 bug)
  3. Loss: 增加 cross_var 权重至 0.6, 降低 recon 到 0.2
  4. 训练: 增至 1000 步, 更激进的分组 LR

用法: CUDA_VISIBLE_DEVICES=0 python models/train_triad_v2.py
"""
import sys, os, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset

from models.triple_curvature_head import (
    TripleCurvatureHead, EPS
)

# ═══ Config ═══
KB_DIR = Path(__file__).parent.parent
SPHERES_PATH = KB_DIR / 'data' / 'spheres' / 'spheres.json'
BACKBONE_NAME = "Qwen/Qwen2.5-0.5B"
CKPT_DIR = Path(__file__).parent / 'checkpoints'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

TRIAD_DIM = 896        # 三曲率统一维度 (Phase A: 升到 896 消瓶颈)
BATCH_SIZE = 16        # 先跑通再拉大
LR = 5e-4              # Phase B: 提高 lr 增加分化速度
MAX_STEPS = 1000        # Phase B: 增至 1000 步
EVAL_STEPS = 100        # Phase B: 减少打印频率
GRAD_CLIP = 2.0        # Phase B: 放宽梯度裁剪，让分化更激进
CURVATURE_PENALTY_W = 0.05  # Phase B: 降低曲率惩罚，减少 h_norm 钉在 0.99
STAB_NOISE = 0.05      # Phase B: 第二次 forward 加的噪声 std

# 红线阈值 (Phase B 重新设定)
THRESHOLD = {
    'cross_var_min': 0.45,  # 1000 步预期
    'recon_max': 0.5,       # 更严格的 recon (因为无信息瓶颈)
    'stab_max': 0.15,       # 有噪声后 stab 不会 0 了
}


# ═══ Dataset ═══
class TriadDataset(Dataset):
    def __init__(self, max_samples=2000):
        with open(SPHERES_PATH, encoding='utf-8') as f:
            data = json.load(f)
        spheres = list(data.get('spheres', {}).values())
        self.texts = [s.get('text', '')[:512] for s in spheres]
        self.texts = [t for t in self.texts if len(t) > 20]
        self.texts = self.texts[:max_samples]
        print(f"[DATA] {len(self.texts)} texts")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]


# ── 几何约束 ──
def project_sphere(s):
    return F.normalize(s, p=2, dim=-1)

def project_euclid(e):
    return e - torch.mean(e, dim=-1, keepdim=True)

def project_hyper(h):
    norm = torch.norm(h, dim=-1, keepdim=True)
    scale = torch.clamp(0.99 / (norm + EPS), max=1.0)
    return h * scale


# ── 对抗损失 (v3) ──
def compute_triad_loss_v4(s, e, h, target, s2, e2, h2, recon_layer):
    """
    v4 Loss (Phase B)。
    
    改动:
      - cross_var 权重提高到 0.6 (更激进地推动分化)
      - recon 降低到 0.2 (因为 comp_dim=896 无信息瓶颈 → recon 应该更容易)
    """
    # 1. Cross Variance (对抗)
    sim_se = F.cosine_similarity(s, e, dim=-1).abs()
    sim_sh = F.cosine_similarity(s, h, dim=-1).abs()
    sim_eh = F.cosine_similarity(e, h, dim=-1).abs()
    sim_stack = torch.stack([sim_se, sim_sh, sim_eh], dim=-1)
    cross_var = torch.var(sim_stack, dim=-1).mean()

    # 2. 语义重建 (欧氏头 → recon_layer → 896)
    e_recon = recon_layer(e)
    recon_loss = F.mse_loss(e_recon, target)

    # 3. 稳定性 (有噪声后这不会恒=0 了)
    stab_loss = (F.mse_loss(s, s2) + F.mse_loss(e, e2) + F.mse_loss(h, h2)) / 3.0

    # 4. 双曲曲率惩罚: 防双曲头退化成欧氏或太靠近球面
    h_norm = torch.norm(h, dim=-1).mean()
    curvature_penalty = F.relu(0.2 - h_norm) + F.relu(h_norm - 0.93)

    # 5. 总损失 (v4 权重: 更激进分化)
    loss = (-0.6 * cross_var +
            0.2 * recon_loss +
            0.15 * stab_loss +
            CURVATURE_PENALTY_W * curvature_penalty)

    return loss, {
        'cross_var': cross_var.item(),
        'recon': recon_loss.item(),
        'stab': stab_loss.item(),
        'h_norm': h_norm.item(),
    }


# ── 训练器 ──
class TriadTrainerV3:
    def __init__(self):
        self.device = torch.device(DEVICE)
        print(f"[SETUP] device={self.device}")

        t0 = time.time()
        from transformers import AutoModel, AutoTokenizer, AutoConfig

        # Backbone + 解冻最后 2 层
        cfg = AutoConfig.from_pretrained(BACKBONE_NAME, trust_remote_code=True,
                                          local_files_only=True)
        bb_dim = cfg.hidden_size  # 896
        print(f"[BACKBONE] {BACKBONE_NAME} hidden={bb_dim}")

        # 不传 device_map='auto'，手动控制
        # 不传 device_map='auto'，手动控制
        self.backbone = AutoModel.from_pretrained(
            BACKBONE_NAME, torch_dtype=torch.float16,
            trust_remote_code=True, local_files_only=True,
        )
        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()
        # 保持 backbone 完全冻结
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        print(f"  backbone frozen, on {self.backbone.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            BACKBONE_NAME, trust_remote_code=True, local_files_only=True,
        )
        print(f"  loaded in {time.time()-t0:.1f}s")

        # TripleCurvatureHead v2 — 每头从不同 backbone 层取信号
        self.head = TripleCurvatureHead(input_dim=bb_dim, comp_dim=TRIAD_DIM)
        self.head = self.head.to(self.device)
        self.head.train()
        h_params = sum(p.numel() for p in self.head.parameters())
        print(f"[HEAD] v2 params={h_params:,}")
        print(f"  sphere←layer 22 | euclid←layer 23 | hyper←layer 24 | recon=last")

        # 分组优化器 (只有 head, 不含 cross_attn)
        optim_groups = [
            {'params': list(self.head.proj_s.parameters()), 'lr': LR * 1.0},
            {'params': list(self.head.proj_e.parameters()), 'lr': LR * 1.5},
            {'params': list(self.head.proj_h.parameters()), 'lr': LR * 0.8},
            {'params': list(self.head.reconstruct.parameters()), 'lr': LR * 1.0},
            {'params': list(self.head.norm_s.parameters()) + list(self.head.norm_e.parameters()) + list(self.head.norm_h.parameters()),
             'lr': 1e-5},
        ]
        self.optimizer = torch.optim.AdamW(optim_groups, weight_decay=0.01)
        total_trainable = sum(p.numel() for g in optim_groups for p in g['params'])
        print(f"[OPTIM] groups: sphere={LR:.0e} euclid={LR*1.5:.0e} hyper={LR*0.8:.0e}")
        print(f"  total trainable: {total_trainable:,}")

        self.target_backbone = self.backbone

        # 数据
        dataset = TriadDataset(max_samples=2000)
        self.loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=0, collate_fn=lambda x: list(x))

    def encode_multi(self, texts):
        """文本 → backbone hidden states from layers 22, 23, 24"""
        inputs = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=256, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self.backbone(**inputs, output_hidden_states=True)
            hs = out.hidden_states  # tuple of 25: [embedding, layer0, ..., layer23]
            # layer 22 = hs[22], layer 23 = hs[23], layer 24 (last) = hs[24]
            h22 = hs[22].mean(dim=1).float()
            h23 = hs[23].mean(dim=1).float()
            h24 = hs[24].mean(dim=1).float()
            return h22, h23, h24

    def encode_target(self, texts):
        """文本 → layer 24 (重建目标)"""
        inputs = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=256, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self.target_backbone(**inputs, output_hidden_states=True)
            return out.hidden_states[24].mean(dim=1).float()

    def train_step(self, texts):
        """单步训练 (Phase B v2: 分层取信号)"""
        h22, h23, h24 = self.encode_multi(texts)
        target = self.encode_target(texts)

        # 第一次 forward: 每头从不同 backbone 层读取
        s = self.head.norm_s(self.head.proj_s(h22))
        e = self.head.norm_e(self.head.proj_e(h23))
        h = self.head.norm_h(self.head.proj_h(h24))

        # 几何约束强制投影
        s = project_sphere(s)
        e = project_euclid(e)
        h = project_hyper(h)

        # 第二次 forward: 同层 + 噪声
        s2 = self.head.norm_s(self.head.proj_s(h22 + torch.randn_like(h22) * STAB_NOISE))
        e2 = self.head.norm_e(self.head.proj_e(h23 + torch.randn_like(h23) * STAB_NOISE))
        h2 = self.head.norm_h(self.head.proj_h(h24 + torch.randn_like(h24) * STAB_NOISE))
        s2 = project_sphere(s2)
        e2 = project_euclid(e2)
        h2 = project_hyper(h2)

        # Loss (v4)
        loss, metrics = compute_triad_loss_v4(
            s, e, h, target, s2, e2, h2, self.head.reconstruct
        )

        # Backward + gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.head.parameters(), GRAD_CLIP)
        self.optimizer.step()

        return metrics

    def train(self, max_steps=1000):
        print(f"\n{'='*60}")
        print(f"  三曲率训练 v5 — 分层取信号 (Phase B v2)")
        print(f"  batch={BATCH_SIZE} lr={LR} steps={max_steps}")
        print(f"  架构: sphere←L22 | euclid←L23 | hyper←L24 | noise+stab")
        print(f"  Loss: -0.6*cv + 0.2*recon + 0.15*stab")
        print(f"  红线(cv>{THRESHOLD['cross_var_min']} recon<{THRESHOLD['recon_max']} stab<{THRESHOLD['stab_max']})")
        print(f"{'='*60}")

        step = 0
        epoch = 0
        log_buffer = []
        best_cv = -1.0

        CKPT_DIR.mkdir(parents=True, exist_ok=True)

        while step < max_steps:
            epoch += 1
            for batch in self.loader:
                if step >= max_steps:
                    break
                metrics = self.train_step(batch)
                step += 1
                log_buffer.append((step, metrics))

                if step % 50 == 0:
                    avg = {k: np.mean([l[1][k] for l in log_buffer[-50:]])
                           for k in metrics}
                    print(f"  step={step:5d} | "
                          f"cv={avg['cross_var']:.4f} | "
                          f"recon={avg['recon']:.4f} | "
                          f"stab={avg['stab']:.4f} | "
                          f"h_norm={avg['h_norm']:.3f}")

                if step % EVAL_STEPS == 0:
                    cv = metrics['cross_var']
                    if cv > best_cv:
                        best_cv = cv
                        torch.save({
                            'head': self.head.state_dict(),
                            'backbone_layers': [p.data.clone() for p in
                                [p for p in self.backbone.parameters() if p.requires_grad][:4]],
                            'step': step, 'cv': cv,
                        }, CKPT_DIR / f'triad_v5_step{step}_cv{cv:.3f}.pt')
                        print(f"  ★ best cv={cv:.3f} → saved")

                    # 红线诊断
                    flags = []
                    if cv < THRESHOLD['cross_var_min']:
                        flags.append(f"cv({cv:.3f})<{THRESHOLD['cross_var_min']}")
                    if metrics['recon'] > THRESHOLD['recon_max']:
                        flags.append(f"recon({metrics['recon']:.3f})>{THRESHOLD['recon_max']}")
                    if metrics['stab'] > THRESHOLD['stab_max']:
                        flags.append(f"stab({metrics['stab']:.3f})>{THRESHOLD['stab_max']}")

                    if flags:
                        print(f"  ⚠️  {', '.join(flags)}")
                    else:
                        print(f"  ✅ 全部达标")

        torch.save(self.head.state_dict(), CKPT_DIR / 'triad_v5_final.pt')
        print(f"\n✅ 完成. best_cv={best_cv:.4f}")
        return log_buffer


if __name__ == '__main__':
    trainer = TriadTrainerV3()
    logs = trainer.train(max_steps=1000)
    print("\n📊 最后 10 步:")
    for step, m in logs[-10:]:
        print(f"  step={step:5d} cv={m['cross_var']:.4f} recon={m['recon']:.4f} "
              f"stab={m['stab']:.4f} h_norm={m['h_norm']:.3f}")
