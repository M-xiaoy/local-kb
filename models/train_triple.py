"""
三曲率嵌入器 — 训练脚本 v2 (LoRA + 全量监控 + Pairwise Loss)
==============================================================

用法:
    python local-kb/models/train_triple.py
    python local-kb/models/train_triple.py --epochs 10 --lora_rank 16
"""

import argparse
import json
import sys
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.triple_curvature_head import (
    TripleCurvatureHead,
    triple_curvature_loss,
    hyperbolic_contrastive_loss,
    poincare_distance,
    project_to_ball,
    EPS,
)
from models.triple_monitor import TripleMonitor

# ═══════════════════════════════════
#  Config
# ═══════════════════════════════════

KB_DATA_DIR = Path(__file__).parent.parent / 'data'
SPHERES_PATH = KB_DATA_DIR / 'spheres' / 'spheres.json'
BACKBONE_NAME = "Qwen/Qwen2.5-0.5B"


# ═══════════════════════════════════
#  LoRA
# ═══════════════════════════════════

class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, rank: int = 16, alpha: float = 32):
        super().__init__()
        self.original = original
        self.original.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        dtype = original.weight.dtype
        in_dim, out_dim = original.weight.shape[1], original.weight.shape[0]
        self.A = nn.Parameter((torch.randn(in_dim, rank) * 0.01).to(dtype))
        self.B = nn.Parameter(torch.zeros(rank, out_dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original(x) + (x @ self.A @ self.B) * self.scaling


def add_lora(model, num_layers=2, rank=16):
    """在最后 num_layers 层的 QKV+O 上挂 LoRA"""
    if rank == 0:
        print("🔧 LoRA: 禁用 (rank=0), 只训练投影头")
        return model, []
    if hasattr(model, 'layers'):
        layers = model.layers
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        layers = model.transformer.h
    else:
        print("⚠️ 找不到 transformer layers, 只训练投影头")
        return model, []

    target = layers[-num_layers:]
    lora_params = []

    for layer in target:
        for name in ['self_attn.q_proj', 'self_attn.k_proj',
                      'self_attn.v_proj', 'self_attn.o_proj']:
            parts = name.split('.')
            mod = layer
            for p in parts[:-1]:
                mod = getattr(mod, p, None)
                if mod is None:
                    break
            if mod is None:
                continue
            lin = getattr(mod, parts[-1], None)
            if lin is None or not isinstance(lin, nn.Linear):
                continue
            lora = LoRALinear(lin, rank=rank)
            setattr(mod, parts[-1], lora)
            lora_params.extend([lora.A, lora.B])

    n = len(lora_params) // 2
    print(f"🔧 LoRA: {num_layers} 层 × 4 投影 = {n} 适配器, {sum(p.numel() for p in lora_params):,} 参数")
    return model, lora_params


# ═══════════════════════════════════
#  Pairwise 损失 (比 mask 矩阵更稳定)
# ═══════════════════════════════════

def pairwise_triple_loss(embs_a, embs_b, labels, margin_s=0.5, margin_e=1.0, margin_h=1.0, hyp_scale=0.1):
    """
    对每一对 (a_i, b_i) 算三曲率损失
    
    embs_a, embs_b: {'sphere': (B, D), 'euclidean': (B, D), 'hyperbolic': (B, D)}
    labels: (B,) — 1.0 = 正例, 0.0 = 负例
    """
    B = labels.shape[0]
    pos = (labels == 1.0)
    neg = (labels == 0.0)
    
    # 球面: cosine 距离 = 1 - sim
    s_sim = (embs_a['sphere'] * embs_b['sphere']).sum(dim=-1)  # (B,)
    s_pos = (1 - s_sim)[pos].mean() if pos.sum() > 0 else 0
    s_neg = F.relu(s_sim[neg] + margin_s).mean() if neg.sum() > 0 else 0
    
    # 欧氏: L2 距离
    e_dist = torch.norm(embs_a['euclidean'] - embs_b['euclidean'], dim=-1)
    e_pos = e_dist[pos].mean() if pos.sum() > 0 else 0
    e_neg = F.relu(margin_e - e_dist[neg]).mean() if neg.sum() > 0 else 0
    
    # 双曲: Poincaré 距离
    h_dist = poincare_distance(embs_a['hyperbolic'], embs_b['hyperbolic'])
    h_pos = h_dist[pos].mean() if pos.sum() > 0 else 0
    h_neg = F.relu(margin_h - h_dist[neg]).mean() if neg.sum() > 0 else 0
    
    # 对齐 (只对正例)
    align = 0
    if pos.sum() > 0:
        align = F.mse_loss(
            F.normalize(embs_a['sphere'][pos], dim=-1),
            F.normalize(embs_a['hyperbolic'][pos], dim=-1)
        ) + F.mse_loss(
            F.normalize(embs_b['sphere'][pos], dim=-1),
            F.normalize(embs_b['hyperbolic'][pos], dim=-1)
        )
    
    total = s_pos + s_neg + e_pos + e_neg + hyp_scale * (h_pos + h_neg) + 0.3 * align
    
    return {
        'total': total,
        'sphere_pos': s_pos, 'sphere_neg': s_neg,
        'euclid_pos': e_pos, 'euclid_neg': e_neg,
        'hyper_pos': h_pos, 'hyper_neg': h_neg,
        'align': align,
    }


# ═══════════════════════════════════
#  Dataset
# ═══════════════════════════════════

class KBChunkDataset(Dataset):
    def __init__(self, max_chunks=5000, max_pairs=10000):
        with open(SPHERES_PATH, 'r', encoding='utf-8') as f:
            reg = json.load(f)
        spheres = list(reg.get('spheres', {}).values())

        doc_groups = {}
        for s in spheres:
            src = s.get('source_file', 'unknown')
            text = s.get('text', '')
            if text and len(text) > 10:
                doc_groups.setdefault(src, []).append(text)

        self.texts = []
        for _, ts in doc_groups.items():
            self.texts.extend(ts[:max_chunks // len(doc_groups)])
        self.texts = self.texts[:max_chunks]

        # 正例: 同源相邻 chunk
        self.pairs = []
        offset = 0
        for _, ts in doc_groups.items():
            for i in range(min(len(ts), max_chunks // len(doc_groups))):
                abs_i = offset + i
                if i > 0:
                    self.pairs.append((abs_i - 1, abs_i, 1.0))
            offset += min(len(ts), max_chunks // len(doc_groups))

        # 负例
        if len(doc_groups) >= 2:
            srcs = list(doc_groups.keys())
            for _ in range(len(self.pairs) * 2):
                s1, s2 = random.sample(srcs, 2)
                t1 = random.choice(doc_groups[s1])
                t2 = random.choice(doc_groups[s2])
                if t1 in self.texts and t2 in self.texts:
                    i1 = self.texts.index(t1)
                    i2 = self.texts.index(t2)
                    if i1 != i2:
                        self.pairs.append((i1, i2, 0.0))
        elif len(self.texts) >= 10:
            for _ in range(len(self.pairs) * 2):
                i1 = random.randrange(len(self.texts))
                i2 = random.randrange(len(self.texts))
                if abs(i1 - i2) > 3:
                    self.pairs.append((i1, i2, 0.0))

        self.pairs = self.pairs[:max_pairs]
        print(f"📚 Dataset: {len(self.texts)} chunks, {len(self.pairs)} pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, b, label = self.pairs[idx]
        return {'text_a': self.texts[a], 'text_b': self.texts[b],
                'label': torch.tensor(label), 'idx_a': a, 'idx_b': b}


# ═══════════════════════════════════
#  Trainer v2
# ═══════════════════════════════════

class TripleCurvatureTrainerV2:
    def __init__(self, device='cuda', lora_rank=16, lora_layers=2, track_every=10):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Device: {self.device}")

        from transformers import AutoModel, AutoTokenizer, AutoConfig
        cfg = AutoConfig.from_pretrained(BACKBONE_NAME, trust_remote_code=True)
        input_dim = cfg.hidden_size
        print(f"📥 {BACKBONE_NAME} (hidden={input_dim})...")

        t0 = time.time()
        self.backbone = AutoModel.from_pretrained(
            BACKBONE_NAME, torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True, local_files_only=True,
        )
        self.backbone.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            BACKBONE_NAME, trust_remote_code=True, local_files_only=True,
        )
        print(f"   ✓ {time.time()-t0:.1f}s")

        # LoRA 挂在 fp32 backbone 上
        self.backbone, self.lora_params = add_lora(self.backbone, lora_layers, lora_rank)
        self.backbone = self.backbone.to(self.device)

        # Head: fp32
        self.head = TripleCurvatureHead(input_dim=input_dim, comp_dim=256).to(self.device)

        self.monitor = TripleMonitor(track_every=track_every)

        all_p = list(self.head.parameters()) + (self.lora_params or [])
        print(f"   Trainable: {sum(p.numel() for p in all_p):,} params")

    def encode_texts(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=512, return_tensors='pt').to(self.device)
        # 无 LoRA 时用 no_grad 省显存 + 防梯度溢出
        if not self.lora_params:
            with torch.no_grad():
                out = self.backbone(**inputs, output_hidden_states=True)
                return out.last_hidden_state.mean(dim=1).float()
        # 有 LoRA 时需要梯度回传
        out = self.backbone(**inputs, output_hidden_states=True)
        return out.last_hidden_state.mean(dim=1)

    def train_epoch(self, loader, optimizer, epoch, scheduler=None):
        self.head.train()
        if self.lora_params:
            for p in self.lora_params:
                p.requires_grad_(True)

        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(pbar):
            all_texts = batch['text_a'] + batch['text_b']
            hidden = self.encode_texts(all_texts)
            embs = self.head(hidden)

            bs = len(batch['text_a'])
            embs_a = {k: v[:bs] for k, v in embs.items()}
            embs_b = {k: v[bs:] for k, v in embs.items()}
            labels = batch['label'].to(self.device)

            losses = pairwise_triple_loss(embs_a, embs_b, labels)

            optimizer.zero_grad()
            losses['total'].backward()
            all_params = list(self.head.parameters()) + self.lora_params
            gn = torch.nn.utils.clip_grad_norm_(all_params, 5.0, norm_type=2.0) if all_params else 0
            optimizer.step()

            total_loss += losses['total'].item()

            # Monitor
            all_embs = {k: torch.cat([embs_a[k], embs_b[k]]) for k in embs}
            self.monitor.log_step(all_embs, losses)

            pbar.set_postfix({
                'L': f"{losses['total'].item():.3f}",
                'S': f"{losses.get('sphere_pos',0):.2f}",
                'H': f"{losses.get('hyper_pos',0):.2f}",
                'g': f"{gn:.2f}",
            })

        if scheduler:
            scheduler.step()
        avg = total_loss / len(loader)
        self.monitor.log_epoch(epoch, avg)
        report = self.monitor.analyze()
        if report.get('specialization_score', 0) > 0:
            print(f"\n📊 Route B 指标:")
            print(f"   分化度={report.get('specialization_score'):.3f} "
                  f"层次={report.get('hierarchy_emergence'):.3f}")
            print(f"   Gating: {report.get('gating_hint')}")
        return avg

    def train(self, epochs=5, batch_size=4, lr=1e-4, lora_lr=1e-5):
        dataset = KBChunkDataset()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        param_groups = [{'params': self.head.parameters(), 'lr': lr}]
        if self.lora_params:
            param_groups.append({'params': self.lora_params, 'lr': lora_lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        ckpt_dir = Path(__file__).parent / 'checkpoints'
        ckpt_dir.mkdir(exist_ok=True)

        for ep in range(1, epochs + 1):
            t0 = time.time()
            avg = self.train_epoch(loader, optimizer, ep, scheduler)
            print(f"  ── Epoch {ep}/{epochs} | loss={avg:.4f} | {time.time()-t0:.0f}s ──")
            self.monitor.export_route_b_data()

        torch.save(self.head.state_dict(), ckpt_dir / 'triple_head_final.pt')
        print(f"\n✅ Done. Model: {ckpt_dir / 'triple_head_final.pt'}")
        final = self.monitor.export_route_b_data()
        print(f"🏗️  Route B: gating={final.get('recommended_gating')}, "
              f"weights={final.get('space_weights')}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lora_lr', type=float, default=1e-5)
    p.add_argument('--lora_rank', type=int, default=8)
    p.add_argument('--lora_layers', type=int, default=2)
    p.add_argument('--device', type=str, default='cuda')
    args = p.parse_args()

    t = TripleCurvatureTrainerV2(device=args.device, lora_rank=args.lora_rank,
                                  lora_layers=args.lora_layers)
    t.train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lora_lr=args.lora_lr)
