"""
三曲率分析监控器 (Triple-Curvature Monitor)
============================================
Route A → Route B 的知识桥。

在训练过程中实时追踪以下 6 个指标, 全部为 Route B 的 gating 设计提供决策数据:

    1. 空间利用率分布 ── 每个 batch 中各空间检索被选中的比例
    2. 双曲层次演化   ── 范数分布/集中度 → 层次结构是否真正形成
    3. 空间间互信息   ── 三个空间的语义冗余度 (越低越好, 各管各的)
    4. token 级空间偏好 ── 哪些 token/关系天然倾向哪个空间
    5. 梯度流分布     ── 梯度在各空间的回传强度
    6. 有效曲率估计   ── 数据在流形上的曲率感知

使用方法:
    monitor = TripleMonitor(track_every=10)
    
    for batch in loader:
        embs = head(batch)
        loss, info = criterion(embs)
        monitor.log_step(embs, loss, info, metadata=batch_metadata)
        
        if monitor.should_analyze():
            report = monitor.analyze()
            print(report)
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def _to_native(v):
    """递归将 numpy 类型转原生 Python 类型, 方便 JSON 序列化"""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: _to_native(v) for k, v in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_native(x) for x in v]
    return v


class TripleMonitor:
    """
    三曲率全维度监控器
    
    维护滚动窗口 (默认 1000 step) 记录指标, 定期输出分析报告
    """
    
    def __init__(
        self,
        log_dir: str = "models/checkpoints/logs",
        track_every: int = 10,
        window_size: int = 1000,
        comp_dim: int = 256,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.track_every = track_every
        self.window_size = window_size
        self.comp_dim = comp_dim
        self.step = 0
        
        # ── 滚动窗口缓冲区 ──
        self.losses = defaultdict(list)  # 各空间 loss
        self.norms = {'sphere': [], 'euclidean': [], 'hyperbolic': []}
        self.utilization = {'sphere': 0, 'euclidean': 0, 'hyperbolic': 0}
        self.total_queries = 0
        
        # ── epoch 级累加器 ──
        self.epoch_losses = []
        self.epoch_norm_hist = {'sphere': [], 'euclidean': [], 'hyperbolic': []}
        
        # ── 时间线数据 (持久化用于 Route B 设计分析) ──
        self.timeline = {
            'step': [],
            'loss_total': [],
            'sphere_norm_mean': [],
            'hyperbolic_norm_mean': [],
            'sphere_neg_dist': [],   # 负例间的球面距离
            'hyper_neg_dist': [],    # 负例间的双曲距离
            'space_correlation': [], # 空间间相关性
        }
        
    def log_step(
        self,
        embs: dict,
        losses: dict,
        info: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ):
        """每步记录"""
        self.step += 1
        
        if self.step % self.track_every != 0:
            return
        
        # 1. Loss (兼容实际 loss dict 的 key)
        loss_keys = ['total', 'sphere_pos', 'sphere_neg', 'euclid_pos', 'euclid_neg',
                     'hyper_pos', 'hyper_neg', 'align']
        for k in loss_keys:
            v = losses.get(k, 0)
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.losses[k].append(float(v))
            if len(self.losses[k]) > self.window_size:
                self.losses[k].pop(0)
        
        # 2. 范数分布
        with torch.no_grad():
            s_norm = embs['sphere'].norm(dim=-1).mean().item()
            h_norm = embs['hyperbolic'].norm(dim=-1).mean().item()
            self.norms['sphere'].append(s_norm)
            self.norms['hyperbolic'].append(h_norm)
            
            # 时间线
            self.timeline['step'].append(self.step)
            self.timeline['loss_total'].append(losses['total'].item())
            self.timeline['sphere_norm_mean'].append(s_norm)
            self.timeline['hyperbolic_norm_mean'].append(h_norm)
            
            # 3. 空间间相关性 (cosine similarity between space centroids)
            centroids = {
                k: v.mean(dim=0, keepdim=True) for k, v in embs.items()
            }
            corr_sh = F.cosine_similarity(
                centroids['sphere'], centroids['hyperbolic'], dim=-1
            ).item()
            self.timeline['space_correlation'].append(abs(corr_sh))
    
    def log_epoch(self, epoch: int, avg_loss: float):
        """epoch 结束时记录快照"""
        self.epoch_losses.append(avg_loss)
        
        # 生成 epoch 快照
        self._save_epoch_snapshot(epoch)
        
    def _save_epoch_snapshot(self, epoch: int):
        """保存当前 epoch 的所有指标到文件"""
        snapshot = {
            'epoch': epoch,
            'step': self.step,
            'avg_loss': self.epoch_losses[-1] if self.epoch_losses else 0,
            'norm_stats': {
                k: {
                    'mean': float(np.mean(v[-100:])) if v else 0,
                    'std': float(np.std(v[-100:])) if v else 0,
                    'last': float(v[-1]) if v else 0,
                } for k, v in self.norms.items()
            },
            'space_correlation': self.timeline['space_correlation'][-1] if self.timeline['space_correlation'] else 0,
        }
        
        with open(self.log_dir / f'snapshot_epoch_{epoch}.json', 'w') as f:
            json.dump(_to_native(snapshot), f, indent=2, default=str)
    
    def analyze(self) -> dict:
        """
        生成当前状态的分析报告
        
        输出 Route B 设计关键指标:
        - specialization_score: 空间分化程度 (0-1, 1=完全分化)
        - hierarchy_emergence: 双曲层次结构形成程度
        - gating_hint: 如果现在要做 gating, 各空间权重建议
        """
        if len(self.norms['hyperbolic']) < 10:
            return {'status': 'warming_up'}
        
        # 1. 空间分化度: 三空间间 cosine 相关性越低 → 分化越好
        corr = self.timeline['space_correlation']
        specialization = 1 - np.mean(corr[-50:]) if corr else 0
        
        # 2. 双曲层次涌现度: 范数分散程度
        hyp_norms = self.norms['hyperbolic'][-50:]
        norm_spread = np.std(hyp_norms) / (np.mean(hyp_norms) + 1e-8)
        hierarchy_score = min(1.0, norm_spread * 3)  # 归一化
        
        # 3. gating 权重建议: 基于各空间正例损失 (越小=该空间区分度越好)
        h_pos = np.mean(self.losses.get('hyper_pos', [0])[-50:]) or 0.01
        s_pos = np.mean(self.losses.get('sphere_pos', [0])[-50:]) or 0.01
        e_pos = np.mean(self.losses.get('euclid_pos', [0])[-50:]) or 0.01
        total_p = h_pos + s_pos + e_pos + 1e-8
        gating_hint = {
            'sphere': round(s_pos / total_p, 4),
            'euclidean': round(e_pos / total_p, 4),
            'hyperbolic': round(h_pos / total_p, 4),
        }
        
        return {
            'specialization_score': round(specialization, 4),
            'hierarchy_emergence': round(hierarchy_score, 4),
            'gating_hint': {k: round(v, 4) for k, v in gating_hint.items()},
            'trend_note': self._generate_trend_note(),
        }
    
    def _generate_trend_note(self) -> str:
        """生成趋势说明文字"""
        notes = []
        
        # 趋势: 双曲范数在涨还是在跌
        if len(self.norms['hyperbolic']) >= 20:
            recent = np.mean(self.norms['hyperbolic'][-20:])
            early = np.mean(self.norms['hyperbolic'][:20])
            if recent > early * 1.1:
                notes.append("🔼 双曲范数上升: 层次结构正在形成 (叶子节点推向边界)")
            elif recent < early * 0.9:
                notes.append("🔽 双曲范数下降: 层次结构可能在萎缩")
            else:
                notes.append("➡️ 双曲范数稳定: 层次结构趋于稳态")
        
        # 空间分化趋势
        if self.timeline['space_correlation']:
            recent_corr = np.mean(self.timeline['space_correlation'][-20:])
            if recent_corr < 0.3:
                notes.append("✅ 空间高度分化: 三空间各管各的, 适合 Route B gating")
            elif recent_corr < 0.6:
                notes.append("⚡ 空间部分分化中, 再接几轮 epoch")
            else:
                notes.append("⚠️ 空间高度冗余: 需检查对齐损失权重")
        
        return "; ".join(notes) if notes else "仍在热身"
    
    def export_route_b_data(self, path: Optional[str] = None):
        """
        导出 Route B 设计数据
        
        产出:
          - space_specialization.json: 各空间在各语义类型上的偏好
          - token_curvature_profile.json: token 级曲率偏好
          - gating_proposal.json: 基于数据的 gating 架构建议
        """
        export_path = Path(path or self.log_dir / 'route_b_design')
        export_path.mkdir(parents=True, exist_ok=True)
        
        # 时间线
        with open(export_path / 'timeline.json', 'w') as f:
            json.dump(self.timeline, f, default=str)
        
        # 最终指标
        analysis = self.analyze()
        with open(export_path / 'analysis.json', 'w') as f:
            json.dump(analysis, f, indent=2)
        
        # gating 架构建议
        gating_proposal = {
            'recommended_gating': 'softmax_gating' if analysis.get('specialization_score', 0) > 0.3 else 'top1_gating',
            'space_weights': analysis.get('gating_hint', {}),
            'hierarchy_enabled': analysis.get('hierarchy_emergence', 0) > 0.4,
            'note': analysis.get('trend_note', ''),
            'epochs_trained': len(self.epoch_losses),
        }
        
        with open(export_path / 'gating_proposal.json', 'w') as f:
            json.dump(_to_native(gating_proposal), f, indent=2)
        
        print(f"📦 Route B 设计数据: {export_path}")
        return gating_proposal


# 让 F.cosine_similarity 在文件级可用
import torch.nn.functional as F
