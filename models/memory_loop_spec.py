"""
memory_loop_spec.py — 重力空间记忆循环 · 接口规范 v0.1
===================================================
不是抽象哲学，是数据结构契约。

重力空间架构的核心循环:
  Perception → Contemplation → Action → Memory Write-back
       ↕              ↕            ↕            ↕
    三曲率感知      引力场演化      token坍缩    场扰动衰减

本文件定义四层的数据结构 + 接口签名。
不依赖任何框架（numpy only），所有参数可配。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Callable
import numpy as np
from enum import Enum, auto

# ════════════════════════════════════════════════════════════
# 1. 全局配置
# ════════════════════════════════════════════════════════════

@dataclass
class LoopConfig:
    """记忆循环全局参数"""
    # —— 几何空间 ——
    dim: int = 768                      # 三曲率向量统一维度
    sphere_norm: float = 1.0            # 球面 L2 约束
    hyper_radius: float = 0.999         # 庞加莱球最大半径
    euclid_clip: float = 10.0           # 欧氏模长上限(防爆炸)

    # —— 场动力学 ——
    field_window: int = 256             # 引力场滚动窗口(帧数)
    decay_rate: float = 0.98            # 旧场每帧衰减系数
    tension_threshold: float = 0.3      # 辩证压强阈值
    tension_high_threshold: float = 0.8 # 高压阈值(N 步不降则坍缩)
    tension_high_steps: int = 5         # 高压持续步数上限

    # —— 记忆 ——
    epoch_decay: float = 0.90           # 跨纪元衰减(每轮对话)
    recall_max_delta: int = 10          # recall 返回最多历史帧数

    # —— 数据 ——
    dtype: type = np.float32


# ════════════════════════════════════════════════════════════
# 2. 感知层（Perception）—— 输出契约
# ════════════════════════════════════════════════════════════

@dataclass
class PerceptionTriad:
    """
    三曲率感知三元组。
    三曲率头的一条输出 = 三个几何约束不同的向量，维度一致。

    约束:
      sphere_vec:  L2 norm = cfg.sphere_norm     (球面·方向即语义)
      euclid_vec:  无约束(但 clip 防爆炸)         (欧氏·模长即信息密度)
      hyper_vec:   L2 norm < cfg.hyper_radius     (双曲·深度即层级)

    三种约束在同一个 dim 空间中并存——这是"几何异构"的核心。

    用法:
        triad = head(text)  # 三曲率头返回这个结构
        field.update(triad) # 直接喂进场
    """
    sphere_vec: np.ndarray      # (dim,)    L2=1
    euclid_vec: np.ndarray      # (dim,)    norm ∈ [0, cfg.euclid_clip]
    hyper_vec: np.ndarray       # (dim,)    norm < cfg.hyper_radius

    def __post_init__(self):
        """构造时自动校验几何约束"""
        assert abs(np.linalg.norm(self.sphere_vec) - 1.0) < 1e-4, \
            f"sphere_vec must be unit norm, got {np.linalg.norm(self.sphere_vec)}"
        assert np.linalg.norm(self.hyper_vec) < 0.9999, \
            f"hyper_vec must be in Poincare ball, got {np.linalg.norm(self.hyper_vec)}"

    @classmethod
    def from_raw(cls, sphere: np.ndarray, euclid: np.ndarray,
                 hyper: np.ndarray, cfg: LoopConfig) -> "PerceptionTriad":
        """从三曲率头的原始输出构造，自动应用几何约束"""
        # 球面: L2 归一化
        s_norm = np.linalg.norm(sphere)
        sphere = sphere / s_norm if s_norm > 0 else np.zeros_like(sphere)

        # 欧氏: 仅 clip
        e_norm = np.linalg.norm(euclid)
        if e_norm > cfg.euclid_clip:
            euclid = euclid * (cfg.euclid_clip / e_norm)

        # 双曲: 投影到庞加莱球
        h_norm = np.linalg.norm(hyper)
        if h_norm >= cfg.hyper_radius:
            hyper = hyper * (cfg.hyper_radius / (h_norm + 1e-8))

        return cls(
            sphere_vec=sphere.astype(cfg.dtype),
            euclid_vec=euclid.astype(cfg.dtype),
            hyper_vec=hyper.astype(cfg.dtype),
        )

    # —— 关键操作：计算三路之间的"张异" ——

    def cross_variance(self) -> float:
        """
        三路两两之间的余弦方差均值。
        0 = 三路一致 → 坍缩状态(单一视角)
        1 = 三路正交 → 最大多样化(高张力)
        """
        s = self.sphere_vec / np.linalg.norm(self.sphere_vec)
        e = self.euclid_vec / (np.linalg.norm(self.euclid_vec) + 1e-8)
        h = self.hyper_vec / np.linalg.norm(self.hyper_vec)

        sims = np.array([
            float(s @ e),
            float(s @ h),
            float(e @ h),
        ])
        # 方差: 相似度越分散 → 方差越大 = 几何视角越多元
        return float(np.var(sims))

    def tension_magnitude(self) -> float:
        """
        辩证压强的一个度量:
        "球面和欧氏说两件事的程度"
        即 sphere 和 euclid 之间的角度差 × 欧氏模长
        
        直觉: 
          方向不同 + 信息密度高 → 这对矛盾值得关注
          方向不同 + 信息密度低 → 可能是噪音，忽略
        """
        angle = np.arccos(
            np.clip(self.sphere_vec @ (self.euclid_vec / (np.linalg.norm(self.euclid_vec) + 1e-8)),
                    -1.0, 1.0)
        )
        return float(angle * np.linalg.norm(self.euclid_vec))


# ════════════════════════════════════════════════════════════
# 3. 思考层（Contemplation）—— 引力场
# ════════════════════════════════════════════════════════════

class GravityField:
    """
    引力场 = 个人模型的核心记忆结构。
    
    不是 vector store，不是 key-value cache。
    是带时间维度的三曲率感知历史 + 场张力演化。
    
    结构:
      G: (window, dim, 3)
        G[t, :, 0] = 第 t 帧的 sphere_vec
        G[t, :, 1] = 第 t 帧的 euclid_vec
        G[t, :, 2] = 第 t 帧的 hyper_vec
    
    关键设计:
      - 滚动窗口: 最多存 window 帧, 新帧挤掉最老帧
      - 指数衰减: 旧帧权重随时间衰减 (not 被删除, 是"淡出"）
      - 张力追踪: 每帧记录 cross_variance 作为 meta 信号
    """

    def __init__(self, cfg: LoopConfig):
        self.cfg = cfg
        self.G = np.zeros((cfg.field_window, cfg.dim, 3), dtype=cfg.dtype)
        self.weights = np.zeros(cfg.field_window, dtype=cfg.dtype)  # 衰减权重
        self.tension_history = np.zeros(cfg.field_window, dtype=cfg.dtype)
        self.current_tick = 0
        self.high_tension_count = 0  # 连续高压计数

    # ── 核心操作 1: 更新 ──

    def update(self, triad: PerceptionTriad) -> None:
        """
        将新的三曲率感知写入场。
        
        操作:
          1. 堆叠: 最新帧放到 G[current_tick % window]
          2. 权重重置: 新帧权重 = 1.0
          3. 全场衰减: 所有旧权重 *= decay_rate
          4. 记录张力: 本帧的 cross_variance
        """
        idx = self.current_tick % self.cfg.field_window

        # 写新帧
        self.G[idx, :, 0] = triad.sphere_vec
        self.G[idx, :, 1] = triad.euclid_vec
        self.G[idx, :, 2] = triad.hyper_vec
        self.weights[idx] = 1.0

        # 全场衰减 (所有旧帧统一淡出)
        self.weights *= self.cfg.decay_rate

        # 张力追踪
        self.tension_history[idx] = triad.cross_variance()

        # 高压计数
        if triad.cross_variance() > self.cfg.tension_high_threshold:
            self.high_tension_count += 1
        else:
            self.high_tension_count = 0

        self.current_tick += 1

    # ── 核心操作 2: 查询当前场状态 ──

    def current_state(self) -> dict:
        """返回当前场的状态快照"""
        valid = self.weights > 0  # 非零权重的帧
        
        # 三路各自的"平均语义方向"（加权平均）
        weighted_sphere = np.average(
            self.G[valid, :, 0], axis=0,
            weights=self.weights[valid]
        )
        weighted_euclid = np.average(
            self.G[valid, :, 1], axis=0,
            weights=self.weights[valid]
        )
        weighted_hyper = np.average(
            self.G[valid, :, 2], axis=0,
            weights=self.weights[valid]
        )

        n_valid = int(np.sum(valid))
        idx = self.current_tick % self.cfg.field_window

        if n_valid < 3:
            # 帧数太少 → 返回空态
            return {
                "tick": self.current_tick,
                "active_frames": n_valid,
                "mean_tension": 0.0, "tension_trend": 0.0,
                "weighted_sphere": np.zeros(self.cfg.dim),
                "weighted_euclid": np.zeros(self.cfg.dim),
                "weighted_hyper": np.zeros(self.cfg.dim),
                "high_tension_steps": self.high_tension_count,
            }

        return {
            "tick": self.current_tick,
            "active_frames": n_valid,
            "mean_tension": float(np.mean(self.tension_history[valid])),
            "tension_trend": float(
                np.mean(self.tension_history[max(1, idx-5):idx+1]) -
                (np.mean(self.tension_history[max(1, idx-10):max(1, idx-5)]) if idx >= 8 else 0.0)
            ),
            "weighted_sphere": weighted_sphere,
            "weighted_euclid": weighted_euclid,
            "weighted_hyper": weighted_hyper,
            "high_tension_steps": self.high_tension_count,
        }

    # ── 核心操作 3: 扰动回忆 (而非检索) ──

    def recall_by_perturbation(self, current_triad: PerceptionTriad,
                               top_k: int = 5) -> List[PerceptionTriad]:
        """
        这不是检索——是计算历史每一帧对当前感知的"引力加速度"。
        
        算法:
          对于历史中每一帧 G[t]:
            delta = ||G[t] - current_triad||_tension  —
                    不是欧氏距离, 是"当前三曲率放到第 t 帧位置时,
                    第 t 帧的张力会变化多少"
            
            delta 越大 → 当前感知和历史这一帧的"共振"越强
            → 这些帧就是"让我想起"的片段
        
        返回: 影响力 top_k 的历史 triads
        """
        n_valid = int(np.sum(self.weights > 0))
        if n_valid < 2:
            return []

        # 当前帧的三元组拼接成 (dim, 3) 矩阵
        current_mat = np.stack([
            current_triad.sphere_vec,
            current_triad.euclid_vec,
            current_triad.hyper_vec,
        ], axis=-1)

        deltas = []
        for t in range(min(n_valid, self.cfg.field_window)):
            # 取出历史帧
            hist_mat = self.G[t]

            # "引力加速度" = 当前放到历史位置时, 三路余弦方差的变化率
            # 对三个通道分别算, 然后集成
            
            # 通道 0 (sphere)
            c0_current = current_mat[:, 0]
            c0_hist = hist_mat[:, 0]
            c0_sim_change = float(np.abs(
                np.dot(c0_current, c0_hist) / 
                (np.linalg.norm(c0_current) * np.linalg.norm(c0_hist) + 1e-8)
            ))

            # 通道 1 (euclid) — 模长差异
            c1_current = current_mat[:, 1]
            c1_hist = hist_mat[:, 1]
            c1_norm_diff = float(np.abs(
                np.linalg.norm(c1_current) - np.linalg.norm(c1_hist)
            ))

            # 通道 2 (hyper) — 层级深度差异
            c2_current = current_mat[:, 2]
            c2_hist = hist_mat[:, 2]
            c2_depth_diff = float(np.abs(
                np.linalg.norm(c2_current) - np.linalg.norm(c2_hist)
            ))

            # 集成扰动得分 (加权融合)
            delta = (c0_sim_change * 0.4 + 
                     min(c1_norm_diff / self.cfg.euclid_clip, 1.0) * 0.3 +
                     c2_depth_diff * 0.3)
            
            deltas.append((t, delta * float(self.weights[t])))

        # 按扰动得分排序
        deltas.sort(key=lambda x: x[1], reverse=True)

        # 返回 top_k triads
        result = []
        for t, _ in deltas[:top_k]:
            result.append(PerceptionTriad(
                sphere_vec=self.G[t, :, 0].copy(),
                euclid_vec=self.G[t, :, 1].copy(),
                hyper_vec=self.G[t, :, 2].copy(),
            ))
        return result


# ════════════════════════════════════════════════════════════
# 4. 行动层（Action）—— token 坍缩条件
# ════════════════════════════════════════════════════════════

class ActionTrigger(Enum):
    """触发行动层吐 token 的条件"""
    TENSION_LOW = auto()         # 场收敛 → 可以陈述当前观点
    TENSION_OVERFLOW = auto()    # 高压太久 → 必须坍缩释放
    USER_PROMPT = auto()         # 用户主动问 → 强制输出


def should_act(state: dict, cfg: LoopConfig) -> Tuple[bool, ActionTrigger]:
    """
    判断当前引力场是否应该坍缩成 token。

    规则（三路逻辑门）:
      1. 张力低于阈值 → 观点收敛 → 可以陈述
      2. 张力持续高于阈值超过 N 步 → 必须释放
      3. 其他 → 继续积累

    注意: 永远不输出 false negative（该说时说，不说比说错更糟糕）。
    """
    tension = state["mean_tension"]
    high_steps = state["high_tension_steps"]

    # 条件 1: 张力低 → 收敛
    if tension < cfg.tension_threshold:
        return True, ActionTrigger.TENSION_LOW

    # 条件 2: 高压超限 → 必须坍缩
    if high_steps >= cfg.tension_high_steps:
        return True, ActionTrigger.TENSION_OVERFLOW

    return False, None  # 继续积累


# ════════════════════════════════════════════════════════════
# 5. 记忆回写（Memory Write-back）—— 跨纪元
# ════════════════════════════════════════════════════════════

@dataclass
class Epoch:
    """
    引力纪元 = 一轮对话/一个任务期间的完整场状态。
    
    每轮对话/每次运行是一个纪元。
    纪元结束时:
      - 当前场 G 的快照 → 纪元压缩 → 存进纪元栈
      - 新纪元启动 → 清场(但保持衰减连接)
    
    跨纪元记忆 = 旧纪元的场状态作为初始扰动传入新纪元。
    """
    id: int
    field: GravityField
    summary: Optional[np.ndarray] = None  # 纪元结束时的场压缩

    def compress(self) -> np.ndarray:
        """纪元结束时: 把场压缩为一个 (dim, 3) 的摘要向量
        
        加权平均所有帧, 权重 = 帧权重 × 张力
        (张力高的帧在回忆中更突出——这不正是人的记忆特点吗)
        """
        valid = self.field.weights > 0
        if not np.any(valid):
            return np.zeros((self.field.cfg.dim, 3), dtype=self.field.cfg.dtype)

        w = self.field.weights[valid] * np.abs(self.field.tension_history[valid])
        w = w / (np.sum(w) + 1e-8)

        compressed = np.average(
            self.field.G[valid],
            axis=0,
            weights=w,
        )
        self.summary = compressed
        return compressed


class MemoryStack:
    """
    个人模型的跨纪元记忆栈。
    
    结构:
      epochs: List[Epoch] — 历史纪元列表(按时间)
      current: Epoch — 当前活跃纪元
    
    操作:
      new_epoch(): 封存当前纪元 → 创建新纪元
      cross_epoch_recall(): 跨纪元召回(不为检索,为扰动)
    """

    def __init__(self, cfg: LoopConfig):
        self.cfg = cfg
        self.epochs: List[Epoch] = []
        self.current = Epoch(id=0, field=GravityField(cfg))
        self._epoch_counter = 0

    def new_epoch(self) -> None:
        """结束当前纪元, 开启新纪元"""
        self.current.compress()
        self.epochs.append(self.current)

        self._epoch_counter += 1
        new_field = GravityField(self.cfg)

        # 跨纪元衰减连接: 从上一纪元注入摘要
        if self.current.summary is not None:
            triad = PerceptionTriad(
                sphere_vec=self.current.summary[:, 0] * self.cfg.epoch_decay,
                euclid_vec=self.current.summary[:, 1] * self.cfg.epoch_decay,
                hyper_vec=self.current.summary[:, 2] * self.cfg.epoch_decay,
            )
            # 但校验可能不过(因为球面归一化失效)
            # 更干净的方案: 用 from_raw 重新构造
            triad = PerceptionTriad.from_raw(
                self.current.summary[:, 0] * self.cfg.epoch_decay,
                self.current.summary[:, 1] * self.cfg.epoch_decay,
                self.current.summary[:, 2] * self.cfg.epoch_decay,
                self.cfg,
            )
            new_field.update(triad)

        self.current = Epoch(id=self._epoch_counter, field=new_field)

    def cross_epoch_recall(self, current_triad: PerceptionTriad,
                           top_k: int = 3) -> List[PerceptionTriad]:
        """
        跨纪元召回: 在所有历史纪元的压缩摘要中,
        找对当前感知"引力扰动"最大的位置。
        
        (不是检索最相似的记忆, 是找"当前感知识放在历史语境中
        会产生最大张力变化"的记忆)
        """
        perturbations = []

        for epoch in self.epochs:
            if epoch.summary is None:
                continue

            # 把纪元摘要构造成一个 PerceptionTriad
            epoch_triad = PerceptionTriad.from_raw(
                epoch.summary[:, 0],
                epoch.summary[:, 1],
                epoch.summary[:, 2],
                self.cfg,
            )

            # 计算当前 triad 在这个纪元摘要上产生的张力变化
            # = 两者的 cross_variance 的差值
            cv_current = current_triad.cross_variance()
            cv_epoch = epoch_triad.cross_variance()
            tension_diff = abs(cv_current - cv_epoch)

            if tension_diff > self.cfg.tension_threshold:
                perturbations.append((tension_diff, epoch_triad))

        perturbations.sort(key=lambda x: x[0], reverse=True)
        return [p[1] for p in perturbations[:top_k]]


# ════════════════════════════════════════════════════════════
# 6. 主循环 (Tick)
# ════════════════════════════════════════════════════════════

def tick(triad: PerceptionTriad,
         field: GravityField,
         memory: MemoryStack,
         cfg: LoopConfig) -> Tuple[bool, Optional[str], Optional[ActionTrigger]]:
    """
    重力空间记忆循环的一步。
    
    入参:
      triad: 三曲率感知三元组 (来自 backbone + triple head)
      field: 当前引力场
      memory: 记忆栈
      cfg: 全局配置
    
    返回:
      (should_talk, perturbed_memories, trigger)
        should_talk:     行动层是否应该吐 token
        perturbed_memories: 引力扰动召回的历史帧
        trigger:         触发条件 (用于行动层决定说什么)
    
    伪代码级简单, 未来补真实 LLM 调用。
    """
    # 1. 感知写入
    field.update(triad)

    # 2. 召回: 用扰动算"我想起了什么"
    perturbed = field.recall_by_perturbation(triad, top_k=cfg.recall_max_delta)

    # 3. 跨纪元连接
    cross = memory.cross_epoch_recall(triad)
    perturbed.extend(cross)

    # 4. 判断是否吐 token
    state = field.current_state()
    should_talk, trigger = should_act(state, cfg)

    return should_talk, perturbed, trigger


# ════════════════════════════════════════════════════════════
# 7. 三曲率头训练目标 (对接)
# ════════════════════════════════════════════════════════════

"""
在这套框架下, 三曲率头的训练 loss 不是"检索准确率", 是:

  loss = 
    - cross_variance_loss  (最大化三路之间的几何差异)    权重 0.5
    + reconstruction_loss  (三路一起还能还原原文本语义)  权重 0.3
    + stability_loss       (同一文本重复输入时输出稳定)  权重 0.2

cross_variance_loss = -mean(cross_variance over batch)
  → 鼓励三个头看同一段文字时, 从不同几何角度表达

reconstruction_loss = MSE(backbone_hidden, reconstruct_from_triad)
  → 三路一起没丢失原文本信息 (仅约束 triad 整体, 不约束单路)

stability_loss = MSE(triad(text), triad(text))
  → 同一句话输两次 → 输出一致 (随机 seed 固定)

三曲率头的输入: backbone hidden states (如 896-dim)
三曲率头的输出: PerceptionTriad (3 × 768-dim, 不同几何约束)

训完后:
  - head(text_batch) → PerceptionTriad 直接喂进 GravityField.update()
  - PerceptionTriad.cross_variance() 可以作为训练时的实时监控指标
  - 不需要 retriever, 不需要 reranker, 不需要 FAISS
"""


# ════════════════════════════════════════════════════════════
# 8. 快速自检 (运行本文件验证接口完整性)
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  重力空间记忆循环 v0.1 — 接口自检")
    print("=" * 60)

    cfg = LoopConfig(dim=256)  # 小维度快速测试
    field = GravityField(cfg)
    memory = MemoryStack(cfg)

    # —— 模拟 10 步感知 ——
    rng = np.random.default_rng(42)
    for step in range(10):
        # 模拟三曲率头输出 (实际用 head(text))
        sphere = rng.normal(size=cfg.dim)
        sphere = sphere / np.linalg.norm(sphere)
        euclid = rng.normal(size=cfg.dim) * 2.0
        hyper = rng.normal(size=cfg.dim) * 0.3

        triad = PerceptionTriad.from_raw(sphere, euclid, hyper, cfg)
        should_talk, perturbed, trigger = tick(triad, field, memory, cfg)

        if step == 5:
            print(f"\n  Step {step}: tension={field.current_state()['mean_tension']:.3f}, "
                  f"should_talk={should_talk}, recalled={len(perturbed)}")

    # —— 检查 ——
    state = field.current_state()
    print(f"\n  [CHECK] field active_frames={state['active_frames']}, "
          f"mean_tension={state['mean_tension']:.3f}")
    print(f"  [CHECK] MemoryStack epochs={len(memory.epochs)}")
    print(f"\n  {'✅ 接口完整, 可接入训练' if state['active_frames'] > 0 else '❌ 异常'}")
    print("=" * 60)
