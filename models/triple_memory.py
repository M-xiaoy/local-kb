"""
三曲率记忆库 (Triple-Curvature Memory)
======================================
模型推理时自动维护的记忆库。三路索引并行:
  - 球面索引: FAISS InnerProduct (cosine ≈ 球面距离)
  - 欧氏索引: FAISS L2
  - 双曲索引: 自定义 Poincaré Ball 近邻搜索 (fallback 暴力)

用法:
    memory = TripleCurvatureMemory(dim=256)
    memory.store(text, embs, metadata)
    results = memory.query(query_embs, top_k=5)
"""

import pickle
import os
from pathlib import Path
from typing import Optional

import faiss
import numpy as np


class HyperbolicIndex:
    """
    双曲空间的暴力索引 (Poincaré Ball 近邻)
    FAISS 原生不支持 Poincaré 距离, 这里暴力兜底
    
    当数据量 > 50000 时, 先用欧氏 FAISS 粗筛再重排
    """
    
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.empty((0, dim), dtype=np.float32)
        
    def add(self, vectors: np.ndarray):
        if self.vectors.shape[0] == 0:
            self.vectors = vectors.astype(np.float32)
        else:
            self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
    
    def search(self, query: np.ndarray, k: int) -> tuple:
        if self.vectors.shape[0] == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        
        n = self.vectors.shape[0]
        q = query.astype(np.float32).reshape(1, -1)
        
        # 暴力计算 Poincaré 距离
        diff = self.vectors - q  # (n, dim)
        uv_norm = np.sum(diff ** 2, axis=1)
        u_norm = np.sum(self.vectors ** 2, axis=1)
        v_norm = np.sum(q ** 2, axis=1).item()
        
        denom = np.maximum((1 - u_norm) * (1 - v_norm), 1e-10)
        arg = np.clip(1 + 2 * uv_norm / denom, 1 + 1e-5, None)
        dists = np.arccosh(arg)
        
        # 找最近邻
        k_actual = min(k, n)
        indices = np.argpartition(dists, k_actual - 1)[:k_actual]
        sorted_idx = indices[np.argsort(dists[indices])]
        
        return sorted_idx.astype(np.int64), dists[sorted_idx]


class TripleCurvatureMemory:
    """
    三曲率记忆库
    
    维护三路 FAISS 索引, 支持:
      - store: 存入新记忆 (同时写入三路索引)
      - query: 三路检索 + 融合排序
      - save/load: 持久化
    
    融合策略: 召回三路 top-k 后, 按加权 RRF (Reciprocal Rank Fusion) 排序
    """
    
    def __init__(self, dim: int = 256, route_weights: Optional[dict] = None):
        """
        dim:         每个子空间的维度
        route_weights: 三路融合的权重 {'sphere': w_s, 'euclidean': w_e, 'hyperbolic': w_h}
                       默认 {0.3, 0.3, 0.4} — 双曲稍重 (层级储备)
        """
        self.dim = dim
        
        self.route_weights = route_weights or {
            'sphere': 0.3,
            'euclidean': 0.3,
            'hyperbolic': 0.4,
        }
        
        # 三路 FAISS 索引
        self.sphere_index = faiss.IndexFlatIP(dim)    # 球面 → 内积 (cosine)
        self.euclid_index = faiss.IndexFlatL2(dim)    # 欧氏 → L2
        self.hyper_index = HyperbolicIndex(dim)       # 双曲 → Poincaré 距离
        
        # 元数据存储
        self.texts: list[str] = []
        self.metadatas: list[dict] = []
        
    def store(self, text: str, embs: dict, metadata: Optional[dict] = None):
        """
        存入一条记忆
        
        参数:
            text: 原始文本
            embs: {'sphere': np, 'euclidean': np, 'hyperbolic': np}
            metadata: 额外元数据 (时间戳, 来源等)
        """
        self.sphere_index.add(embs['sphere'].reshape(1, -1).astype(np.float32))
        self.euclid_index.add(embs['euclidean'].reshape(1, -1).astype(np.float32))
        self.hyper_index.add(embs['hyperbolic'].reshape(1, -1).astype(np.float32))
        
        self.texts.append(text)
        self.metadatas.append(metadata or {})
        
    def store_batch(self, texts: list[str], all_embs: list[dict], metadatas: Optional[list[dict]] = None):
        """批量存入"""
        sphere_vecs = np.array([e['sphere'] for e in all_embs])
        euclid_vecs = np.array([e['euclidean'] for e in all_embs])
        hyper_vecs = np.array([e['hyperbolic'] for e in all_embs])
        
        self.sphere_index.add(sphere_vecs.astype(np.float32))
        self.euclid_index.add(euclid_vecs.astype(np.float32))
        self.hyper_index.add(hyper_vecs.astype(np.float32))
        
        self.texts.extend(texts)
        self.metadatas.extend(metadatas or [{} for _ in texts])
        
    def query(
        self,
        query_embs: dict,
        top_k: int = 5,
        route_weights: Optional[dict] = None,
    ) -> list[dict]:
        """
        三路检索 + 融合排序
        
        返回:
            [{'text': str, 'metadata': dict, 'score': float,
              'sphere_rank': int, 'euclid_rank': int, 'hyper_rank': int}, ...]
        """
        w = route_weights or self.route_weights
        
        # 三路各自检索
        max_n = max(self.sphere_index.ntotal, self.euclid_index.ntotal, self.hyper_index.vectors.shape[0])
        k = min(max(top_k * 3, 20), max_n)  # 每路多召一些, 但不超上限
        
        sphere_dist, sphere_idx = self.sphere_index.search(
            query_embs['sphere'].reshape(1, -1).astype(np.float32), k
        )
        euclid_dist, euclid_idx = self.euclid_index.search(
            query_embs['euclidean'].reshape(1, -1).astype(np.float32), k
        )
        hyper_idx, hyper_dist = self.hyper_index.search(
            query_embs['hyperbolic'].reshape(1, -1).astype(np.float32), k
        )
        
        # RRF 融合: score = Σ (w / (rank + 60))
        scores = {}
        for rank, idx in enumerate(sphere_idx[0]):
            scores[int(idx)] = scores.get(int(idx), 0) + w['sphere'] / (rank + 60)
        for rank, idx in enumerate(euclid_idx[0]):
            scores[int(idx)] = scores.get(int(idx), 0) + w['euclidean'] / (rank + 60)
        for rank, idx in enumerate(hyper_idx):
            scores[int(idx)] = scores.get(int(idx), 0) + w['hyperbolic'] / (rank + 60)
        
        # 排序
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        
        results = []
        for idx, score in ranked[:top_k]:
            idx = int(idx)
            results.append({
                'text': self.texts[idx] if idx < len(self.texts) else '',
                'metadata': self.metadatas[idx] if idx < len(self.metadatas) else {},
                'score': float(score),
                'sphere_rank': int(np.where(sphere_idx[0] == idx)[0][0]) if idx in sphere_idx[0] else -1,
                'euclid_rank': int(np.where(euclid_idx[0] == idx)[0][0]) if idx in euclid_idx[0] else -1,
                'hyper_rank': int(np.where(hyper_idx == idx)[0][0]) if idx in hyper_idx else -1,
            })
        
        return results
    
    def save(self, path: str):
        """持久化到磁盘"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.sphere_index, str(path / 'sphere.faiss'))
        faiss.write_index(self.euclid_index, str(path / 'euclid.faiss'))
        
        with open(path / 'data.pkl', 'wb') as f:
            pickle.dump({
                'hyper_vectors': self.hyper_index.vectors,
                'texts': self.texts,
                'metadatas': self.metadatas,
                'route_weights': self.route_weights,
                'dim': self.dim,
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'TripleCurvatureMemory':
        """从磁盘加载"""
        path = Path(path)
        
        with open(path / 'data.pkl', 'rb') as f:
            data = pickle.load(f)
        
        mem = cls(dim=data['dim'], route_weights=data['route_weights'])
        mem.sphere_index = faiss.read_index(str(path / 'sphere.faiss'))
        mem.euclid_index = faiss.read_index(str(path / 'euclid.faiss'))
        mem.texts = data['texts']
        mem.metadatas = data['metadatas']
        
        mem.hyper_index.vectors = data['hyper_vectors']
        
        return mem
    
    @property
    def size(self) -> int:
        return len(self.texts)


# ══════════════════════════════════════════════
#  快速验证
# ══════════════════════════════════════════════

if __name__ == '__main__':
    import tempfile
    
    dim = 256
    memory = TripleCurvatureMemory(dim=dim)
    
    # 存几条假数据
    for i in range(10):
        texts = [f"这是第{i}条记忆" for i in range(10)]
        embs_list = [{
            'sphere': np.random.randn(dim).astype(np.float32),
            'euclidean': np.random.randn(dim).astype(np.float32),
            'hyperbolic': np.random.randn(dim).astype(np.float32) * 0.1,
        } for _ in range(10)]
        
        memory.store_batch(texts, embs_list)
    
    print(f"记忆库大小: {memory.size}")
    
    # 查询测试
    q_embs = {
        'sphere': np.random.randn(dim).astype(np.float32),
        'euclidean': np.random.randn(dim).astype(np.float32),
        'hyperbolic': np.random.randn(dim).astype(np.float32) * 0.1,
    }
    
    results = memory.query(q_embs, top_k=3)
    print(f"\nTop-3 检索结果:")
    for r in results:
        print(f"  文本: {r['text'][:30]}...  score={r['score']:.4f}  "
              f"S:{r['sphere_rank']} E:{r['euclid_rank']} H:{r['hyper_rank']}")
    
    # 持久化测试
    with tempfile.TemporaryDirectory() as tmp:
        memory.save(tmp)
        loaded = TripleCurvatureMemory.load(tmp)
        print(f"\n✅ 持久化: 保存→加载成功, size={loaded.size}")
