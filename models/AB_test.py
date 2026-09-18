"""
三曲率嵌入器 — AB test 对比脚本
==============================
比较 bge-m3 baseline vs 三曲率嵌入在 local-kb 上的 Recall

用法:
    python local-kb/models/AB_test.py                            # 跑全部测试查询
    python local-kb/models/AB_test.py --query "LoRA微调原理"     # 单条查询
    python local-kb/models/AB_test.py --baseline-only             # 只跑 baseline
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


# ══════════════════════════════════════════════
#  测试查询集 (从 KB 注册表抽)
# ══════════════════════════════════════════════

TEST_QUERIES = [
    "什么是LoRA微调",
    "注意力机制的工作原理",
    "黑神话悟空",
    "分布式训练方法",
    "AI三大流派",
    "向量数据库",
    "transformer架构",
    "机器学习过拟合",
    "反向传播算法",
    "知识蒸馏",
]

GROUND_TRUTH_KEYWORDS = {
    "什么是LoRA微调": ["lora", "低秩", "微调", "adapter"],
    "注意力机制的工作原理": ["注意力", "attention", "self-attention", "transformer"],
    "黑神话悟空": ["黑神话", "悟空", "wukong"],
    "分布式训练方法": ["分布式", "并行", "多卡"],
    "AI三大流派": ["符号主义", "连接主义", "行为主义", "三大流派"],
    "向量数据库": ["向量", "faiss", "chroma", "milvus"],
    "transformer架构": ["transformer", "编码器", "解码器", "自注意力"],
    "机器学习过拟合": ["过拟合", "overfitting", "正则化", "dropout"],
    "反向传播算法": ["反向传播", "backpropagation", "梯度下降"],
    "知识蒸馏": ["蒸馏", "student", "teacher", "知识迁移"],
}


# ══════════════════════════════════════════════
#  Baseline: bge-m3 嵌入 + FAISS 余弦检索
# ══════════════════════════════════════════════

class BGEM3Baseline:
    """当前生产环境的基线"""
    
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        print("📥 加载 bge-m3...")
        t0 = time.time()
        self.model = SentenceTransformer("BAAI/bge-m3")
        print(f"   ✓ {time.time()-t0:.1f}s")
        
        # 加载 KB 数据
        registry_path = Path(__file__).parent.parent / 'data' / 'registry.json'
        with open(registry_path, 'r', encoding='utf-8') as f:
            self.registry = json.load(f)
        
        chunks = self.registry.get('chunks', self.registry.get('spheres', []))
        if isinstance(chunks, dict):
            chunks = list(chunks.values())
        
        self.texts = [c.get('text', c.get('content', '')) for c in chunks]
        print(f"📚 加载 {len(self.texts)} 个 chunk")
        
        # 预嵌入
        print("📐 预计算 bge-m3 嵌入...")
        t0 = time.time()
        self.base_embs = self.model.encode(self.texts, show_progress_bar=True, normalize_embeddings=True)
        print(f"   ✓ {time.time()-t0:.1f}s, shape={self.base_embs.shape}")
        
    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_emb = self.model.encode(query, normalize_embeddings=True)
        sims = self.base_embs @ q_emb  # cosine
        top_idx = np.argsort(sims)[-top_k:][::-1]
        
        return [{
            'text': self.texts[i],
            'score': float(sims[i]),
            'idx': i,
        } for i in top_idx]
    
    def evaluate(self, top_k: int = 5) -> dict:
        """评估 baseline Recall"""
        results = {}
        for q in TEST_QUERIES:
            hits = self.search(q, top_k=top_k)
            keywords = GROUND_TRUTH_KEYWORDS.get(q, [])
            if not keywords:
                results[q] = {'recall': 0.0, 'hits': []}
                continue
            
            # 检查命中
            hit_texts = [h['text'].lower() for h in hits]
            matched = sum(1 for kw in keywords if any(kw.lower() in t for t in hit_texts))
            recall = matched / len(keywords)
            results[q] = {
                'recall': recall,
                'matched_keywords': matched,
                'total_keywords': len(keywords),
            }
        
        return results


# ══════════════════════════════════════════════
#  AB test 入口
# ══════════════════════════════════════════════

def run_baseline():
    """跑 baseline 评估"""
    print("\n" + "=" * 60)
    print("  🔵 Baseline: bge-m3")
    print("=" * 60)
    
    baseline = BGEM3Baseline()
    results = baseline.evaluate(top_k=5)
    
    total_recall = 0
    print(f"\n{'Query':<25} {'Recall':<10} {'匹配'}")
    print("-" * 60)
    for q, r in results.items():
        total_recall += r['recall']
        bar = "█" * int(r['recall'] * 10) + "░" * (10 - int(r['recall'] * 10))
        print(f"{q:<25} {r['recall']:.2f}      {bar}  ({r['matched_keywords']}/{r['total_keywords']})")
    
    avg = total_recall / len(results)
    print(f"\n{'─' * 60}")
    print(f"{'平均 Recall@5':<25} {avg:.3f}")
    print(f"{'零命中查询':<25} {sum(1 for r in results.values() if r['recall'] == 0)}/{len(results)}")
    
    # 记录零命中 GT
    zero_hits = [q for q, r in results.items() if r['recall'] == 0]
    if zero_hits:
        print(f"\n⚠️ 零命中: {', '.join(zero_hits)}")
    
    return results


def run_triple_memory():
    """
    跑三曲率嵌入 + TripleCurvatureMemory 检索
    需要先运行 train_triple.py 训练投影头
    """
    print("\n" + "=" * 60)
    print("  🟢 Triple-Curvature Memory")
    print("=" * 60)
    
    checkpoint = Path(__file__).parent / 'checkpoints' / 'triple_head.pt'
    if not checkpoint.exists():
        print("⚠️ 未找到训练好的投影头, 请先运行 train_triple.py")
        return None
    
    print("✅ 找到已训练的投影头")
    # TODO: 完整实现
    return {}


def main(args):
    print(f"\n{'─' * 60}")
    print("  📊 三曲率嵌入 AB Test")
    print(f"  Top-K = {args.top_k}")
    print(f"{'─' * 60}")
    
    # Baseline
    baseline_results = run_baseline()
    
    # Triple memory
    if not args.baseline_only:
        triple_results = run_triple_memory()
        
        if triple_results:
            print("\n" + "=" * 60)
            print("  📊 对比总结")
            print("=" * 60)
            
            for q in TEST_QUERIES:
                b = baseline_results.get(q, {}).get('recall', 0)
                t = triple_results.get(q, {}).get('recall', 0)
                delta = t - b
                sign = "+" if delta > 0 else ""
                print(f"  {q:<25} baseline={b:.2f} → triple={t:.2f} ({sign}{delta:.2f})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='三曲率嵌入 AB Test')
    parser.add_argument('--query', type=str, default=None, help='单条查询')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--baseline-only', action='store_true')
    
    args = parser.parse_args()
    main(args)
