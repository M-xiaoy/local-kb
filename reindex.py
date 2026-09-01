"""
reindex.py — 全量重索引（新 chunker + 新嵌入）
=============================================
流程：
  1. 扫描 data/uploads/ 所有文件
  2. 解析 → 新 chunker 切片 → bge-m3 嵌入
  3. 构建新球体 + 新 FAISS 索引
  4. 原子替换旧数据

用法：
  python reindex.py                    # 完整重索引
  python reindex.py --dry-run          # 只扫描，不嵌入
"""
import sys; sys.path.insert(0, '.')
import os; os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys; sys.stdout.reconfigure(encoding='utf-8')
import time
import json
import shutil
from pathlib import Path
from collections import defaultdict
import numpy as np

from config import paths
from pipeline.parser import parse_file, UnsupportedFileError
from pipeline.chunker import chunk_text
from pipeline.embedder import Embedder
from storage.sphere_store import SphereStore, Sphere, make_sphere_id
from storage.faiss_store import FaissStore
from storage.registry import Registry

DRY_RUN = "--dry-run" in sys.argv

# ─── 文件过滤器 ───
SKIP_EXTS = {'.clean.json', '.json'}  # session records
ALLOW_EXTS = {'.md', '.txt', '.pdf', '.docx', '.json'}

# source_type detection
def detect_source_type(filename: str, text: str) -> str:
    name_lower = filename.lower()
    # 记忆笔记：以 记忆_ 前缀的文件（已蒸馏的会话精华）
    if filename.startswith("记忆_"):
        return "记忆笔记"
    if any(kw in text[:500] for kw in ['会话记录', 'TOOL', 'ASSISTANT']):
        return "会话记录"
    if any(kw in text[:500] for kw in ['论文', 'abstract', 'introduction', 'related work']):
        return "学术论文"
    return "技术笔记"


def main():
    uploads_dir = Path(paths.uploads_dir)
    files = sorted(uploads_dir.iterdir())

    # Filter files
    valid_files = []
    for f in files:
        if f.suffix in SKIP_EXTS:
            continue
        if f.suffix not in ALLOW_EXTS:
            # Skip non-text files
            continue
        if f.stat().st_size < 50:
            continue  # empty/minimal
        valid_files.append(f)

    print(f"Found {len(valid_files)} files in {uploads_dir}")
    print(f"Running in {'DRY RUN' if DRY_RUN else 'FULL'} mode")
    print()

    if DRY_RUN:
        print("File list:")
        for f in valid_files:
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.0f}KB)")
        print(f"\nTotal: {len(valid_files)} files")
        return

    # ─── Phase 1: Parse + Chunk + Embed ───
    print("Phase 1: Parsing and chunking...")
    embedder = Embedder()
    all_spheres = []
    all_vectors = []
    source_file_map = defaultdict(list)  # source_file -> [(sphere_id, vector)]

    t0 = time.time()
    total_chunks = 0
    skipped = 0

    for fi, f in enumerate(valid_files):
        tf = time.time()
        print(f"  [{fi+1}/{len(valid_files)}] {f.name}...", end='', flush=True)
        try:
            result = parse_file(str(f))
        except (UnsupportedFileError, Exception) as e:
            print(f" SKIP (parse failed: {e})")
            skipped += 1
            continue

        source_type = detect_source_type(f.name, result.text)

        # Chunk with improved chunker
        chunks = chunk_text(result.text, source_type=source_type)
        if not chunks:
            print(f"  [{fi+1}/{len(valid_files)}] {f.name}: SKIP (0 chunks)")
            skipped += 1
            continue

        # Filter out useless chunks
        quality_chunks = []
        for c in chunks:
            stripped = c.strip()
            if len(stripped) < 20:
                continue
            # Skip pure navigation
            if stripped.startswith('##') and len(stripped) < 40:
                continue
            quality_chunks.append(stripped)

        if not quality_chunks:
            skipped += 1
            continue

        total_chunks += len(quality_chunks)

        # Embed in batch
        vectors = embedder.embed_documents(quality_chunks)
        if len(vectors) != len(quality_chunks):
            print(f"  {f.name}: WARN embed count mismatch ({len(vectors)} vs {len(quality_chunks)})")

        for i, (text, vec) in enumerate(zip(quality_chunks, vectors)):
            sphere_id = make_sphere_id(text, f.name)
            sphere = Sphere(
                id=sphere_id,
                text=text,
                source_file=f.name,
                source_type=source_type,
                embedding_source='sentence',
            )
            all_spheres.append(sphere)
            all_vectors.append(vec)
            source_file_map[f.name].append((sphere_id, vec))

        elapsed = time.time() - tf
        print(f"{len(quality_chunks)} chunks ({elapsed:.1f}s)")

    print(f"\nParsed {len(valid_files)-skipped} files → {total_chunks} chunks ({len(all_spheres)} valid spheres)")
    print(f"Phase 1 elapsed: {time.time()-t0:.0f}s")
    print()

    # ─── Phase 2: Build FAISS index ───
    print("Phase 2: Building FAISS index...")
    t0 = time.time()

    # Create temporary storage
    tmp_dir = Path(paths.spheres_data).parent / "tmp_reindex"
    tmp_dir.mkdir(exist_ok=True)

    # Write spheres
    sphere_store = SphereStore(str(tmp_dir / "spheres.json"))
    for sphere in all_spheres:
        sphere_store.add(sphere)
    sphere_store.save()

    # Build FAISS registry + index
    registry = Registry(str(tmp_dir / "registry.json"))
    faiss_store = FaissStore()

    vec_array = np.stack(all_vectors, axis=0).astype(np.float32)
    ids_array = np.array([registry.register(sphere.id) for sphere in all_spheres], dtype=np.int64)

    faiss_store.build(vec_array, ids_array)
    faiss_store.save(str(tmp_dir / "faiss.index"))
    registry.save()

    # Save vector cache
    cache_path = Path(paths.faiss_cache)
    np.savez_compressed(tmp_dir / "faiss_cache.npz",
                        ids=ids_array, vectors=vec_array)

    print(f"  {len(all_spheres)} spheres, {vec_array.shape[1]} dim")
    print(f"  FAISS index built ({time.time()-t0:.0f}s)")
    print()

    # ─── Phase 3: Atomic swap ───
    print("Phase 3: Atomic swap...")
    old_backup = Path(paths.spheres_data).parent / "spheres_v1_backup"
    old_spheres = Path(paths.spheres_data)
    old_faiss = Path(paths.faiss_index)
    old_registry = Path(paths.registry_map)

    # Backup old data
    old_backup.mkdir(exist_ok=True)
    for src in [old_spheres, old_faiss, old_registry, Path(paths.faiss_cache)]:
        if src.exists():
            shutil.copy2(src, old_backup / src.name)
    print(f"  Backed up old data to {old_backup}")

    # Swap
    shutil.copy2(tmp_dir / "spheres.json", old_spheres)
    shutil.copy2(tmp_dir / "faiss.index", old_faiss)
    shutil.copy2(tmp_dir / "registry.json", old_registry)
    shutil.copy2(tmp_dir / "faiss_cache.npz", Path(paths.faiss_cache))

    # Cleanup tmp
    import shutil as shutil_clean
    shutil_clean.rmtree(tmp_dir)

    print(f"  Swapped successfully")
    print()

    # ─── Summary ───
    print("=" * 50)
    print("REINDEX COMPLETE")
    print("=" * 50)
    print(f"  Files processed: {len(valid_files) - skipped}/{len(valid_files)}")
    print(f"  Spheres created: {len(all_spheres)}")
    print(f"  Old backup at: {old_backup}")
    print()
    print("Next step: python _eval_retrieval_v2.py")


if __name__ == "__main__":
    main()
