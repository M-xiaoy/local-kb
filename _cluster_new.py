"""Cluster the new spheres and assign cluster_ids"""
import sys; sys.path.insert(0, '.')
import os; os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter

from config import paths
from storage.sphere_store import SphereStore
from pipeline.embedder import Embedder

# Load vectors
cache = np.load(paths.faiss_cache, allow_pickle=True)
vectors = cache['vectors']
print(f'Vectors: {vectors.shape}')

# KMeans clustering
N_CLUSTERS = min(30, len(vectors) // 50)  # ~150 per cluster
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init='auto')
labels = kmeans.fit_predict(vectors)
centroids = kmeans.cluster_centers_

print(f'Clusters: {N_CLUSTERS}')
cluster_counts = Counter(labels)
for cid in sorted(cluster_counts):
    print(f'  Cluster {cid}: {cluster_counts[cid]}')

# Save centroids for use in retrieval
np.savez_compressed(paths.faiss_cache.replace('.npz', '_clusters.npz'),
                    centroids=centroids, labels=labels)
print(f'Saved centroids to cluster file')

# Assign cluster_ids to spheres
store = SphereStore(paths.spheres_data)
store.load()
spheres = store.get_active()

# Map cache index to sphere by matching faiss_ids
from storage.registry import Registry
reg = Registry(paths.registry_map)
reg.load()

cache_ids = cache['ids']
# Build: sphere_id -> cluster_id
sphere_cluster = {}
for i, fid in enumerate(cache_ids):
    sid = reg.sphere_id(int(fid))
    if sid:
        sphere_cluster[sid] = int(labels[i])

# Write to spheres
for s in spheres:
    if s.id in sphere_cluster:
        s.cluster_id = sphere_cluster[s.id]

store.save()
print(f'Assigned {len(sphere_cluster)} cluster labels')

# Verify
store2 = SphereStore(paths.spheres_data)
store2.load()
from collections import Counter
clusters = Counter(s.cluster_id for s in store2.get_active() if s.cluster_id is not None and s.cluster_id >= 0)
print(f'Verified: {sum(clusters.values())} spheres with cluster_id >= 0')
print(f'Top clusters: {clusters.most_common(5)}')
