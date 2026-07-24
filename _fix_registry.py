"""Fix: rebuild registry by computing sphere_id from faiss_id (hex decode)"""
import sys; sys.path.insert(0, '.')
import os; os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

from config import paths as cfg_paths
from storage.sphere_store import SphereStore
from storage.registry import Registry

# Sphere IDs are 12-char hex -> faiss_id = int(sphere_id, 16)
# So we can decode: sphere_id = format(faiss_id, 'x') (might need zero-padding)

# Load spheres
store = SphereStore(cfg_paths.spheres_data)
store.load()
active_ids = {s.id for s in store.get_active()}
print(f'Active spheres: {len(active_ids)}')

# Load FAISS cache
cache = np.load(cfg_paths.faiss_cache, allow_pickle=True)
cache_ids = cache['ids']  # These are the faiss_ids
print(f'Cache entries: {len(cache_ids)}')

# For each cache_id, compute the hex sphere_id
reg = Registry(cfg_paths.registry_map)
reg.clear()

errors = []
matched = 0
for idx, fid in enumerate(cache_ids):
    fid_int = int(fid)
    sid = format(fid_int, 'x')  # hex without loss
    # The original sphere_id is SHA256[:12] which is 12 hex chars
    if len(sid) < 12:
        sid = sid.zfill(12)
    
    if sid not in active_ids:
        errors.append((idx, fid_int, sid))
        if len(errors) <= 5:
            print(f'  WARN: cache[{idx}] fid={fid_int} -> sid={sid} not in active spheres')
        continue
    
    reg._s2f[sid] = fid_int
    reg._f2s[fid_int] = sid
    matched += 1

print(f'\nMatched: {matched}/{len(cache_ids)}')
print(f'Unmatched: {len(errors)}')

if matched > 0:
    reg._dirty = True
    reg.save()
    print(f'Saved {reg.count} entries')

    # Verify
    reg2 = Registry(cfg_paths.registry_map)
    n = reg2.load()
    print(f'Re-loaded: {n} entries')

    for sid in list(active_ids)[:3]:
        fid = reg2.faiss_id(sid)
        if fid is not None:
            sid2 = reg2.sphere_id(fid)
            print(f'  {sid[:12]} <-> {fid} <-> {sid2[:12] if sid2 else "None"}')
        else:
            print(f'  {sid[:12]}: NOT FOUND')
