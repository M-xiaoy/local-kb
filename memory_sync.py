# -*- coding: utf-8 -*-
"""
memory_sync.py — 记忆文件增量同步到 local-kb
=============================================
用途：把 workspace/memory/*.md 中新增/变更的文件同步进知识库，
      防止「断粮」——上次手动灌入是 7-25，之后 16 天没同步。

机制：
  - 状态文件 data/memory_sync_state.json 记录 {文件名: mtime} 
  - 每次扫描 memory/*.md，新增/变更的文件才上传
  - auto_rebuild=false（增量入 FAISS，避免每次全量聚类）
  - 上传超过阈值时提示需要 rebuild（服务重启时会自动聚类）

用法：
  python -X utf8 memory_sync.py            # 增量同步
  python -X utf8 memory_sync.py --force    # 全量重传（忽略状态）
"""
import argparse
import hashlib
import json
import os
import sys
import time

import httpx

BASE = 'http://127.0.0.1:8765'
MEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'memory')
MEM_DIR = os.path.normpath(MEM_DIR)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'memory_sync_state.json')


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_FILE)


def file_fingerprint(path):
    """mtime + size 作为变更指纹（避免读大文件 hash）"""
    st = os.stat(path)
    return {'mtime': st.st_mtime, 'size': st.st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true', help='全量重传')
    args = parser.parse_args()

    if not os.path.isdir(MEM_DIR):
        print(f'ERROR: memory dir not found: {MEM_DIR}')
        sys.exit(1)

    # 健康检查
    try:
        r = httpx.get(BASE + '/status', timeout=15)
        r.raise_for_status()
    except Exception as e:
        print(f'ERROR: local-kb 不可达: {e}')
        sys.exit(2)

    state = load_state()
    changed, skipped, failed = [], [], []

    for fn in sorted(os.listdir(MEM_DIR)):
        if not fn.endswith('.md'):
            continue
        path = os.path.join(MEM_DIR, fn)
        fp = file_fingerprint(path)
        prev = state.get(fn)

        if not args.force and prev and prev.get('mtime') == fp['mtime'] and prev.get('size') == fp['size']:
            skipped.append(fn)
            continue

        with open(path, 'rb') as f:
            try:
                resp = httpx.post(
                    BASE + '/upload',
                    files={'file': (fn, f, 'text/markdown')},
                    data={'source_type': '记忆笔记', 'auto_rebuild': 'false'},
                    timeout=120,
                )
                if resp.status_code == 200:
                    state[fn] = fp
                    changed.append(fn)
                else:
                    failed.append((fn, resp.status_code, resp.text[:100]))
            except Exception as e:
                failed.append((fn, 'EXC', str(e)[:100]))

    save_state(state)

    print(f'== memory_sync ==')
    print(f'  新增/变更: {len(changed)}')
    for fn in changed:
        print(f'    + {fn}')
    print(f'  跳过(未变): {len(skipped)}')
    if failed:
        print(f'  失败: {len(failed)}')
        for fn, code, msg in failed:
            print(f'    ! {fn}: {code} {msg}')
        sys.exit(3)
    print('  OK')


if __name__ == '__main__':
    main()
