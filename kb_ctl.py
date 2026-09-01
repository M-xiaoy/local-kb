"""
kb_ctl.py — 知识库服务控制
==========================
用法：
  python kb_ctl.py start    # 启动（如果已有健康服务则跳过）
  python kb_ctl.py stop     # 停止
  python kb_ctl.py status   # 查看状态
  python kb_ctl.py restart  # 重启（先停再起）
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

# 强制 UTF-8 输出，避免在 Windows GBK 控制台下因非 ASCII 字符（含 emoji）崩溃
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HOST = "0.0.0.0"
PORT = 8765
API_ROOT = Path(__file__).parent  # local-kb 目录
PID_FILE = API_ROOT / ".kb_pid"
LOG_FILE = API_ROOT / "kb_server.log"


# ──────────────────────────────────────────────
# 端口 / 进程工具
# ──────────────────────────────────────────────

def is_port_in_use(port: int) -> bool:
    """检查端口是否被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def is_server_healthy() -> bool:
    """检查服务是否正常响应

    用 urllib.request 而非 httpx/requests，原因：
    httpx 默认 trust_env=True，在 Windows 上会读取系统代理设置
    （Internet Options 中的代理），导致本地 health check 请求被
    发到代理服务器（如 127.0.0.1:80），而非目标服务。
    urllib.request 不继承系统代理，本地直连，不会误判。
    """
    if not is_port_in_use(PORT):
        return False
    try:
        import urllib.request
        resp = urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/status", timeout=3
        )
        return resp.status == 200
    except Exception:
        return False


def find_server_pid() -> int | None:
    """通过 PID 文件查找进程"""
    if PID_FILE.exists():
        pid = int(PID_FILE.read_text().strip())
        try:
            os.kill(pid, 0)  # 信号 0 = 仅检查存在性
            return pid
        except (OSError, ProcessLookupError):
            PID_FILE.unlink(missing_ok=True)
            return None
    return None


def find_uvicorn_pids() -> list[int]:
    """扫描所有 uvicorn 进程"""
    import psutil
    pids = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "uvicorn" in cmd.lower() and str(PORT) in cmd:
                pids.append(proc.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def kill_pid(pid: int) -> bool:
    """安全杀进程"""
    try:
        os.kill(pid, signal.SIGTERM)
        # 给 3 秒优雅退出
        for _ in range(6):
            try:
                os.kill(pid, 0)
                time.sleep(0.5)
            except (OSError, ProcessLookupError):
                return True
        # 超时了强制杀
        os.kill(pid, signal.SIGKILL)
        return True
    except (OSError, ProcessLookupError):
        return True
    except Exception as e:
        print(f"  [!] 杀进程失败 PID={pid}: {e}")
        return False


def fuser_kill_port(port: int):
    """暴力清场 — 找到所有占用指定端口的进程并杀死

    使用 netstat 而非 fuser（Windows 无 fuser）。
    确保端口上没有任何存活进程，不依赖 PID 文件或进程名。
    这是最后一道防线，在 start/stop 时运行。
    """
    import subprocess as sp
    try:
        # netstat -ano: 显示所有连接 + PID
        # 用通用编码 + errors=replace 避免 Windows 中文环境解码失败
        result = sp.run(
            ["netstat", "-ano"],
            capture_output=True, timeout=5
        )
        raw = result.stdout.decode("utf-8", errors="replace")
        lines = raw.split("\n")
        pids_on_port = set()
        for line in lines:
            if f":{port}" in line and ("LISTENING" in line or "ESTABLISHED" in line or "TIME_WAIT" in line or "CLOSE_WAIT" in line):
                parts = line.strip().split()
                if parts:
                    try:
                        pid = int(parts[-1])
                        if pid != 0:
                            pids_on_port.add(pid)
                    except (ValueError, IndexError):
                        pass

        if not pids_on_port:
            return

        print(f"  端口 {port} 被以下进程占用: {pids_on_port}")
        for pid in sorted(pids_on_port):
            kill_pid(pid)

        # 确认端口已释放
        time.sleep(0.5)
        if is_port_in_use(port):
            # 二次清扫：有些进程可能刚启动
            print(f"  [!] 端口 {port} 仍有进程残留，二次清扫...")
            fuser_kill_port(port)
    except FileNotFoundError:
        # netstat 不在 PATH 上（极端情况），保底走 psutil
        print(f"  [!] netstat 不可用，改用 psutil 清扫端口 {port}")
        import psutil
        for conn in psutil.net_connections():
            if conn.laddr.port == port and conn.pid:
                kill_pid(conn.pid)


# ──────────────────────────────────────────────
# 命令实现
# ──────────────────────────────────────────────

def cmd_status():
    print(f"  端口 {PORT}: {'占用中' if is_port_in_use(PORT) else '空闲'}")
    pid = find_server_pid()
    print(f"  PID 文件: {'有 (PID=' + str(pid) + ')' if pid else '无'}")

    if is_server_healthy():
        import urllib.request, json
        resp = urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/status", timeout=3
        )
        s = json.loads(resp.read())
        print(f"  ─────────────────────")
        print(f"  服务状态: [OK] 正常运行")
        print(f"  活跃球体: {s['active_spheres']}")
        print(f"  FAISS 向量: {s['faiss_vectors']}")
        print(f"  场域: {', '.join(s['fields']) or '无'}")
    else:
        print(f"  服务状态: {'[NG] 端口占用但无响应' if is_port_in_use(PORT) else '[STOP] 未启动'}")


def cmd_stop():
    print(f"  停止知识库服务 (端口 {PORT})...")

    # 1. 通过 PID 文件杀
    pid = find_server_pid()
    if pid:
        print(f"  找到 PID 文件: {pid}")
        kill_pid(pid)
        PID_FILE.unlink(missing_ok=True)

    # 2. 扫描残留 uvicorn 进程
    leftovers = find_uvicorn_pids()
    for p in leftovers:
        print(f"  清理残留进程: PID={p}")
        kill_pid(p)

    # 3. 暴力清场 — 不放过任何占端口的神秘进程
    fuser_kill_port(PORT)

    print(f"  已停止")


def cmd_start():
    # 第一步：暴力清场（即使有幽灵进程也不放过）
    fuser_kill_port(PORT)
    time.sleep(0.5)

    if is_server_healthy():
        print(f"  服务已在运行 (端口 {PORT})，跳过启动")
        cmd_status()
        return

    # 如果端口被占但服务不健康 → 再清理一次
    if is_port_in_use(PORT):
        print(f"  端口 {PORT} 被占用但服务无响应，正在清理...")
        cmd_stop()
        time.sleep(1)

    print(f"  启动知识库服务 (port={PORT})...")

    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(f"\n--- START {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")

        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app",
             "--host", HOST, "--port", str(PORT)],
            cwd=str(API_ROOT),
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

        # 写 PID 文件
        PID_FILE.write_text(str(proc.pid))

    # 等待服务就绪（最多 30 秒）
    for i in range(30):
        if is_server_healthy():
            print(f"  [OK] 服务已就绪 (PID={proc.pid})")
            # 打印启动日志最后几行
            try:
                tail = open(LOG_FILE, encoding="utf-8", errors="replace").read().strip().split("\n")[-5:]
                for line in tail:
                    if any(kw in line.lower() for kw in ["info", "error", "warning", "started", "loaded"]):
                        print(f"    {line.strip()}")
            except Exception:
                pass  # 日志读取失败不影响服务运行
            return
        time.sleep(1)

    print(f"  [NG] 服务启动超时，请检查日志: {LOG_FILE}")


def cmd_restart():
    cmd_stop()
    time.sleep(1)
    cmd_start()


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "status"

    if action == "start":
        cmd_start()
    elif action == "stop":
        cmd_stop()
    elif action == "restart":
        cmd_restart()
    elif action == "status":
        cmd_status()
    else:
        print(f"未知命令: {action}")
        print(f"用法: python kb_ctl.py [start|stop|restart|status]")
        sys.exit(1)
