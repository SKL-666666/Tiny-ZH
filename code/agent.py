import json
import socket
import subprocess
import threading

PORT = 2222
DEFAULT_CWD = "/home/aistudio/work"


def handle(conn):
    f = conn.makefile("rwb")
    while True:
        line = f.readline()
        if not line:
            break
        try:
            req = json.loads(line.decode())
        except Exception:
            break
        cmd = req.get("cmd", "")
        cwd = req.get("cwd") or DEFAULT_CWD
        try:
            p = subprocess.run(["bash", "-lc", cmd], cwd=cwd,
                               capture_output=True,
                               timeout=req.get("timeout", 7200))
            res = {"rc": p.returncode,
                   "out": (p.stdout + p.stderr).decode("utf-8", "replace")}
        except subprocess.TimeoutExpired:
            res = {"rc": 124, "out": "[TIMEOUT]"}
        except Exception as e:
            res = {"rc": 1, "out": f"{type(e).__name__}: {e}"}
        f.write((json.dumps(res) + "\n").encode())
        f.flush()
    conn.close()


def main():
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", PORT))
    s.listen(16)
    print(f"[agent] listening {PORT}", flush=True)
    while True:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()


if __name__ == "__main__":
    main()
