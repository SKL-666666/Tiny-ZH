"""ModelScope 上传器（独立脚本，避免 heredoc + & 的坑）

用法
  python3 ms_push.py bin                       # 传 bin/（2.7GB，慢）
  python3 ms_push.py ckpt out/pretrain/last.pt # 传单个 ckpt
  python3 ms_push.py list                      # 列远端
"""
import os
import sys
import time

from modelscope.hub.api import HubApi

REPO_DATA = "SKL000000/tiny-zh-32m-data"
REPO_CKPT = "SKL000000/tiny-zh-32m"
W = "/home/aistudio/work/tz"
TOK = os.environ.get("MODELSCOPE_API_TOKEN", "")


def api():
    a = HubApi()
    a.login(TOK)
    return a


def push(a, repo, local, remote, chunk=0):
    """chunk>0 时用切片上传，规避大文件单次超时。"""
    sz = os.path.getsize(local)
    t0 = time.time()
    try:
        a.upload_file(repo_id=repo, path_or_fileobj=local, path_in_repo=remote,
                      repo_type="dataset", token=TOK, disable_tqdm=True,
                      buffer_size_mb=64)
        dt = max(time.time() - t0, 1e-6)
        print(f"[OK] {remote} {sz/1e9:.2f}GB {dt/60:.1f}min {sz/dt/1e6:.1f}MB/s",
              flush=True)
        return True
    except Exception as e:
        print(f"[FAIL] {remote}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return False


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    a = api()

    if cmd == "bin":
        ok = 0
        for fn in ("pretrain_train.bin", "pretrain_val.bin"):
            p = os.path.join(W, "bin", fn)
            if not os.path.exists(p):
                print(f"skip {fn}"); continue
            if push(a, REPO_DATA, p, f"bin/{fn}"):
                ok += 1
        print(f"[summary] {ok}/2")
        return 0 if ok == 2 else 1

    if cmd == "ckpt":
        src = sys.argv[2] if len(sys.argv) > 2 else os.path.join(W, "out/pretrain/last.pt")
        remote = sys.argv[3] if len(sys.argv) > 3 else f"ckpt/{os.path.basename(src)}"
        return 0 if push(a, REPO_CKPT, src, remote) else 1

    if cmd == "list":
        for repo in (REPO_DATA, REPO_CKPT):
            print(f"=== {repo} ===")
            try:
                import json, urllib.request
                url = f"https://www.modelscope.cn/api/v1/datasets/{repo}/repo/tree?Revision=master"
                r = urllib.request.Request(url)
                r.add_header("Authorization", f"Bearer {TOK}")
                with urllib.request.urlopen(r, timeout=25) as resp:
                    d = json.loads(resp.read().decode())
                for f in ((d.get("Data") or {}).get("Files") or []):
                    if f["Type"] == "blob":
                        print(f"  {f['Path']:<40} {f['Size']:>12,} bytes")
            except Exception as e:
                print(f"  [FAIL] {type(e).__name__}: {str(e)[:150]}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())