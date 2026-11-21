"""把训练产物上传到百度 BOS（容器内自带 AK/SK，无需网页操作）

为什么需要
----------
AI Studio 的 /home/aistudio 是 overlay 容器盘，实例回收后全部清空。
真正持久的是 BOS 对象存储。这里用容器注入的 STUDIO_STORAGE_AK/SK 直传。

用法
----
  python3 bos_sync.py --file out/pretrain/last.pt --key tiny-zh-32m/ckpt/last.pt
  python3 bos_sync.py --dir out/pretrain --prefix tiny-zh-32m/ckpt
  python3 bos_sync.py --file x.pt --key k --quiet
"""
import argparse
import os
import sys
import time

from baidubce.auth.bce_credentials import BceCredentials
from baidubce.bce_client_configuration import BceClientConfiguration
from baidubce.services.bos.bos_client import BosClient


def client():
    ak = os.environ.get("STUDIO_STORAGE_AK")
    sk = os.environ.get("STUDIO_STORAGE_SK")
    host = os.environ.get("STUDIO_STORAGE_HOST", "https://bj.bcebos.com")
    bucket = os.environ.get("BOS_BUCKET_NAME")
    if not (ak and sk and bucket):
        raise RuntimeError("缺 STUDIO_STORAGE_AK/SK/BOS_BUCKET_NAME")
    cfg = BceClientConfiguration(credentials=BceCredentials(ak, sk), endpoint=host)
    return BosClient(cfg), bucket


def upload(c, bucket, path, key, quiet=False):
    size = os.path.getsize(path)
    t0 = time.time()
    try:
        c.put_object_from_file(bucket, key, path)
    except Exception as e:
        if not quiet:
            print(f"[FAIL] {os.path.basename(path)}: {type(e).__name__}: {str(e)[:160]}")
        return False, 0.0
    dt = max(time.time() - t0, 1e-6)
    if not quiet:
        print(f"[OK] {os.path.basename(path)} {size/1e6:.0f}MB "
              f"{dt:.1f}s {size/dt/1e6:.1f}MB/s -> bos://{bucket}/{key}")
    return True, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--key")
    ap.add_argument("--dir")
    ap.add_argument("--prefix", default="tiny-zh-32m")
    ap.add_argument("--pattern", default=".pt")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    try:
        c, bucket = client()
    except Exception as e:
        print(f"[FATAL] {e}")
        return 1

    if a.file:
        key = a.key or f"{a.prefix}/{os.path.basename(a.file)}"
        ok, _ = upload(c, bucket, a.file, key, a.quiet)
        return 0 if ok else 1

    if a.dir:
        if not os.path.isdir(a.dir):
            print(f"[FATAL] 目录不存在 {a.dir}")
            return 1
        files = [f for f in sorted(os.listdir(a.dir)) if f.endswith(a.pattern)]
        if not files:
            print(f"[WARN] {a.dir} 下没有 *{a.pattern}")
            return 1
        n_ok = 0
        for f in files:
            p = os.path.join(a.dir, f)
            ok, _ = upload(c, bucket, p, f"{a.prefix}/{f}", a.quiet)
            n_ok += int(ok)
        print(f"[summary] {n_ok}/{len(files)} 上传成功")
        return 0 if n_ok == len(files) else 1

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())