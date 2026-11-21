"""BOS 上传（手写 REST，绕开 baidubce SDK 的连接问题）

BOS 签名规范
------------
auth_string = bce-auth-v1/{ak}/{timestamp}/{expire}
signing_key = HMAC-SHA256(auth_string, sk)          -> hex
canonical_request = METHOD\\nURI\\nQUERY\\nCANONICAL_HEADERS
signature = HMAC-SHA256(canonical_request, signing_key)   -> hex
Authorization: bce-auth-v1/{ak}/{ts}/{exp}/{signed_headers}/{signature}

CANONICAL_HEADERS 必须按 header 名字典序，形如 "host:xxx\\nx-bce-date:yyy"，
值要 urlencode（除 unreserved）。我们只签 host 和 x-bce-date 两个。
"""
import hashlib
import hmac
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request

HOST = "bj.bcebos.com"


def _auth(method, uri, ak, sk, ts):
    auth_prefix = f"bce-auth-v1/{ak}/{ts}/1800"
    signing_key = hmac.new(sk.encode(), auth_prefix.encode(), hashlib.sha256).hexdigest()
    canon = (f"{method}\n{uri}\n\n"
             f"host:{urllib.parse.quote(HOST, safe='')}\n"
             f"x-bce-date:{urllib.parse.quote(ts, safe='')}")
    sig = hmac.new(signing_key.encode(), canon.encode(), hashlib.sha256).hexdigest()
    return f"{auth_prefix}/host;x-bce-date/{sig}"


def put_file(path, key, bucket=None, retries=3):
    ak = os.environ["STUDIO_STORAGE_AK"]
    sk = os.environ["STUDIO_STORAGE_SK"]
    bucket = bucket or os.environ["BOS_BUCKET_NAME"]
    uri = f"/{bucket}/{key}"
    data = open(path, "rb").read()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    last = None
    for attempt in range(retries):
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        req = urllib.request.Request(f"https://{HOST}{uri}", data=data, method="PUT")
        req.add_header("Host", HOST)
        req.add_header("x-bce-date", ts)
        req.add_header("Content-Type", "application/octet-stream")
        req.add_header("Authorization", _auth("PUT", uri, ak, sk, ts))
        try:
            with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
                return True, r.status, ""
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode("utf-8", "replace")
            last = (e.code, body)
            if e.code in (403, 400):
                break          # 签名问题，重试无用
        except Exception as e:
            last = (0, f"{type(e).__name__}: {str(e)[:200]}")
        time.sleep(2)
    return False, last[0] if last else 0, last[1] if last else ""


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python3 bos_put.py <本地文件> <key>")
        sys.exit(1)
    p, k = sys.argv[1], sys.argv[2]
    sz = os.path.getsize(p)
    t0 = time.time()
    ok, code, msg = put_file(p, k)
    dt = max(time.time() - t0, 1e-6)
    if ok:
        print(f"[OK] {os.path.basename(p)} {sz/1e6:.0f}MB {dt:.1f}s "
              f"{sz/dt/1e6:.1f}MB/s -> bos://{k}")
        sys.exit(0)
    print(f"[FAIL {code}] {os.path.basename(p)}: {msg}")
    sys.exit(1)