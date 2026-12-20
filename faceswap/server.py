"""Remote GPU server. Run on a cloud GPU machine:

    pip install -r requirements-server.txt
    python -m faceswap.server --port 8765 --token CHANGE_ME

Then in the Windows app choose Backend = "Remote GPU" and enter ws://<server-ip>:8765 and the token.
For use over the internet put it behind TLS (wss://), e.g. a RunPod/Cloudflare HTTPS proxy.
"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import struct
import threading
from dataclasses import fields

from . import models
from .pipeline import Pipeline
from .remote import decode_jpeg, encode_jpeg
from .runtime import POOL
from .settings import Settings

_gpu_lock = threading.Lock()   # one GPU, serialize inference across clients


def make_handler(token: str, device: str):
    allowed = {f.name for f in fields(Settings)}

    def handler(ws):
        pipeline = None
        quality = 85
        try:
            for message in ws:
                if isinstance(message, str):
                    msg = json.loads(message)
                    if msg.get("type") != "config":
                        continue
                    if token and not hmac.compare_digest(str(msg.get("token", "")), token):
                        ws.send(json.dumps({"type": "error", "message": "invalid token"}))
                        return
                    s = Settings(**{k: v for k, v in msg.get("settings", {}).items() if k in allowed})
                    s.device = device
                    quality = int(msg.get("settings", {}).get("remote_jpeg_quality", 85))
                    with _gpu_lock:
                        pipeline = pipeline or Pipeline(s)
                        models.ensure(pipeline.required_files(s), _log_progress)
                        pipeline.apply(s)
                        images = [decode_jpeg(base64.b64decode(b)) for b in msg.get("sources", [])]
                        count = pipeline.set_source_array([i for i in images if i is not None])
                        pipeline.warmup(s)   # no stall on the first streamed frames
                    ws.send(json.dumps({"type": "ready", "sources": count, "device": POOL.device}))
                    print(f"[server] client configured: swapper={s.swapper}, sources={count}")
                elif pipeline is not None:
                    frame = decode_jpeg(message)
                    if frame is None:
                        continue
                    with _gpu_lock:
                        out, timings = pipeline.process(frame)
                    header = json.dumps(timings).encode("utf-8")
                    ws.send(struct.pack(">I", len(header)) + header + encode_jpeg(out, quality))
        except Exception as exc:
            print(f"[server] connection closed: {exc}")

    return handler


def _log_progress(key, done, total):
    if total and done % (50 << 20) < (1 << 20):
        print(f"[server] downloading {key}: {done * 100 // total}%")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live FaceSwap remote GPU server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="", help="shared secret the client must send (strongly recommended)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "tensorrt", "directml", "cpu"])
    args = ap.parse_args()
    if not args.token:
        print("[server] WARNING: no --token set; anyone who can reach this port can use your GPU.")
    from websockets.sync.server import serve
    with serve(make_handler(args.token, args.device), args.host, args.port, max_size=None, compression=None) as server:
        print(f"[server] listening on ws://{args.host}:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
