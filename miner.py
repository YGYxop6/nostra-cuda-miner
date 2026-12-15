#!/usr/bin/env python3
"""Nostra GPU miner orchestrator: drives nostra_gpu (stdin/stdout) and the local nostra node HTTP API."""
import json, os, subprocess, sys, time, urllib.request, urllib.error

ADDR = os.environ.get("NOSTRA_ADDR", "0xda22557a313c9d0c0bb005a745e66170f73c5ea3f08f01866ce92edafadd2d9d")
API = os.environ.get("NOSTRA_API", "http://127.0.0.1:4210")
GPU_BIN = os.environ.get("NOSTRA_GPU_BIN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "nostra_gpu"))
THREADS = int(os.environ.get("NOSTRA_THREADS", "10000"))
BLOCK = int(os.environ.get("NOSTRA_BLOCK", "128"))
BATCH_SECONDS = float(os.environ.get("NOSTRA_BATCH_S", "3.0"))


def api_get(path, timeout=20):
    return json.loads(urllib.request.urlopen(API + path, timeout=timeout).read())


def api_post(path, body, timeout=20):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode("utf-8", "replace")[:200], "code": e.code}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    proc = subprocess.Popen([GPU_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1)
    tip = None
    work = None
    nonce = int.from_bytes(os.urandom(8), "big")
    rate = 53000.0
    ok_blocks = 0

    while True:
        try:
            st = api_get("/api/status")
        except Exception as e:
            log("status error %s" % e)
            time.sleep(2)
            continue
        if not st.get("synced"):
            log("node not synced yet (height %s) ..." % st.get("height"))
            time.sleep(3)
            continue
        if work is None or st["tip"] != tip:
            tip = st["tip"]
            try:
                work = api_get("/api/work?miner=" + ADDR)
            except Exception as e:
                log("work error %s" % e)
                time.sleep(2)
                continue
            log("new work height=%s diff=%s target=%s" % (st.get("height"), st.get("difficulty"), work["target"]))

        iters = max(1, int(round(rate * BATCH_SECONDS / THREADS)))
        cmd = "WORK %s %s %d %d %d %d\n" % (work["header"], work["target"], nonce, iters, THREADS, BLOCK)
        try:
            proc.stdin.write(cmd)
            proc.stdin.flush()
        except Exception as e:
            log("gpu process died: %s" % e)
            proc = subprocess.Popen([GPU_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, bufsize=1)
            continue

        found = None
        done = None
        while True:
            line = proc.stdout.readline()
            if not line:
                log("gpu process closed stdout")
                break
            line = line.strip()
            if line.startswith("DONE"):
                p = line.split()
                done = (int(p[1]), float(p[2]), float(p[3]))
                flag = int(p[4]) if len(p) > 4 else 0
                if not flag:
                    break
            elif line.startswith("FOUND"):
                p = line.split()
                found = (int(p[1]), p[2])
                break
            elif line.startswith("ERR"):
                log("gpu: " + line)
                done = (0, 0.0, 0.0)
                break
        if done:
            hashes, secs, r = done
            if r > 0:
                rate = 0.5 * rate + 0.5 * r
            nonce = (nonce + hashes) & 0xFFFFFFFFFFFFFFFF
            log("batch %.0f hashes %.2fs %.1f kH/s" % (hashes, secs, r / 1000.0))
        if found:
            fn, hhex = found
            log("FOUND nonce=%d — submitting" % fn)
            res = api_post("/api/work", {"header": hhex})
            log("submit -> %s" % res)
            if "height" in res:
                ok_blocks += 1
                log("*** ACCEPTED block %s (total %d this session)" % (res.get("height"), ok_blocks))
            work = None  # force refresh
        if not line:
            break

if __name__ == "__main__":
    main()
