# Nostra CUDA miner

A from-scratch CUDA miner for **Nostra** ([nostra.sh](https://nostra.sh)) proof of work —
`scrypt(N=4096, r=8, p=1)` over the 117-byte Nostra header — plus a small Python driver that
mines through a local Nostra node's HTTP API.

**~53.5 kH/s on an RTX 4090.** The official miner is JavaScript and meant for ordinary
processors: `nostra mine` on a 12-core desktop CPU measured 1.25 kH/s, so this is ~40×.

## What is proven, and what is not

Verified:

* **Bit-exact** against Node's `scryptSync(header, header, 32)` / Python's
  `hashlib.scrypt(header, salt=header, n=4096, r=8, p=1)`: `DUMP` for nonce 0 and nonce 1
  matches on both Ada (sm_89, RTX 4090) and Ampere (sm_86, RTX A6000).
* **The submission path works end to end**: template from `GET /api/work` → kernel reports
  `FOUND` → `POST /api/work {"header": ...}` → the node parses the header and validates the
  block. Tested with a deliberately easy target, which got the expected
  `400 {"error":"This block does not have enough work."}`.
* **Not yet observed**: a mainnet block found by this code. At 53 kH/s against a ~820 kH/s
  network the expected time is ~17 minutes per block, and we had not seen one at the time of
  publishing. Until you see `*** ACCEPTED block` in your own log, treat "mines real blocks"
  as unverified.

Not provided:

* **No pool protocol.** This is solo mining through your own node: you win the whole block
  or you get nothing.
* **No wallet, no keys.** You give it a payout address; the node builds the block header.

## Numbers

| GPU / miner | kH/s | notes |
|---|---|---|
| RTX 4090 24 GB | **53.5** | 10,000 threads × 2 MiB of VRAM, 128-thread blocks, ~341 W |
| RTX A6000 48 GB | 14.0 | 84 SMs; the extra 24 GB of VRAM does not help this algorithm |
| official `nostra mine` (CPU) | ~1.25 | 12-core desktop, JavaScript, all threads |

Measured on CUDA 12.4 / driver 570.x with `-O3 -arch=sm_89`. At the time of writing the
network is ~820 kH/s, so 53.5 kH/s is ~6.5 % of the blocks (~1 block per 17 minutes on
average). A block pays 89.18 N (25 % of the scheduled reward is burned) plus all fees.

## How it works

1. `miner.py` polls `GET /api/status` on the local node; whenever the tip changes it pulls a
   fresh template with `GET /api/work?miner=<address>` → `{header, target}`.
2. It feeds the template to `nostra_gpu` over a tiny stdin/stdout protocol:
   `WORK <header hex> <target hex> <nonce_base> <iters> <threads> <block>`.
   The kernel sweeps `iters × threads` nonces and answers
   `DONE <hashes> <secs> <H/s> <flag> <found nonce>`; when a hash is `<= target` it also
   prints `FOUND <nonce> <header hex with that nonce>`.
3. `miner.py` posts the found header back: `POST /api/work {"header": "..."}` → the node
   accepts the block and relays it to its peers.

Kernel design (scrypt N=4096, r=8, p=1):

* **TMTO k=2.** The scrypt V table is 4 MiB per hash. We store only the even blocks
  `V[2k]` (2 MiB) and recompute an odd block as `BlockMix(V[j-1])` when pass 2 needs it.
  That doubles the number of hashes that fit in VRAM: 24 GB / 2 MiB ≈ 11,500 threads
  instead of 5,760 — a bigger win than the extra recomputation costs.
* **128-bit vectorised BlockMix.** Every local-memory load/store of the 1 KB state is a
  `uint4`. This alone was 2.8× over the scalar kernel.
* **Fused XOR (`blockmix_xor`).** Pass 2 needs `BlockMix(cur ^ V[j])`; the XOR is folded into
  the Salsa20/8 loop so each block is read once and Salsa runs once — no separate XOR pass.
  +15 %.
* 10,000 threads with 128-thread blocks is the measured optimum; throughput saturates around
  10,000 threads (11,584 was slower).

### Optimisation log (RTX 4090)

| variant | kH/s | |
|---|---|---|
| v1: plain scrypt, full 4 MiB V, 5,760 threads | 16.4 | baseline |
| k2: TMTO k=2, scalar BlockMix | 21.0 | |
| k2v: TMTO + `uint4` vectorised BlockMix | 49.2 | |
| **k2f: + fused XOR (`blockmix_xor`)** | **53.5** | **this code** |
| k1v: full V table + vectorised (5,760 threads) | 42.9 | fewer threads beats fewer blockmixes |
| k2sv: X/Y state in shared memory | 34.3 | bank conflicts, no 128-bit access |
| k2ft: only the T scratch buffer in shared memory | 32.2 | |
| k2fp: manual prefetch + full unroll | 44.8 | register pressure, 96 regs |
| k2d: two nonces per thread (ILP 2) | 38.1 | compiler does not interleave the two streams |

Why it stops around 53: the SM issue rate is only ~3 % used, so it is not instruction bound.
Per-SM throughput saturates at ~400 H/s regardless of 2 or 4 warps per SM, at about
1.7 TB/s of local/VRAM traffic (~32 MB per hash). Going further means cutting the memory
traffic per hash (for example streaming several BlockMix steps in registers), not adding
threads. `nvidia-smi` shows no power or clock limit: 450 W cap, ~341 W drawn, SM ~2760 MHz.

## Build

```sh
make                    # ARCH=sm_89 (RTX 40xx) by default
make ARCH=sm_86         # RTX 30xx, RTX A-series
make ARCH=sm_80         # A100
make ARCH=sm_75         # RTX 20xx / T4
```

or directly:

```sh
nvcc -O3 -arch=sm_89 -o nostra_gpu src/nostra_gpu.cu
```

Needs CUDA 12.x and an NVIDIA GPU. No other dependencies — SHA-256, HMAC, Salsa20/8,
BlockMix and the scrypt driver are all in the one `.cu` file.

## Run

You need a synced Nostra node on the same machine (`nostra node --plain`, Node.js ≥ 22,
API on `127.0.0.1:4210`).

```sh
./nostra_gpu   # (built by make)
NOSTRA_ADDR=0x<your payout address> python3 miner.py
```

Environment variables:

| var | default | |
|---|---|---|
| `NOSTRA_ADDR` | author's address | payout address (the `miner` field of the header) |
| `NOSTRA_API` | `http://127.0.0.1:4210` | local node API |
| `NOSTRA_THREADS` | `10000` | 2 MiB VRAM per thread; 10000 ≈ 20 GB |
| `NOSTRA_BLOCK` | `128` | CUDA threads per block |
| `NOSTRA_BATCH_S` | `3.0` | seconds per launch; work is refreshed every batch |
| `NOSTRA_GPU_BIN` | `./nostra_gpu` | path to the binary |

Log output:

```
02:31:49 new work height=899 diff=56168286 target=0000004c774f702d...
02:31:55 batch 159744 hashes 2.99s 53.5 kH/s
02:31:58 FOUND nonce=12345678 — submitting
02:31:58 submit -> {'height': 899, 'id': '...'}
02:31:58 *** ACCEPTED block 899 (total 1 this session)
```

## Kernel protocol (stdin/stdout)

```
WORK <header hex 234 chars> <target hex 64 chars> <nonce_base> <iters> <threads> <block>
DUMP <header hex 234 chars> <nonce>     ->  HASH <hex>
QUIT
```

`DONE <hashes> <secs> <H/s> <flag> <found nonce>` after every `WORK`; if `flag=1` it is
followed by `FOUND <nonce> <117-byte header hex with the nonce filled in>`.

## Check it yourself

```sh
H=01000003...        # the 117-byte header as hex (234 chars)
echo "DUMP $H 0" | ./nostra_gpu
python3 - "$H" <<'PY'
import hashlib, sys
h = bytes.fromhex(sys.argv[1])[:109] + bytes(8)   # zero the nonce field
print(hashlib.scrypt(h, salt=h, n=4096, r=8, p=1, dklen=32, maxmem=64*1024*1024).hex())
PY
```

The two hashes must be identical. Same for nonce 1 (write `1` as 8 big-endian bytes at
offset 109).

## Caveats

* Solo mining only: you either find the block or your work is wasted.
* Nostra's roadmap mentions a move to RandomX, which would end this GPU advantage.
* Target is a big-endian 256-bit integer; valid when `powHash <= target`.
* Fees are tiny and the coin is worth very little — do not expect profit.

## License

MIT — see [LICENSE](LICENSE).
