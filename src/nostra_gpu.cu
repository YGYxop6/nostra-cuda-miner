// Nostra (nostra.sh) CUDA miner — scrypt(N=4096, r=8, p=1) over the 117-byte Nostra header.
//
// Header layout (all big-endian):
//   version(1) | height(4) | previous(32) | payments(32) | miner(32) | time(8) | nonce(8)
// powHash = scrypt(header, header, 32)   (salt = the same 117 bytes)
// A block is valid when powHash, read as a big-endian uint256, is <= target.
//
// Kernel tricks (measured 16.4 -> 53.5 kH/s on an RTX 4090):
//   * TMTO k=2  : store only even V blocks (2 MiB per hash instead of 4 MiB), so twice as
//                 many threads fit in VRAM.  Odd blocks are recomputed as BlockMix(V[j-1]).
//   * uint4     : all BlockMix local-memory traffic is 128-bit vectorised.
//   * fused XOR : pass 2 needs BlockMix(cur ^ V[j]); blockmix_xor() folds the XOR into the
//                 Salsa loop instead of doing a separate XOR pass over the 1 KB state.
//
// stdin/stdout protocol (driven by miner.py, which owns the local nostra node HTTP API):
//   WORK <headerhex> <targethex> <nonce_base> <iters> <threads> <block>
//   DUMP <headerhex> <nonce>        ->  HASH <hex>
//   QUIT
// Output: DONE <hashes> <secs> <H/s> <flag> <found nonce>  [then  FOUND <nonce> <headerhex>]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <iostream>
#include <sstream>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

#define N_SCRYPT 4096
#define NW 256
#define VBLOCKS (N_SCRYPT / 2)   // TMTO k=2: only every other V block is stored

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
__device__ __forceinline__ uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

__constant__ uint32_t KC[64] = {
 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
__constant__ uint32_t H0[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};

struct Sha { uint32_t h[8]; uint8_t buf[64]; uint32_t bl; uint64_t tot; };

__device__ __forceinline__ void sha_block(Sha &s, const uint8_t *p) {
  uint32_t w[64];
  #pragma unroll
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) | ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
  for (int i = 16; i < 64; i++) {
    uint32_t x = w[i-15], y = w[i-2];
    w[i] = w[i-16] + (rotr(x,7) ^ rotr(x,18) ^ (x >> 3)) + w[i-7] + (rotr(y,17) ^ rotr(y,19) ^ (y >> 10));
  }
  uint32_t a=s.h[0], b=s.h[1], c=s.h[2], d=s.h[3], e=s.h[4], f=s.h[5], g=s.h[6], h=s.h[7];
  #pragma unroll
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = h + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25)) + ((e & f) ^ (~e & g)) + KC[i] + w[i];
    uint32_t t2 = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  s.h[0]+=a; s.h[1]+=b; s.h[2]+=c; s.h[3]+=d; s.h[4]+=e; s.h[5]+=f; s.h[6]+=g; s.h[7]+=h;
}

__device__ __forceinline__ void sha_init(Sha &s) {
  #pragma unroll
  for (int i = 0; i < 8; i++) s.h[i] = H0[i];
  s.bl = 0; s.tot = 0;
}

__device__ void sha_update(Sha &s, const uint8_t *d, uint32_t n) {
  for (uint32_t i = 0; i < n; i++) {
    s.buf[s.bl++] = d[i];
    if (s.bl == 64) { sha_block(s, s.buf); s.bl = 0; }
  }
  s.tot += n;
}

__device__ void sha_final(Sha &s, uint8_t out[32]) {
  uint64_t bits = s.tot * 8;
  s.buf[s.bl++] = 0x80;
  if (s.bl > 56) { while (s.bl < 64) s.buf[s.bl++] = 0; sha_block(s, s.buf); s.bl = 0; }
  while (s.bl < 56) s.buf[s.bl++] = 0;
  for (int i = 0; i < 8; i++) s.buf[56+i] = (uint8_t)(bits >> (56 - 8*i));
  sha_block(s, s.buf);
  for (int i = 0; i < 8; i++) {
    out[4*i]   = (uint8_t)(s.h[i] >> 24);
    out[4*i+1] = (uint8_t)(s.h[i] >> 16);
    out[4*i+2] = (uint8_t)(s.h[i] >> 8);
    out[4*i+3] = (uint8_t)(s.h[i]);
  }
}

struct Hmac { uint8_t ipad[64]; uint8_t opad[64]; };

__device__ void hmac_init(Hmac &c, const uint8_t *key, uint32_t klen) {
  uint8_t K[64];
  #pragma unroll
  for (int i = 0; i < 64; i++) K[i] = 0;
  if (klen > 64) {
    Sha s; sha_init(s); sha_update(s, key, klen);
    uint8_t d[32]; sha_final(s, d);
    for (int i = 0; i < 32; i++) K[i] = d[i];
  } else {
    for (uint32_t i = 0; i < klen; i++) K[i] = key[i];
  }
  for (int i = 0; i < 64; i++) { c.ipad[i] = K[i] ^ 0x36; c.opad[i] = K[i] ^ 0x5c; }
}

__device__ void hmac_do(const Hmac &c, const uint8_t *m1, uint32_t l1, const uint8_t *m2, uint32_t l2, uint8_t out[32]) {
  uint8_t inner[32];
  Sha s;
  sha_init(s); sha_update(s, c.ipad, 64); sha_update(s, m1, l1); if (l2) sha_update(s, m2, l2); sha_final(s, inner);
  sha_init(s); sha_update(s, c.opad, 64); sha_update(s, inner, 32); sha_final(s, out);
}

__device__ __forceinline__ void salsa20_8(uint32_t x[16]) {
  uint32_t z[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) z[i] = x[i];
  #pragma unroll
  for (int r = 0; r < 4; r++) {
    z[ 4] ^= rotl(z[ 0] + z[12],  7); z[ 8] ^= rotl(z[ 4] + z[ 0],  9);
    z[12] ^= rotl(z[ 8] + z[ 4], 13); z[ 0] ^= rotl(z[12] + z[ 8], 18);
    z[ 9] ^= rotl(z[ 5] + z[ 1],  7); z[13] ^= rotl(z[ 9] + z[ 5],  9);
    z[ 1] ^= rotl(z[13] + z[ 9], 13); z[ 5] ^= rotl(z[ 1] + z[13], 18);
    z[14] ^= rotl(z[10] + z[ 6],  7); z[ 2] ^= rotl(z[14] + z[10],  9);
    z[ 6] ^= rotl(z[ 2] + z[14], 13); z[10] ^= rotl(z[ 6] + z[ 2], 18);
    z[ 3] ^= rotl(z[15] + z[11],  7); z[ 7] ^= rotl(z[ 3] + z[15],  9);
    z[11] ^= rotl(z[ 7] + z[ 3], 13); z[15] ^= rotl(z[11] + z[ 7], 18);

    z[ 1] ^= rotl(z[ 0] + z[ 3],  7); z[ 2] ^= rotl(z[ 1] + z[ 0],  9);
    z[ 3] ^= rotl(z[ 2] + z[ 1], 13); z[ 0] ^= rotl(z[ 3] + z[ 2], 18);
    z[ 6] ^= rotl(z[ 5] + z[ 4],  7); z[ 7] ^= rotl(z[ 6] + z[ 5],  9);
    z[ 4] ^= rotl(z[ 7] + z[ 6], 13); z[ 5] ^= rotl(z[ 4] + z[ 7], 18);
    z[11] ^= rotl(z[10] + z[ 9],  7); z[ 8] ^= rotl(z[11] + z[10],  9);
    z[ 9] ^= rotl(z[ 8] + z[11], 13); z[10] ^= rotl(z[ 9] + z[ 8], 18);
    z[12] ^= rotl(z[15] + z[14],  7); z[13] ^= rotl(z[12] + z[15],  9);
    z[14] ^= rotl(z[13] + z[12], 13); z[15] ^= rotl(z[14] + z[13], 18);
  }
  #pragma unroll
  for (int i = 0; i < 16; i++) x[i] += z[i];
}

// BlockMix with r=8: in/out are 256 uint32 words (1024 bytes)
__device__ __forceinline__ void blockmix(const uint32_t *in_, uint32_t *out_) {
  const uint4 *in = (const uint4 *)in_;
  uint4 *out = (uint4 *)out_;
  uint32_t X[16];
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    uint4 v = in[15*4 + j];
    X[4*j] = v.x; X[4*j+1] = v.y; X[4*j+2] = v.z; X[4*j+3] = v.w;
  }
  for (int i = 0; i < 16; i++) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      uint4 v = in[i*4 + j];
      X[4*j]   ^= v.x; X[4*j+1] ^= v.y; X[4*j+2] ^= v.z; X[4*j+3] ^= v.w;
    }
    salsa20_8(X);
    int dst = (i & 1) ? (8 + (i >> 1)) : (i >> 1);
    #pragma unroll
    for (int j = 0; j < 4; j++) out[dst*4 + j] = make_uint4(X[4*j], X[4*j+1], X[4*j+2], X[4*j+3]);
  }
}

__device__ __forceinline__ void blockmix_xor(const uint32_t *a_, const uint32_t *b_, uint32_t *out_) {
  const uint4 *a = (const uint4 *)a_;
  const uint4 *b = (const uint4 *)b_;
  uint4 *out = (uint4 *)out_;
  uint32_t X[16];
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    uint4 v = a[15*4 + j], w = b[15*4 + j];
    X[4*j] = v.x ^ w.x; X[4*j+1] = v.y ^ w.y; X[4*j+2] = v.z ^ w.z; X[4*j+3] = v.w ^ w.w;
  }
  for (int i = 0; i < 16; i++) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      uint4 v = a[i*4 + j], w = b[i*4 + j];
      X[4*j]   ^= v.x ^ w.x; X[4*j+1] ^= v.y ^ w.y; X[4*j+2] ^= v.z ^ w.z; X[4*j+3] ^= v.w ^ w.w;
    }
    salsa20_8(X);
    int dst = (i & 1) ? (8 + (i >> 1)) : (i >> 1);
    #pragma unroll
    for (int j = 0; j < 4; j++) out[dst*4 + j] = make_uint4(X[4*j], X[4*j+1], X[4*j+2], X[4*j+3]);
  }
}

__device__ void scrypt_hash(const uint8_t hdr[117], uint32_t *V, uint8_t out[32]) {
  Hmac c;
  hmac_init(c, hdr, 117);
  __align__(16) uint32_t X[NW], Y[NW], T[NW];
  uint8_t *Xb = (uint8_t *)X;
  for (int i = 1; i <= 32; i++) {
    uint8_t idx[4] = {0, 0, (uint8_t)(i >> 8), (uint8_t)i};
    hmac_do(c, hdr, 117, idx, 4, Xb + (i - 1) * 32);
  }
  uint32_t *cur = X, *nxt = Y;
  // pass 1: store only even V blocks (2 MiB per hash instead of 4 MiB)
  for (int i = 0; i < N_SCRYPT; i++) {
    if ((i & 1) == 0) {
      uint4 *vd = (uint4 *)(V + (size_t)(i >> 1) * NW);
      const uint4 *cs = (const uint4 *)cur;
      #pragma unroll 4
      for (int k = 0; k < NW / 4; k++) vd[k] = cs[k];
    }
    blockmix(cur, nxt);
    uint32_t *t = cur; cur = nxt; nxt = t;
  }
  // pass 2: odd j -> V[j] = BlockMix(V[j-1]) recomputed into T; XOR fused into blockmix_xor
  for (int i = 0; i < N_SCRYPT; i++) {
    uint32_t j = cur[NW - 16] & (N_SCRYPT - 1);
    const uint32_t *src;
    if ((j & 1) == 0) {
      src = V + (size_t)(j >> 1) * NW;
    } else {
      blockmix(V + (size_t)(j >> 1) * NW, T);
      src = T;
    }
    blockmix_xor(cur, src, nxt);
    uint32_t *t = cur; cur = nxt; nxt = t;
  }
  uint8_t idx1[4] = {0, 0, 0, 1};
  hmac_do(c, (const uint8_t *)cur, 1024, idx1, 4, out);
}

__device__ __forceinline__ bool le_target(const uint8_t out[32], const uint8_t tgt[32]) {
  for (int i = 0; i < 32; i++) {
    if (out[i] < tgt[i]) return true;
    if (out[i] > tgt[i]) return false;
  }
  return true;
}

__global__ void mine_kernel(const uint8_t *g_hdr, const uint8_t *g_tgt, uint64_t nonce_base, uint32_t iters,
                            uint64_t *g_found, uint32_t *g_flag, uint32_t *g_vmem) {
  uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  uint8_t hdr[117];
  #pragma unroll
  for (int i = 0; i < 117; i++) hdr[i] = g_hdr[i];
  uint32_t *V = g_vmem + tid * (uint64_t)(VBLOCKS * NW);
  uint8_t out[32];
  volatile uint32_t *flag = g_flag;
  for (uint32_t k = 0; k < iters; k++) {
    uint64_t nonce = nonce_base + tid + (uint64_t)k * stride;
    #pragma unroll
    for (int b = 0; b < 8; b++) hdr[109 + b] = (uint8_t)(nonce >> (56 - 8 * b));
    scrypt_hash(hdr, V, out);
    if (le_target(out, g_tgt)) {
      if (atomicExch(g_flag, 1u) == 0) *g_found = nonce;
      break;
    }
    if (*flag) break;
  }
}

__global__ void hash_one_kernel(const uint8_t *g_hdr, uint64_t nonce, uint8_t *g_out, uint32_t *g_vmem) {
  uint8_t hdr[117];
  for (int i = 0; i < 117; i++) hdr[i] = g_hdr[i];
  for (int b = 0; b < 8; b++) hdr[109 + b] = (uint8_t)(nonce >> (56 - 8 * b));
  uint8_t out[32];
  scrypt_hash(hdr, g_vmem, out);
  for (int i = 0; i < 32; i++) g_out[i] = out[i];
}

static int hex2bytes(const char *hex, uint8_t *out, int maxlen) {
  int n = (int)strlen(hex);
  if (n % 2) return -1;
  if (n / 2 > maxlen) return -1;
  for (int i = 0; i < n / 2; i++) {
    unsigned int v; sscanf(hex + 2 * i, "%2x", &v); out[i] = (uint8_t)v;
  }
  return n / 2;
}

static void bytes2hex(const uint8_t *b, int n, char *out) {
  for (int i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", b[i]);
  out[2 * n] = 0;
}

int main() {
  uint8_t *d_hdr = nullptr, *d_tgt = nullptr;
  uint32_t *d_vmem = nullptr, *d_flag = nullptr;
  uint64_t *d_found = nullptr;
  size_t vmem_bytes = 0;
  int cur_threads = 0;

  cudaMalloc(&d_hdr, 117);
  cudaMalloc(&d_tgt, 32);
  cudaMalloc(&d_flag, 4);
  cudaMalloc(&d_found, 8);
  vmem_bytes = (size_t)VBLOCKS * NW * sizeof(uint32_t);
  cudaError_t e = cudaMalloc(&d_vmem, vmem_bytes);
  if (e != cudaSuccess) { printf("ERR cudaMalloc %s\n", cudaGetErrorString(e)); return 1; }
  cur_threads = 1;

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ss(line);
    std::string cmd; ss >> cmd;
    if (cmd == "QUIT" || cmd == "quit") break;
    if (cmd == "DUMP") {
      std::string hexh; unsigned long long nonce;
      ss >> hexh >> nonce;
      uint8_t h[117]; hex2bytes(hexh.c_str(), h, 117);
      cudaMemcpy(d_hdr, h, 117, cudaMemcpyHostToDevice);
      uint8_t *d_out; cudaMalloc(&d_out, 32);
      hash_one_kernel<<<1, 1>>>(d_hdr, (uint64_t)nonce, d_out, d_vmem);
      cudaError_t err = cudaDeviceSynchronize();
      if (err != cudaSuccess) { printf("ERR kernel %s\n", cudaGetErrorString(err)); fflush(stdout); continue; }
      uint8_t o[32]; cudaMemcpy(o, d_out, 32, cudaMemcpyDeviceToHost); cudaFree(d_out);
      char hx[65]; bytes2hex(o, 32, hx);
      printf("HASH %s\n", hx); fflush(stdout);
      continue;
    }
    if (cmd == "WORK") {
      std::string hexh, hext; unsigned long long nbase; long long iters; int threads = 0; int block = 128;
      ss >> hexh >> hext >> nbase >> iters;
      if (ss >> threads) {}
      if (ss >> block) {}
      if (block < 32) block = 32; if (block > 512) block = 512;
      if (threads <= 0) {
        size_t fr, tot; cudaMemGetInfo(&fr, &tot);
        size_t per = (size_t)VBLOCKS * NW * sizeof(uint32_t);
        threads = (int)((fr - (size_t)512 * 1024 * 1024) / per);
        if (threads > 65536) threads = 65536;
        if (threads < 64) threads = 64;
      }
      if (threads > cur_threads) {
        if (d_vmem) cudaFree(d_vmem);
        vmem_bytes = (size_t)threads * VBLOCKS * NW * sizeof(uint32_t);
        e = cudaMalloc(&d_vmem, vmem_bytes);
        if (e != cudaSuccess) { printf("ERR vmem %s\n", cudaGetErrorString(e)); fflush(stdout); continue; }
        cur_threads = threads;
      }
      uint8_t h[117], t[32];
      if (hex2bytes(hexh.c_str(), h, 117) != 117 || hex2bytes(hext.c_str(), t, 32) != 32) {
        printf("ERR bad hex\n"); fflush(stdout); continue;
      }
      cudaMemcpy(d_hdr, h, 117, cudaMemcpyHostToDevice);
      cudaMemcpy(d_tgt, t, 32, cudaMemcpyHostToDevice);
      uint32_t zero = 0; cudaMemcpy(d_flag, &zero, 4, cudaMemcpyHostToDevice);
      uint64_t zf = 0; cudaMemcpy(d_found, &zf, 8, cudaMemcpyHostToDevice);

      int grid = (threads + block - 1) / block;
      int real_threads = grid * block;
      if (real_threads > cur_threads) { grid = cur_threads / block; real_threads = grid * block; }

      auto t0 = std::chrono::steady_clock::now();
      mine_kernel<<<grid, block>>>(d_hdr, d_tgt, (uint64_t)nbase, (uint32_t)iters, d_found, d_flag, d_vmem);
      e = cudaDeviceSynchronize();
      auto t1 = std::chrono::steady_clock::now();
      double secs = std::chrono::duration<double>(t1 - t0).count();
      if (e != cudaSuccess) { printf("ERR kernel %s\n", cudaGetErrorString(e)); fflush(stdout); continue; }
      uint32_t flag = 0; uint64_t found = 0;
      cudaMemcpy(&flag, d_flag, 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(&found, d_found, 8, cudaMemcpyDeviceToHost);
      uint64_t hashes = (uint64_t)real_threads * (uint64_t)iters;
      printf("DONE %llu %.3f %.1f %u %llu\n", (unsigned long long)hashes, secs, hashes / secs, flag, (unsigned long long)found);
      if (flag) {
        // print header hex with the found nonce
        uint8_t hh[117]; memcpy(hh, h, 117);
        for (int b = 0; b < 8; b++) hh[109 + b] = (uint8_t)(found >> (56 - 8 * b));
        char hx[235]; bytes2hex(hh, 117, hx);
        printf("FOUND %llu %s\n", (unsigned long long)found, hx);
      }
      fflush(stdout);
      continue;
    }
    printf("ERR unknown\n"); fflush(stdout);
  }
  return 0;
}
