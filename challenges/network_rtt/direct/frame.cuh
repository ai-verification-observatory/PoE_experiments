// Fixed-size compatibility implementation for the synthetic challenge benchmark.
// All AES and GHASH intermediates use little-endian 32-bit words. GPU work is
// one warp per serial transaction. The lookup tables are for experiments only.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace auth {
using W = uint32_t;
using U = uint64_t;
struct alignas(16) Block {
    W w[4];
};
struct Keys {
    W t[256];
    W rk[2][60];
    Block lengths[2];
};
struct Scratch {
    W t[256];
    Block stream[6];
    W req[10], rep[18], nonce[4];
};
__host__ __device__ inline W rot(W x, int n) { return x << n | x >> (32 - n); }
__host__ __device__ inline W sub(const W *t, W x) {
    return ((t[x & 255] >> 8) & 255) | (t[(x >> 8) & 255] & 0xff00) |
           ((t[(x >> 16) & 255] & 0xff00) << 8) | ((t[x >> 24] & 0xff00) << 16);
}
__host__ __device__ inline Block aes(const W *t, const W *key, Block in) {
    W a[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        a[i] = in.w[i] ^ key[i];
    for (int r = 1; r < 14; r++) {
        W b[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            b[i] = key[4 * r + i] ^ t[a[i] & 255] ^ rot(t[(a[(i + 1) & 3] >> 8) & 255], 8) ^
                   rot(t[(a[(i + 2) & 3] >> 16) & 255], 16) ^ rot(t[a[(i + 3) & 3] >> 24], 24);
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            a[i] = b[i];
    }
    Block ret;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        W col = (a[i] & 255) | (a[(i + 1) & 3] & 0xff00) | (a[(i + 2) & 3] & 0xff0000) |
                (a[(i + 3) & 3] & 0xff000000);
        ret.w[i] = sub(t, col) ^ key[56 + i];
    }
    return ret;
}
inline W mul8(W a, W b) {
    W c = 0;
    for (; b; b >>= 1) {
        if (b & 1)
            c ^= a;
        a = (a << 1) ^ ((a & 128) ? 0x11b : 0);
    }
    return c;
}
inline Block mul128(Block x, Block y) {
    Block z{};
    auto a = (unsigned char *)&x, b = (unsigned char *)&y, c = (unsigned char *)&z;
    for (int i = 0; i < 128; i++) {
        if (a[i / 8] & (128 >> (i % 8)))
            for (int j = 0; j < 16; j++)
                c[j] ^= b[j];
        unsigned char carry = (b[15] & 1) ? 0xe1 : 0;
        for (int j = 15; j > 0; j--)
            b[j] = (b[j] >> 1) | (b[j - 1] << 7);
        b[0] = (b[0] >> 1) ^ carry;
    }
    return z;
}
inline void prepare(Keys &keys, std::vector<Block> &coeff, const unsigned char *raw) {
    for (W i = 0; i < 256; i++) {
        W s = 1;
        for (W j = 0; j < 254; j++)
            s = mul8(s, i);
        W x = s ^ 99;
        for (int k = 1; k <= 4; k++)
            x ^= ((s << k) | (s >> (8 - k))) & 255;
        keys.t[i] = mul8(2, x) | (x << 8) | (x << 16) | (mul8(3, x) << 24);
    }
    coeff.resize(2 * 64 * 256);
    for (int d = 0; d < 2; d++) {
        W *key = keys.rk[d], rc = 1;
        std::memcpy(key, raw + 32 * d, 32);
        for (int i = 8; i < 60; i++) {
            W v = key[i - 1];
            if (!(i % 8)) {
                v = sub(keys.t, rot(v, 24)) ^ rc;
                rc = mul8(rc, 2);
            } else if (i % 8 == 4)
                v = sub(keys.t, v);
            key[i] = v ^ key[i - 8];
        }
        Block h[6]{};
        h[1] = aes(keys.t, key, Block{});
        for (int i = 2; i <= 5; i++)
            h[i] = mul128(h[i - 1], h[1]);
        int n = d ? 3 : 1;
        Block length{};
        auto p = (unsigned char *)&length;
        p[7] = 64;
        p[14] = (n * 128) >> 8;
        p[15] = (n * 128) & 255;
        keys.lengths[d] = mul128(length, h[1]);
        for (int pos = 0; pos < 8 + 16 * n; pos++) {
            int power = (pos < 8) ? n + 2 : n + 1 - (pos - 8) / 16;
            int index = (pos < 8) ? pos : (pos - 8) % 16;
            Block *row = &coeff[(d * 64 + pos) * 256];
            for (int bit = 0; bit < 8; bit++) {
                Block v{};
                ((unsigned char *)&v)[index] = 1 << bit;
                auto tmp = mul128(v, h[power]);
                for (int j = 0; j < (1 << bit); j++)
                    for (int k = 0; k < 4; k++)
                        row[j + (1 << bit)].w[k] = row[j].w[k] ^ tmp.w[k];
            }
        }
    }
}
template <int D>
__device__ __forceinline__ Block ghash(const W *data, const Block *coeff, const Keys *keys) {
    int lane = threadIdx.x;
    Block acc{};
#pragma unroll
    for (int base = 0; base < (D ? 56 : 24); base += 32) {
        int pos = lane + base;
        if (pos < (D ? 56 : 24)) {
            auto val = (data[pos / 4] >> (8 * (pos % 4))) & 255;
            auto contribution = coeff[(D * 64 + pos) * 256 + val];
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc.w[j] ^= contribution.w[j];
        }
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++)
            acc.w[j] ^= __shfl_xor_sync(0xffffffff, acc.w[j], k);
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
        acc.w[j] ^= keys->lengths[D].w[j];
    return acc;
}
__device__ __forceinline__ bool answer(Scratch &s, U id, const volatile W *in, volatile W *out,
                                       const Keys *keys, const Block *coeff, const W *data) {
    int lane = threadIdx.x;
    if (lane < 10)
        s.req[lane] = in[lane];
    if (lane < 6) {
        int d = lane >= 2;
        W counter = d ? lane - 1 : lane + 1;
        s.stream[lane] = aes(s.t, keys->rk[d], Block{{0, W(id), W(id >> 32), counter << 24}});
    }
    __syncwarp();
    Block mac = ghash<0>(s.req, coeff, keys);
    W diff = (s.req[0] ^ W(id)) | (s.req[1] ^ W(id >> 32));
#pragma unroll
    for (int j = 0; j < 4; j++)
        diff |= s.req[6 + j] ^ s.stream[0].w[j] ^ mac.w[j];
    if (__any_sync(0xffffffff, diff != 0))
        return false;
    if (lane < 4)
        s.nonce[lane] = s.req[2 + lane] ^ s.stream[1].w[lane];
    __syncwarp();
    if (lane < 2)
        s.rep[lane] = s.req[lane];
    if (lane < 12) {
        W plain = lane < 4 ? s.nonce[lane] : data[(s.nonce[0] & 0x1ffffffU) * 8 + lane - 4];
        s.rep[2 + lane] = plain ^ s.stream[3 + lane / 4].w[lane % 4];
    }
    __syncwarp();
    Block tag = ghash<1>(s.rep, coeff, keys);
    if (lane < 4)
        s.rep[14 + lane] = s.stream[2].w[lane] ^ tag.w[lane];
    __syncwarp();
    if (lane < 18)
        out[lane] = s.rep[lane];
    __syncwarp();
    return true;
}
} // namespace auth
