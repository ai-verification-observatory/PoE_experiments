#include "../src/common.hpp"
#include "gpu.hpp"
using namespace pairrtt;
int main() {
    setup();
    constexpr int n = 4096;
    Cipher req, rep, other;
    ubyte keys[64];
    memcpy(keys, req.key, 32);
    memcpy(keys + 32, rep.key, 32);
    U seed;
    randombytes_buf(&seed, 8);
    Device d;
    d.init(keys, seed, n);
    vector<Frame> packets(n), results(n);
    vector<Body> plain(n);
    vector<int> ok(n);
    for (int i = 0; i < n; i++) {
        randombytes_buf(&plain[i], 16);
        if (i == 0)
            plain[i].word[0] = 0;
        if (i == 1)
            plain[i].word[0] = MASK;
        req.seal(packets[i], i + 1, plain[i], 16);
    }
    d.test(n, packets.data(), results.data(), ok.data());
    u64 last = 0;
    for (int i = 0; i < n; i++) {
        Body got{};
        require(ok[i] && rep.open(got, results[i], 48, last) && last == u64(i + 1),
                "reply authentication " + to_string(i));
        reference(seed, plain[i].word[0] & MASK, plain[i].data);
        require(!memcmp(&plain[i], &got, 48), "contents");
    }
    for (int i = n - 1; i >= 0; i--) {
        if (i % 4 == 0)
            packets[i].bytes[i % 16] ^= 1;
        if (i % 4 == 1)
            packets[i].bytes[16 + (i % 16)] ^= 64;
        if (i % 4 == 2)
            packets[i] = packets[i - 1];
        if (i % 4 == 3)
            other.seal(packets[i], i + 1, plain[i], 16);
    }
    d.test(n, packets.data(), results.data(), ok.data());
    Frame empty{};
    for (int i = 0; i < n; i++)
        require(!ok[i] && !memcmp(&empty, &results[i], 72), "invalid accepted");
    d.release();
    printf("Verified %d authenticated replies including boundary slots. Rejected %d ciphertext, "
           "tag, replay and wrong-key cases.\n",
           n, n);
}
