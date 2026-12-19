# How fast is one lane-chain round without the final hash?

**The short chain returned much sooner than the full chain.** The timing probe returns only the last pair of lane records.

[Hardware RTT](../README.md) · [Source](../measurements/src/one_round.cu) · [Rows](../measurements/results/chain.csv) · [Run the experiment](../measurements/RUNNING.md#two-server-udp)

Times are **µs** unless marked otherwise. Run `python3 tables.py --check` from the [RTT directory](../README.md) to verify the tables.

RTT runs between software packet timestamps on the witness. The call interval measures the responder's host call to the GPU. The application interval ends after authentication and nonce checking. A separate replay checked device results outside timing. Recording CUDA events changes the path, so the table separates these samples.

<!-- chain -->

The open-loop schedule targeted 3 challenges/s. Mode 15 used 4,224 lanes, each requesting 16 blocks of 128 bytes. That is 8,650,752 requested bytes per round in a synthetic 48,000 MiB region. The earlier full trial used 600 rounds and BLAKE3.

| Job | Sample | Pings | Median | p99 | Max | Call median | App median | CUDA median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chain-idle | ordinary | 150 | 107.651 | 126.721 | 134.441 | 54.291 | 154.571 | — |
| chain-idle | events | 30 | 121.381 | — | 151.851 | 68.391 | 169.271 | 39.712 |
| chain-qwen | ordinary | 200 | 108.991 | 163.391 | 189.292 | 54.900 | 156.841 | — |
| chain-qwen | events | 40 | 122.861 | — | 860.695 | 69.550 | 171.192 | 38.176 |
| chain-prepared | ordinary | 300 | 110.811 | 236.072 | 279.512 | 57.501 | 157.851 | — |
| chain-full | ordinary | 150 | 2,147.021 | 2,297.023 | 3,034.891 | 2,093.994 | 2,194.252 | — |

| Model positions/s | Warmup | Before | Overlap | After |
| --- | ---: | ---: | ---: | ---: |
| chain-qwen | 5,493 | 5,485 | 5,000 | 4,995 |
| chain-prepared | 5,484 | 5,003 | 4,997 | 4,992 |
| chain-full | 5,458 | 5,442 | 5,357 | 4,979 |

<!-- /chain -->

The kernel writes every lane's end state, but a prover could compute just the returned lanes. This is a timing probe and cannot establish residency of the allocation or the model. The full-chain comparison also changed host memory placement. It cannot isolate the cost of the final hash.

In the prepared run the GPU allocation and warmup preceded the baseline. Inference had already slowed before the first measured challenge. The throughput criterion remains open. Overlap includes only complete inference cycles between the first and last measured requests.
