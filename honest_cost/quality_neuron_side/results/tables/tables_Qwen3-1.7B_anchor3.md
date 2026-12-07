
### Qwen3-1.7B, FP8 W8A8: KL vs master, 16 windows; `per-token FP8 acts / BF16 acts`; GPTQ budget ['1024x8192']

| transform | BF16 weights | RTN | GPTQ (deployed cal) | GPTQ (logged cal) | GPTQ deployed - resid |
|---|---|---|---|---|---|
| unrot |  | 0.0176 / 0.0101 | 0.0153 / 0.0082 | 0.0158 / 0.0081 | -0.0121 |
| resid |  | 0.0480 / 0.0308 | 0.0273 / 0.0112 | 0.0276 / 0.0111 | +0.0000 |
| block32 |  |  |  |  |  |
| block128 |  |  |  |  |  |
| block256 |  |  |  |  |  |
| hadamard |  |  |  |  |  |
| kron |  |  |  |  |  |

### Qwen3-1.7B, MXFP4 W4A8: KL vs master, 16 windows; `MXFP8 acts / BF16 acts`; GPTQ budget ['1024x8192']

| transform | BF16 weights | RTN | GPTQ (deployed cal) | GPTQ (logged cal) | GPTQ deployed - resid |
|---|---|---|---|---|---|
| unrot |  | 0.2883 / 0.2610 | 0.2076 / 0.1939 | 0.1959 / 0.1825 | +0.0298 |
| resid |  | 0.5257 / 0.4930 | 0.1779 / 0.1579 | 0.1764 / 0.1559 | +0.0000 |
| block32 |  |  |  |  |  |
| block128 |  |  |  |  |  |
| block256 |  |  |  |  |  |
| hadamard |  |  |  |  |  |
| kron |  |  |  |  |  |
