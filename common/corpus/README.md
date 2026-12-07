# Prompt corpus

Four public-domain novels, used as prompt text wherever a study runs a model on real input: the decode step of
[`honest_cost/transform_overhead/`](../../honest_cost/transform_overhead/) (KV-cache prefill and FP8 calibration) and
the serving load of [`memory_challenges/serving/`](../../memory_challenges/serving/). Prompts are consecutive,
non-overlapping slices, so no two sequences share a prefix. Real prose keeps the model in distribution; random token
ids would time the same but can drive activations somewhere degenerate.

| File | Work | Author | Gutenberg ID |
|---|---|---|---|
| `les_miserables.txt` | Les Misérables | Victor Hugo | 135 |
| `war_and_peace.txt` | War and Peace | Leo Tolstoy | 2600 |
| `count_of_monte_cristo.txt` | The Count of Monte Cristo | Alexandre Dumas | 1184 |
| `moby_dick.txt` | Moby-Dick; or, The Whale | Herman Melville | 2701 |

About 10.5 MB, roughly 2.6 M tokens with the Qwen3 tokenizer. Retrieved 2026-08-20 from
`https://www.gutenberg.org/files/<ID>/<ID>-0.txt`. The measured runs used exactly these files: `SHA256SUMS`
(`sha256sum -c SHA256SUMS` in this folder).

**Provenance.** All four works are in the US public domain. Project Gutenberg's trademark licence attaches to its
header and footer, not to the works, so every Project Gutenberg reference was removed: the text between the
`*** START OF ... ***` and `*** END OF ... ***` markers was kept, and paragraphs naming Project Gutenberg
(transcriber's notes) were dropped.
