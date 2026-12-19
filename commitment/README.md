# Commitment

What the prover commits to, and the checks on it. The prover commits its original tensors; public programs inspect
them for cheap structure before the transform is drawn; the transformed and quantised weights are then committed as the
declared table, which the memory challenges read. The studies here hold the reference
pipeline and generator of the declared table, the committed formats that leave a cheater nothing to repack, and the
inspection of committed weights. The transforms are in [`../transforms/`](../transforms/), the timed memory challenges
in [`../challenges/`](../challenges/).

| Folder | Question |
|---|---|
| [`declared_table/`](declared_table/) | The reference pipeline (commit, transform, quantise, mask) and the generator of the declared table |
| [`committed_formats/`](committed_formats/) | Committed formats that leave a cheater nothing to repack: packed E4M3 for prefill, an 8-bit codebook for decode |
| [`inspection/`](inspection/) | Inspection v3: rejecting committed weights with cheap structure; blind audits of folded compact forms (toy) |
