# Transforms

Function-preserving transforms of the weights, chosen by the verifier and folded in before quantisation: a residual
Haar rotation and a transform on the MLP's hidden (neuron) side. The studies here measure what the transforms cost an
honest prover in quality and kernel overhead, what a cheater who rebuilds the declared weights online must store and
compute (`cheater_overhead/`), and whether a verifier can tell the honest prover from a bypass that rotates the vectors
instead of the weights (`detectability/`). The commitment to the transformed and quantised weights is in
[`../commitment/`](../commitment/), the timed memory challenges on them in [`../challenges/`](../challenges/).

| Folder | Question |
|---|---|
| [`quality_residual_rotation/`](quality_residual_rotation/) | What does a dense Haar rotation of the residual stream cost in quality, when folded into the BF16 master and quantised once (FP8, INT4, FP4A8), or into a published quantised checkpoint? |
| [`quality_neuron_side/`](quality_neuron_side/) | What does an extra transform on the MLP's hidden side cost (KL and benchmarks)? |
| [`transform_overhead/`](transform_overhead/) | What do hidden-side transforms cost the honest prover per MLP and per decode step (kernels)? |
| [`cheater_overhead/storage/`](cheater_overhead/storage/) | How many bits per weight of corrections must a cheater store who rebuilds the declared weights online? |
| [`cheater_overhead/speed/`](cheater_overhead/speed/) | Can such a cheater, rebuilding the declared weights and corrections inside every decode step, keep up with honest FP8 decode? (inference red team) |
| [`detectability/`](detectability/) | Can a verifier tell the honest prover from a bypass that rotates the vectors instead of the weights? |
