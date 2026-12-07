# Memory challenges

A timed memory challenge checks that the declared, rotated weights are resident in HBM: the verifier sends a fresh key,
the key selects bytes of the committed weight table, and the prover must return a keyed hash of exactly those bytes
within the honest time plus a margin. A cheater that freed memory must fetch, decompress or rebuild the challenged
bytes inside the deadline. What such a rebuild costs the cheater is measured in [`../cheating/`](../cheating/)
(storage and speed of the correction diff, inspection); what the transforms that make rebuilding expensive cost the
honest prover is in [`../honest_cost/transform_overhead/`](../honest_cost/transform_overhead/). Reading order:

1. **What is challenged.** [`declared_table/`](declared_table/): the reference pipeline (commit, transform, quantise,
   mask) and the generator of the declared table that every challenge here reads.
   [`committed_formats/`](committed_formats/): committed formats that leave a cheater nothing to repack (packed E4M3
   for prefill, an 8-bit codebook for decode).
2. **How fast an honest H100 reads.** [`read_physics/`](read_physics/): sparse and bulk read speed on real weights,
   keyed BLAKE3 at read speed, near-ridge tensor-core responses, and how the read rate depends on the volume per
   launch and the concurrency within a launch.
3. **Designs from red-blue iteration.** [`redteam/`](redteam/): the attacker/defender exercise (rules, the theory of
   what a cheater must pay, the best designs and the bounds against the best measured attacks).
   [`tile_challenge/`](tile_challenge/): its designs as code (T2 and T3: honest kernels, the CPU reference of the
   digest, honest timings).
4. **A design optimised for cache hardness.** [`lane_chain/`](lane_chain/): independent warp lanes, each a chain of
   data-dependent reads with a tensor-core op per round and no global barrier; cache-hard lanes; the final design
   (one keyed row over the FP32 outputs, 600 rounds, recomputed bit for bit on a second GPU), so far specified and
   measured for finite-E4M3 tables only.
5. **Against other designs.** [`comparison/`](comparison/): two external memory-challenge designs, ported and timed
   like for like on the same H100 against their read-only time.
6. **In deployment.** [`serving/`](serving/): the lane-chained challenge during busy vLLM serving: how fast inference
   pauses, response times by serving phase, host and network paths, and an interruptible DeepGEMM.

Both challenge families are kept on purpose: the tile designs came out of the iterative red-blue exercise, the
lane chain out of optimising for a different target (cache hardness).
