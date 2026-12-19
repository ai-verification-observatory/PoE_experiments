# Harness self-test of the interleaved path (run_cell with two resident kernels), torch kernels only.
# From the repository root: PYTHONPATH=. POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/tests/harness_selftest.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import decode_harness as H
a = H.build(lambda s, f, d: H.TorchScaledMM(s, f, d, 4, 16), "torch_scaled_mm", "lowrank_kron", 0, "cuda", False)
b = H.build(lambda s, f, d: H.TorchFloor(s, f, d, "i64sum"), "torch_floor", "lowrank_kron", 0, "cuda", False)
for M in (1, 8): H.run_cell([a, b], M, "cuda")
H.log("pair selftest done")
