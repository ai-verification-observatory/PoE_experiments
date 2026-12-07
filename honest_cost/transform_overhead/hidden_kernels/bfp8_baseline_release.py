# The bfp8_baseline variants the benches time as baselines (README.md). A variant is listed only after it passed a
# small-M --check-only run and a full bench; listed variants are frozen (their rK.py / kK.cu files are never edited).
#   k1:        released 08:46, check job 3593 (M = 1, 3, 37, 300), full bench job 3594 (tag k1_full), ALL CHECKS PASSED
#   k3_t128v8: released 09:12, bring-up job 3604, full bench job 3613 (tag k3_rel), ALL CHECKS PASSED (faster than k1
#              at 32B M = 16 / 64)
#   k4_c0, k4_c2, k4_c4: released 13:24 UTC (2026-11-04), sanitized bring-up job 3684 (hash 4728bbb20139), full benches
#              jobs 3692 (8B) / 3693 (32B), tag k4_rel, ALL CHECKS PASSED (k4_c0: 32B M = 16 / 64 -0.03 / -0.12 us vs the
#              released set; k4_c2: 8B M = 8 / 16 = base_tri, the best there; k4_c4: 8B M = 256 -0.04 us). From now on
#              bfp8_baseline_k4.cu / _r4.py are frozen too.
#   k8_c0, k8_c2, k8_c3: released 13:34 UTC, sanitized bring-up job 3708 (hash ca44f84fa569), full benches jobs 3717 (8B)
#              / 3718 (32B), tag k8_rel, ALL CHECKS PASSED (k8_c2: 8B M = 64 / 256 -0.05 / -0.08 us, 32B M = 256 -0.17;
#              k8_c3: 32B M = 256 -0.23, 8B M = 16 -0.02; k8_c0: 32B M = 64 -0.05). bfp8_baseline_k8.cu / _r8.py frozen.
#   k9_c0, k9_c1: released 13:38 UTC, sanitized bring-up job 3724 (hash of the k9 install), full benches jobs 3731 (8B)
#              / 3732 (32B), tag k9_rel, ALL CHECKS PASSED (k9_c0: 8B M = 64 / 256 -0.03 / -0.06 us, 32B M = 256 -0.05;
#              k9_c1: M = 8 -0.02 both models, 32B M = 16 -0.02). bfp8_baseline_k9.cu / _r9.py frozen.
#   k10_c0, k10_c2, k10_c3: released 13:42 UTC, sanitized bring-up job 3741 (hash of the k10 install), full benches jobs
#              3751 (8B) / 3752 (32B), tag k10_rel, ALL CHECKS PASSED (k10_c0: M = 1 -0.02 us both models; k10_c2: 8B
#              M = 64 / 256 -0.02 / -0.04; k10_c3: M = 8 -0.02 / -0.03). bfp8_baseline_k10.cu / _r10.py frozen.
RELEASED = ["k1", "k3_t128v8", "k4_c0", "k4_c2", "k4_c4", "k8_c0", "k8_c2", "k8_c3", "k9_c0", "k9_c1",
            "k10_c0", "k10_c2", "k10_c3"]
