# AGENTS.md: PoE_experiments

Rules for people and coding agents working in this repository. `CLAUDE.md` imports this file.

## Project
Proof-of-Exhaustion (PoE): timed memory challenges on the declared, transformed and quantised weights of a served
model, and what they cost an honest prover and a cheater. `README.md` states the claim, setting, adversary, open
questions and decisions. Each study folder has a README with the question, the answer, tables, how to rerun, the files,
and "Differences from the measured code".

## Rules
1. **Numbers come from rows.** Every number in a README comes from a row file (`results/`, or a release asset) through
   a table script or notebook that prints it. Do not write a number that no script reproduces.
2. **Measured files are records.** Do not edit rows or logs of past runs. New runs write new rows with the job id, GPU
   model, library versions, `script_sha256` and the command; corrections go into the README's "Differences from the
   measured code", and retracted results stay, marked as retracted.
3. **No identifying data.** No host names, IP addresses, usernames, GPU UUIDs or serial numbers in committed files or
   release assets: use the labels of `README.md` ("Reading the rows"), and the placeholders of `common/paths.py`
   instead of absolute paths. No secrets, no personal data beyond GitHub handles.
4. **GPU work.** Only inside a scheduled job, one job per GPU. A new or changed kernel first runs under
   `compute-sanitizer` at reduced size before any full-speed run. After a GPU fault, stop and report; do not retry.
5. **Timing.** Measure under realistic load, with interleaved rounds; report medians with their spread, the number of
   rounds, the GPU model and power cap, and the job ids.
6. **Bounds.** A bound charges only unavoidable costs at peak hardware rates, but counts every byte moved and every
   operation; achieved rates of an implementation are measurements, not bounds.
7. **Language.** Say measured, timed, estimated or bound, and under which assumption. Never "secure" or "proves"
   without saying what and under which assumption. Numbers carry units, conditions and spread. Toys, simulations and
   emulations say so in the title.
8. **Scope.** Run the measurement that answers the question asked; propose extensions in one line. Open questions stay
   listed in `README.md` until measured.
9. **Licence.** Code Apache-2.0 (`LICENSE`); specifications, documentation, data, results and logs CC BY 4.0
   (`LICENSE-CC-BY-4.0.md`); third-party files keep theirs (`THIRD_PARTY.md`).

## Commands
```bash
pip install -r requirements.txt && export PYTHONPATH=$PWD          # from the repository root
python cheating/inspection/fold_audits/tables.py                     # CPU table scripts, from the shipped rows
python cheating/overhead/speed/tables.py
(cd honest_cost/quality_neuron_side && python ../../common/neuron_quality_tables.py Qwen3-8B)
(cd honest_cost/transform_overhead && python -m hidden_kernels.v1_tables)
python memory_challenges/committed_formats/kernels/tables.py
python memory_challenges/committed_formats/packed/tables.py
python memory_challenges/comparison/tables.py
python memory_challenges/serving/serving_tables.py
python common/neuron_quality.py selftest                             # CPU self-test of the neuron-side transforms
```
The analysis notebooks (`*/analysis.ipynb`, `honest_cost/quality_residual_rotation/*.ipynb`) rerun on a CPU from the
rows. GPU commands are in each study's README ("Running it").

## Layout
| Path | What |
|---|---|
| `honest_cost/` | what the transforms cost an honest prover: quality (residual rotation, neuron side) and kernel overhead |
| `cheating/` | what a cheater must store and compute (`overhead/`), whether a bypass shows (`detectability/`), inspection of committed weights (`inspection/`) |
| `memory_challenges/` | the declared table, committed formats, read physics, the red-team exercise, tile and lane-chain challenges, the comparison with other designs, the challenge during serving |
| `common/` | modules used by more than one study; `corpus/` the prompt text |

## Knowledge base
This project is part of the AI Verification Observatory; its knowledge base is
https://github.com/ai-verification-observatory/knowledge-base. Before starting, read its `index.md` and
`tracks/memory-exhaustion.md`. To report a result there, draft a finding from `templates/finding.md` and open a pull
request to the knowledge base, with the commit and command behind it, including what failed.
