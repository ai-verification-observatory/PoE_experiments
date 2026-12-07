"""Machine-specific locations. Each one is a placeholder: an environment variable that you set, with no default.

Code that needs a location calls one of the functions below; if the variable is unset, it stops with a message that
names the variable. The READMEs write these placeholders as <POE_MODEL_CACHE> and so on.

  POE_MODEL_CACHE   the Hugging Face hub cache that holds the model snapshots, e.g. ~/.cache/huggingface/hub
                    (only for code that reads safetensors files directly; transformers itself uses HF_HOME as usual)
  POE_DECLARED_DIR  root of the declared tables: memory_challenges/declared_table writes <kind>/ and <kind>_v1/ below it
                    (about 47 GB per table, plus about 17 GB for each _v1 variant)
  POE_SCRATCH       a local disk for large intermediate outputs: quantised checkpoints, export streams, kernel builds
  POE_ASSETS        the unpacked release assets (raw records that are not in git), one folder per study
  CUTLASS_DIR       a CUTLASS 4.8.1 checkout (headers only), for the block-FP8 GEMM
  POE_VLLM_VENV     the root of a Python 3.12 venv with vllm==0.34.0 (torch 2.14.0+cu130), for memory_challenges/serving
  VARENA_SRC        a clone of github.com/sg-ai-safety-hub/verification-arena at 9dfbc91 (comparison reference check)
  AMODO_SRC         a clone of github.com/Amodo-Design/Memory-Accounting at c2c06a2 (comparison reference check)
Some studies read their placeholders with a local helper that fails the same way (named in their READMEs).
"""
import glob
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VARS = {
    "POE_MODEL_CACHE": "the Hugging Face hub cache with the model snapshots (e.g. ~/.cache/huggingface/hub)",
    "POE_DECLARED_DIR": "the root folder of the declared tables (written by memory_challenges/declared_table)",
    "POE_SCRATCH": "a local disk for large intermediate outputs",
    "POE_ASSETS": "the folder where the release assets are unpacked",
    "CUTLASS_DIR": "a CUTLASS 4.8.1 checkout",
    "POE_VLLM_VENV": "the root of a Python 3.12 venv with vllm==0.34.0",
    "VARENA_SRC": "a clone of github.com/sg-ai-safety-hub/verification-arena at commit 9dfbc91",
    "AMODO_SRC": "a clone of github.com/Amodo-Design/Memory-Accounting at commit c2c06a2",
}


class PlaceholderUnset(RuntimeError):
    pass


def get(name):
    value = os.environ.get(name)
    if not value:
        raise PlaceholderUnset(f"{name} is not set. It must point to {VARS[name]}; see 'Placeholders' in README.md.")
    return value


def model_cache():
    return get("POE_MODEL_CACHE")


def snapshot(repo_id):
    """The local snapshot folder of a Hugging Face model, e.g. snapshot("Qwen/Qwen3-32B")."""
    pattern = os.path.join(model_cache(), "models--" + repo_id.replace("/", "--"), "snapshots", "*")
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no snapshot of {repo_id} under POE_MODEL_CACHE ({pattern}); download it first, e.g. "
                                f"huggingface-cli download {repo_id}")
    return hits[0]


def declared_dir(*parts):
    return os.path.join(get("POE_DECLARED_DIR"), *parts)


def scratch(*parts):
    return os.path.join(get("POE_SCRATCH"), *parts)


def assets(*parts):
    return os.path.join(get("POE_ASSETS"), *parts)


def cutlass_dir():
    return get("CUTLASS_DIR")
