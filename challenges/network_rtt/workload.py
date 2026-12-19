"""Offline Qwen3 inference, loaded only for the GPU experiments."""

import hashlib
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

CLOCK = time.monotonic_ns


def snapshot():
    root = Path(os.environ["POE_MODEL_CACHE"]) / "models--Qwen--Qwen3-4B" / "snapshots"
    candidates = [p for p in root.iterdir() if (p / "config.json").is_file()]
    version = os.getenv("POE_MODEL_REVISION")
    if version:
        candidates = [p for p in candidates if p.name == version]
    if len(candidates) != 1:
        raise ValueError("Select one cached Qwen3-4B snapshot with POE_MODEL_REVISION")
    return candidates[0]


class Workload:
    """One CUDA graph for a fresh prefill and one for a single greedy decode step."""

    def __init__(self, a):
        model_path = snapshot()
        self.stream = torch.cuda.current_stream()
        self.a = a
        print("Loading offline Qwen3-4B BF16", flush=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            .eval()
            .to("cuda")
        )
        self.cache = StaticCache(self.model.config, max_cache_len=a.prefix + a.steps)
        # Repeated, synthetic English prompts. Use the same fixed shapes for all configurations.
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        history = (
            "The lab compares four ways to send updates between computers. "
            "It records an elapsed time for every message and reports the median and the slowest reply. "
            "In each trial the sender pauses for a different length of time. "
        )
        tasks = [
            "explain why the median may hide long delays",
            "describe the experiment for a reader new to computers",
            "explain how to draw a chart of reply times",
            "list three variables the lab should keep constant",
        ]
        prompts = []
        for i in range(a.batch):
            text = (
                history * (a.prefix // 10 + 2)
                + f"\nQuestion {i + 1}: Please {tasks[i % len(tasks)]}.\nAnswer:"
            )
            prompts.append(tokenizer.encode(text, add_special_tokens=False)[-a.prefix :])
        self.prompt = torch.tensor(prompts, dtype=torch.long, device="cuda")
        self.token = torch.empty((a.batch, 1), dtype=torch.long, device="cuda")
        self.history = torch.empty((a.batch, a.steps + 1), dtype=torch.long, device="cuda")
        self.k = torch.arange(a.prefix + a.steps, device="cuda")
        self.prefix_mask = (self.k[None, :] <= self.k[: a.prefix, None])[None, None, :, :]
        self.event0, self.event1, self.event2 = (
            torch.cuda.Event(enable_timing=True) for _ in range(3)
        )
        self.blocking_end = getattr(a, "blocking_end", False)
        if self.blocking_end:
            self.event2 = torch.cuda.Event(enable_timing=True, blocking=True)
        print("Preparing graph replay", flush=True)
        self.prefill()
        self.decode()
        self.prefill()
        for _ in range(a.steps):
            self.decode()
        eager = self.history.cpu().clone()

        self.prefill()
        for _ in range(a.steps):
            self.decode()
        assert torch.equal(self.history.cpu(), eager), "eager runs differ"
        self.stream.synchronize()
        self.pg, self.dg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.pg, stream=self.stream):
            self.prefill()
        self.pg.replay()
        self.stream.synchronize()
        with torch.cuda.graph(self.dg, stream=self.stream):
            self.decode()
        for _ in range(3):
            self.cycle()
            assert self.cache.get_seq_length().item() == a.prefix + a.steps
            assert torch.equal(self.history.cpu(), eager), (
                "graph and eager greedy generation differ"
            )
        self.eager = eager
        self.greedy_hash = hashlib.sha256(eager.numpy().tobytes()).hexdigest()
        print("All greedy positions agreed with eager execution.", flush=True)

    def forward(self, token_ids, mask):
        outputs = self.model(
            input_ids=token_ids,
            attention_mask={"full_attention": mask},
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self.token.copy_(outputs.logits.argmax(-1))

    def prefill(self):
        self.cache.reset()
        self.forward(self.prompt, self.prefix_mask)
        self.history[:, :1].copy_(self.token)

    def decode(self):
        position = self.cache.get_seq_length()
        mask = (self.k <= position)[None, None, None, :]
        self.forward(self.token, mask)
        # The in-place update has advanced the position once.
        self.history.index_copy_(1, position - self.a.prefix, self.token)

    def cycle(self):
        t0 = CLOCK()
        self.event0.record(self.stream)
        self.pg.replay()
        self.event1.record(self.stream)
        for _ in range(self.a.steps):
            self.dg.replay()
        self.event2.record(self.stream)
        if self.blocking_end:
            self.event2.synchronize()
        # The responder uses another stream, which may contain a persistent kernel.
        self.stream.synchronize()
        t1 = CLOCK()
        return (
            t0,
            t1,
            self.event0.elapsed_time(self.event1),
            self.event1.elapsed_time(self.event2),
        )

    def check(self):
        assert self.cache.get_seq_length().item() == self.a.prefix + self.a.steps
        assert torch.equal(self.history.cpu(), self.eager), "greedy tokens differ after trial"
