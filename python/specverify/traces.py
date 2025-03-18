import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from specverify.schema import load_trace_bundle, save_trace_bundle

SPEC_BENCH_DATASET_ID = "hemingkx/Spec-Bench"
SPEC_BENCH_REVISION = "6d56ad244a33674f6138b35a38fe3706166104a9"
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"

MT_BENCH_SUBCATEGORIES = (
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities"
)

WORKLOAD_CATEGORIES = {
    "W1": "mt_bench",
    "W2": "summarization",
    "W3": "translation",
    "W4": "qa",
    "W5": "math_reasoning"
}

MODEL_PAIRS = {
    "qwen25": {
        "vocab_size": 151936,
        "draft_model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "draft_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "target_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "target_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    },
    "smollm2": {
        "vocab_size": 49152,
        "draft_model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "draft_revision": "e2c3f7557efbdec707ae3a336371d169783f1da1",
        "target_model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "target_revision": "4db41b7c29f5e1f883ab90b5129c21519ccb526e"
    }
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_head_commit(repo_root=None):
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def load_spec_bench_prompts(jsonl_path, workload, split, limit=None, verify_hash=True):
    if split not in ("dev", "confirm"):
        raise ValueError(f"split must be 'dev' or 'confirm', got {split}")
    if workload not in WORKLOAD_CATEGORIES:
        raise ValueError(f"unknown workload {workload}")

    p = Path(jsonl_path)
    if verify_hash:
        digest = sha256_file(p)
        if digest != SPEC_BENCH_SHA256:
            raise ValueError(f"Spec-Bench sha256 mismatch: {digest} != {SPEC_BENCH_SHA256}")

    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = []

    if workload == "W1":
        for sub in MT_BENCH_SUBCATEGORIES:
            sub_rows = [r for r in rows if r["category"] == sub]
            sliced = sub_rows[:5] if split == "dev" else sub_rows[5:10]
            items.extend(sliced)
    else:
        cat = WORKLOAD_CATEGORIES[workload]
        cat_rows = [r for r in rows if r["category"] == cat]
        items = cat_rows[:40] if split == "dev" else cat_rows[40:80]

    if limit is not None:
        items = items[:int(limit)]

    return [
        {"question_id": r["question_id"], "category": r["category"], "prompt": r["turns"][0]}
        for r in items
    ]


def slice_trace_k(target_logits, draft_logits, draft_tokens, k):
    return target_logits[:, :k + 1, :], draft_logits[:, :k, :], draft_tokens[:, :k]


def _make_meta(workload, split, pair_name, vocab_size, draft_len, num_contexts, dtype_str, temperature, seed, dataset_id, dataset_rev):
    pair = MODEL_PAIRS[pair_name]
    return {
        "schema_version": 1,
        "workload": workload,
        "split": split,
        "model_pair": pair_name,
        "draft_model_id": pair["draft_model_id"],
        "draft_revision": pair["draft_revision"],
        "target_model_id": pair["target_model_id"],
        "target_revision": pair["target_revision"],
        "dataset_id": dataset_id,
        "dataset_revision": dataset_rev,
        "vocab_size": int(vocab_size),
        "draft_len": int(draft_len),
        "num_contexts": int(num_contexts),
        "dtype": dtype_str,
        "temperature": float(temperature),
        "seed": int(seed),
        "actual_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_head_commit()
    }


def generate_w0_controls(out_root, pair_name="smollm2", draft_len=8, num_contexts=16, dtype="float16", seed=4200):
    rng = np.random.default_rng(seed)
    v = MODEL_PAIRS[pair_name]["vocab_size"]
    np_dtype = np.float16 if dtype == "float16" else np.float32
    out_base = Path(out_root)

    # identical draft control
    t_id = rng.normal(loc=0.0, scale=2.0, size=(num_contexts, draft_len + 1, v)).astype(np_dtype)
    d_id = t_id[:, :draft_len, :].copy()
    probs_id = np.exp(d_id.astype(np.float64) - np.max(d_id.astype(np.float64), axis=-1, keepdims=True))
    probs_id /= np.sum(probs_id, axis=-1, keepdims=True)
    tok_id = np.empty((num_contexts, draft_len), dtype=np.int32)
    for c in range(num_contexts):
        for pos in range(draft_len):
            tok_id[c, pos] = int(rng.choice(v, p=probs_id[c, pos]))
    meta_id = _make_meta("W0_identical", "control", pair_name, v, draft_len, num_contexts, dtype, 1.0, seed, "synthetic_w0", "v1")
    save_trace_bundle(out_base / "W0_identical", meta_id, t_id, d_id, tok_id)

    # disjoint support control
    half = v // 2
    t_dis = np.full((num_contexts, draft_len + 1, v), -np.inf, dtype=np_dtype)
    t_dis[:, :, :half] = rng.normal(loc=0.0, scale=1.5, size=(num_contexts, draft_len + 1, half)).astype(np_dtype)
    d_dis = np.full((num_contexts, draft_len, v), -np.inf, dtype=np_dtype)
    d_dis[:, :, half:] = rng.normal(loc=0.0, scale=1.5, size=(num_contexts, draft_len, v - half)).astype(np_dtype)
    tok_dis = rng.integers(half, v, size=(num_contexts, draft_len), dtype=np.int32)
    meta_dis = _make_meta("W0_disjoint", "control", pair_name, v, draft_len, num_contexts, dtype, 1.0, seed + 1, "synthetic_w0", "v1")
    save_trace_bundle(out_base / "W0_disjoint", meta_dis, t_dis, d_dis, tok_dis)


def _format_prompt(tokenizer, prompt_text):
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True
        )
    return prompt_text


@torch.no_grad()
def capture_pair_traces(pair_name, workloads, split, jsonl_path, out_root, num_contexts=16, draft_len=8, prefix_steps=16, temperature=0.7, seed=4201, dtype="float16", device="cuda:0"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pair = MODEL_PAIRS[pair_name]
    v = pair["vocab_size"]
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    np_dtype = np.float16 if dtype == "float16" else np.float32

    tok_d = AutoTokenizer.from_pretrained(pair["draft_model_id"], revision=pair["draft_revision"])
    tok_t = AutoTokenizer.from_pretrained(pair["target_model_id"], revision=pair["target_revision"])
    model_d = AutoModelForCausalLM.from_pretrained(pair["draft_model_id"], revision=pair["draft_revision"], torch_dtype=torch_dtype).to(device).eval()
    model_t = AutoModelForCausalLM.from_pretrained(pair["target_model_id"], revision=pair["target_revision"], torch_dtype=torch_dtype).to(device).eval()

    gen = torch.Generator(device=device).manual_seed(seed)
    saved_paths = []

    for wi, wl in enumerate(workloads):
        prompts = load_spec_bench_prompts(jsonl_path, wl, split, limit=num_contexts)
        n_ctx = len(prompts)
        t_logits_all = np.empty((n_ctx, draft_len + 1, v), dtype=np_dtype)
        d_logits_all = np.empty((n_ctx, draft_len, v), dtype=np_dtype)
        d_tokens_all = np.empty((n_ctx, draft_len), dtype=np.int32)

        for ci, item in enumerate(prompts):
            text = _format_prompt(tok_t, item["prompt"])
            ids = tok_t(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(device)
            if prefix_steps > 0:
                prefix_out = model_t.generate(ids, max_new_tokens=prefix_steps, do_sample=False, pad_token_id=tok_t.eos_token_id)
                ctx_ids = prefix_out
            else:
                ctx_ids = ids

            # draft K tokens autoregressively
            d_in = ctx_ids
            d_past = None
            draft_seq = []
            for pos in range(draft_len):
                out_d = model_d(input_ids=d_in if d_past is None else d_in[:, -1:], past_key_values=d_past, use_cache=True)
                d_past = out_d.past_key_values
                logits_pos = out_d.logits[0, -1, :v]
                d_logits_all[ci, pos] = logits_pos.cpu().numpy().astype(np_dtype)
                if temperature > 0.0:
                    probs = torch.softmax(logits_pos.float() / float(temperature), dim=-1)
                    nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                else:
                    nxt = int(torch.argmax(logits_pos).item())
                d_tokens_all[ci, pos] = nxt
                draft_seq.append(nxt)
                d_in = torch.tensor([[nxt]], dtype=torch.long, device=device)

            # target forward over prefix + K draft tokens in one pass
            full_ids = torch.cat([ctx_ids, torch.tensor([draft_seq], dtype=torch.long, device=device)], dim=1)
            out_t = model_t(input_ids=full_ids, use_cache=False)
            # logits at indices [ctx_len - 1 .. ctx_len + K - 1] correspond to positions 0..K
            start_idx = ctx_ids.shape[1] - 1
            t_slice = out_t.logits[0, start_idx:start_idx + draft_len + 1, :v]
            t_logits_all[ci] = t_slice.cpu().numpy().astype(np_dtype)

        meta = _make_meta(
            wl, split, pair_name, v, draft_len, n_ctx, dtype, temperature,
            seed + wi, SPEC_BENCH_DATASET_ID, SPEC_BENCH_REVISION
        )
        out_dir = Path(out_root) / split / pair_name / wl
        save_trace_bundle(out_dir, meta, t_logits_all, d_logits_all, d_tokens_all)
        saved_paths.append(str(out_dir))

    del model_d, model_t
    torch.cuda.empty_cache()
    return saved_paths
