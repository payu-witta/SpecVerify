from types import SimpleNamespace
import numpy as np
import pytest
import torch
from transformers import DynamicCache

from specverify.e2e import check_first_token_conditional_dist, check_greedy_parity, speculative_decode

try:
    import _specverify as sv
except ImportError:
    sv = None


class _TinyDeterministicLM(torch.nn.Module):
    def __init__(self, vocab_size=32):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.vocab_size = vocab_size

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        b, seq_len = input_ids.shape
        device = input_ids.device
        if past_key_values is None:
            past_key_values = DynamicCache()
        # store a dummy [b, 1, seq, 4] tensor per layer so DynamicCache.crop works cleanly
        dummy_k = torch.zeros((b, 1, seq_len, 4), device=device, dtype=torch.float16)
        dummy_v = torch.zeros((b, 1, seq_len, 4), device=device, dtype=torch.float16)
        past_key_values.update(dummy_k, dummy_v, layer_idx=0)
        total_len = past_key_values.get_seq_length()
        logits = torch.full((b, seq_len, self.vocab_size), -10.0, device=device, dtype=torch.float16)
        for s in range(seq_len):
            pos = total_len - seq_len + s
            tok_winner = (pos * 3 + 5) % self.vocab_size
            logits[:, s, tok_winner] = 5.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_e2e_greedy_parity_and_conditional_dist():
    device = torch.device("cuda:0")
    t_model = _TinyDeterministicLM(vocab_size=32).to(device)
    d_model = _TinyDeterministicLM(vocab_size=32).to(device)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)

    parity = check_greedy_parity(t_model, d_model, prompt, verifier="b2_hf", draft_len=4, max_new_tokens=12)
    assert parity["exact_match"], f"greedy mismatch: {parity}"

    spec_res = speculative_decode(t_model, d_model, prompt, verifier="b2_hf", draft_len=4, max_new_tokens=12, temperature=0.0)
    assert spec_res["past_t_len"] == spec_res["past_d_len"]

    rng = np.random.default_rng(99)
    t_1d = rng.normal(size=(4, 16)).astype(np.float32)
    d_1d = (t_1d[:3] + 0.5 * rng.normal(size=(3, 16))).astype(np.float32)
    res = check_first_token_conditional_dist(t_1d, d_1d, verifier="b2_hf", n_trials=50000, temperature=0.8, alpha=0.01, seed=4201)
    assert res["passed"], f"first-token conditional dist failed: {res}"

    if sv is not None:
        res_sv = check_first_token_conditional_dist(t_1d, d_1d, verifier="specverify", n_trials=50000, temperature=0.8, alpha=0.01, seed=4201)
        assert res_sv["passed"], f"specverify first-token conditional dist failed: {res_sv}"
