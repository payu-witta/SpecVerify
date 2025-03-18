import numpy as np
import pytest
import torch

from specverify.baselines import verify_b1_sequential, verify_b2_hf, verify_b2_vllm
from specverify.flashinfer_check import verify_flashinfer, verify_flashinfer_from_probs
from specverify.oracle import PURPOSE_DRAFT_SAMPLE, sample_categorical_oracle, verify_oracle
from specverify.stats import evaluate_ta_joint, holm_bonferroni


def _make_dev_ta_logits(seed=101, k=3, v=8):
    rng = np.random.default_rng(seed)
    t = rng.normal(loc=0.0, scale=1.5, size=(k + 1, v)).astype(np.float32)
    d = (t[:k] + rng.normal(loc=0.0, scale=0.8, size=(k, v))).astype(np.float32)
    return t, d


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_baselines_greedy_and_w0_controls():
    device = torch.device("cuda:0")
    t_np, d_np = _make_dev_ta_logits(seed=55, k=4, v=16)
    b = 32
    t_gpu = torch.from_numpy(np.broadcast_to(t_np[None, :, :], (b, 5, 16)).copy()).to(device)
    d_gpu = torch.from_numpy(np.broadcast_to(d_np[None, :, :], (b, 4, 16)).copy()).to(device)
    draft_tok = torch.randint(0, 16, (b, 4), dtype=torch.int32, device=device)

    acc_o, nxt_o = verify_oracle(t_gpu.cpu().numpy(), d_gpu.cpu().numpy(), draft_tok.cpu().numpy(), temperature=0.0)
    for fn in (verify_b1_sequential, verify_b2_hf, verify_b2_vllm):
        acc, nxt = fn(t_gpu, d_gpu, draft_tok, temperature=0.0)
        assert np.array_equal(acc.cpu().numpy(), acc_o)
        assert np.array_equal(nxt.cpu().numpy(), nxt_o)

    # W0 identical draft control: 100% accept
    t_id = torch.randn((b, 5, 16), device=device)
    d_id = t_id[:, :4, :].clone()
    tok_id = torch.multinomial(torch.softmax(d_id.view(-1, 16), dim=-1), 1).view(b, 4).to(torch.int32)
    for fn in (verify_b1_sequential, verify_b2_hf, verify_b2_vllm, verify_flashinfer):
        acc, nxt = fn(t_id, d_id, tok_id, temperature=1.0)
        assert torch.all(acc == 4).item()
        assert torch.all((nxt >= 0) & (nxt < 16)).item()

    # W0 disjoint support control: 0% accept
    t_dis = torch.full((b, 5, 16), -1e9, device=device)
    t_dis[:, :, :8] = 0.0
    d_dis = torch.full((b, 4, 16), -1e9, device=device)
    d_dis[:, :, 8:] = 0.0
    tok_dis = torch.randint(8, 16, (b, 4), dtype=torch.int32, device=device)
    for fn in (verify_b1_sequential, verify_b2_hf, verify_b2_vllm, verify_flashinfer):
        acc, nxt = fn(t_dis, d_dis, tok_dis, temperature=1.0)
        assert torch.all(acc == 0).item()
        assert torch.all((nxt >= 0) & (nxt < 8)).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_baselines_and_flashinfer_ta_distribution():
    device = torch.device("cuda:0")
    n_trials = 100000
    k, v = 3, 8
    temp = 0.7
    t_1d, d_1d = _make_dev_ta_logits(seed=101, k=k, v=v)

    t_batch_np = np.broadcast_to(t_1d[None, :, :], (n_trials, k + 1, v))
    d_batch_np = np.broadcast_to(d_1d[None, :, :], (n_trials, k, v))
    draft_np = sample_categorical_oracle(d_batch_np, temperature=temp, seed=2025, step=0, purpose=PURPOSE_DRAFT_SAMPLE)

    t_gpu = torch.from_numpy(t_batch_np.copy()).to(device)
    d_gpu = torch.from_numpy(d_batch_np.copy()).to(device)
    draft_gpu = torch.from_numpy(draft_np).to(device)

    gen = torch.Generator(device=device).manual_seed(777)
    methods = [
        ("b1_seq", lambda: verify_b1_sequential(t_gpu, d_gpu, draft_gpu, temperature=temp, generator=gen)),
        ("b2_hf", lambda: verify_b2_hf(t_gpu, d_gpu, draft_gpu, temperature=temp, generator=gen)),
        ("b2_vllm_exact", lambda: verify_b2_vllm(t_gpu, d_gpu, draft_gpu, temperature=temp, generator=gen, tiny_clamp=False)),
        ("b2_vllm_tiny", lambda: verify_b2_vllm(t_gpu, d_gpu, draft_gpu, temperature=temp, generator=gen, tiny_clamp=True)),
        ("flashinfer", lambda: verify_flashinfer(t_gpu, d_gpu, draft_gpu, temperature=temp, generator=gen))
    ]

    pvals = []
    for name, fn in methods:
        acc, nxt = fn()
        res = evaluate_ta_joint(acc.cpu().numpy(), nxt.cpu().numpy(), t_1d, d_1d, temperature=temp, alpha=0.01, seed=1)
        pvals.append(res["chi2"]["p_value"])
        assert res["acceptance"]["in_ci"], f"{name} acceptance out of CI: {res['acceptance']}"

    _, rejected = holm_bonferroni(pvals, alpha=0.01)
    assert not np.any(rejected), f"unexpected rejection: {list(zip([m[0] for m in methods], pvals))}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flashinfer_zero_residual_edge_case():
    device = torch.device("cuda:0")
    b, k, v = 8, 2, 16
    probs = torch.zeros((b, k + 1, v), dtype=torch.float32, device=device)
    probs[:, :, 0] = 1.0
    draft_probs = probs[:, :k, :].clone()
    draft_tokens = torch.zeros((b, k), dtype=torch.int32, device=device)
    # u = 1.0 forces rejection even when p == q, exposing FlashInfer's V - 1 fallback
    u = torch.ones((b, k + 1), dtype=torch.float32, device=device)
    acc, nxt, _, _ = verify_flashinfer_from_probs(draft_probs, draft_tokens, u, probs)
    assert torch.all(acc == 0).item()
    assert torch.all(nxt == v - 1).item()
