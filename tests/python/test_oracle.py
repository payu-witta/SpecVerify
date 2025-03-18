import numpy as np
import pytest

from specverify.oracle import (
    closed_form_acceptance_rates,
    exact_joint_distribution,
    philox4x32_10,
    philox_gumbel_u23,
    philox_uniform24,
    sample_categorical_oracle,
    verify_oracle
)


def test_philox4x32_10_random123_kat():
    cases = [
        ((0x00000000, 0x00000000, 0x00000000, 0x00000000), (0x00000000, 0x00000000), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
        ((0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff), (0xffffffff, 0xffffffff), (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
        ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0), (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))
    ]
    for ctr, key, expected in cases:
        o0, o1, o2, o3 = philox4x32_10(ctr[0], ctr[1], ctr[2], ctr[3], key[0], key[1])
        assert (int(o0), int(o1), int(o2), int(o3)) == expected


def test_philox_uniform_domains():
    rows = np.arange(256, dtype=np.int64)
    u24 = philox_uniform24(seed=12345, global_row=rows, pos=0, step=1, purpose=1)
    assert np.all(u24 >= 0.0)
    assert np.all(u24 < 1.0)
    u23 = philox_gumbel_u23(seed=12345, global_row=rows[:16], pos=0, step=1, vocab_size=37)
    assert u23.shape == (16, 37)
    assert np.all(u23 > 0.0)
    assert np.all(u23 < 1.0)


def test_greedy_tie_breaking_and_verify():
    t = np.array([[[1.0, 2.0, 2.0, 0.0], [3.0, 3.0, 1.0, 0.0], [0.0, 0.0, 5.0, 5.0]]], dtype=np.float64)
    d = np.array([[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float64)
    draft_tok = np.array([[1, 0]], dtype=np.int32)
    acc, nxt = verify_oracle(t, d, draft_tok, temperature=0.0)
    assert acc[0] == 2
    assert nxt[0] == 2


def test_inf_logit_and_zero_u_edge_cases():
    t = np.array([
        [[-np.inf, 0.0, 1.0], [0.0, 1.0, 2.0]],
        [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]
    ], dtype=np.float64)
    d = np.array([
        [[-np.inf, 0.0, 1.0]],
        [[-np.inf, 0.0, 1.0]]
    ], dtype=np.float64)
    draft_tok = np.array([[0], [0]], dtype=np.int32)
    acc, nxt = verify_oracle(t, d, draft_tok, temperature=1.0, external_accept_u=np.array([[0.0], [0.99]]), external_resample_u=np.array([0.5, 0.5]))
    assert acc[0] == 0
    assert acc[1] == 1

    t2 = np.array([[[0.0, 10.0, 0.0], [1.0, 2.0, 3.0]]], dtype=np.float64)
    d2 = np.array([[[10.0, 0.0, 0.0]]], dtype=np.float64)
    acc2, _ = verify_oracle(t2, d2, np.array([[0]], dtype=np.int32), temperature=1.0, external_accept_u=np.array([[0.0]]), external_resample_u=np.array([0.5]))
    assert acc2[0] == 1


def test_identical_p_q_accepts_all():
    t = np.array([[[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]]], dtype=np.float64)
    d = t[:, :1, :].copy()
    acc, nxt = verify_oracle(t, d, np.array([[0]], dtype=np.int32), temperature=1.0, external_accept_u=np.array([[0.999999]]), external_resample_u=np.array([0.0]))
    assert acc[0] == 1
    assert 0 <= nxt[0] < 3


def test_exact_joint_and_closed_form():
    rng = np.random.default_rng(7)
    t = rng.normal(size=(4, 4, 6))
    d = rng.normal(size=(4, 3, 6))
    alpha, exp_acc = closed_form_acceptance_rates(t, d, temperature=0.8)
    assert alpha.shape == (4, 3)
    assert np.all((alpha >= 0.0) & (alpha <= 1.0))

    joint = exact_joint_distribution(t[0], d[0], temperature=0.8)
    assert joint.shape == (4, 6)
    assert np.isclose(np.sum(joint), 1.0, atol=1e-12)
    n_probs = np.sum(joint, axis=-1)
    expected_from_joint = np.sum(np.arange(4) * n_probs)
    assert np.isclose(expected_from_joint, exp_acc[0], atol=1e-12)


def test_sample_categorical_gumbel_and_row_indices():
    logits = np.array([[0.0, 1.0, 2.0, -np.inf], [2.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    toks_inv = sample_categorical_oracle(logits, temperature=1.0, seed=9, step=2, row_offset=10, row_indices=[1, 0], method="inverse_cdf")
    toks_gum = sample_categorical_oracle(logits, temperature=1.0, seed=9, step=2, row_offset=10, row_indices=[1, 0], method="gumbel_max")
    assert toks_inv.shape == (2,)
    assert toks_gum.shape == (2,)
    assert toks_gum[1] != 3
