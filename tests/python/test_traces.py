import os
from pathlib import Path
import numpy as np
import pytest

from specverify.schema import load_trace_bundle
from specverify.traces import (
    SPEC_BENCH_SHA256,
    WORKLOAD_CATEGORIES,
    generate_w0_controls,
    load_spec_bench_prompts,
    sha256_file,
    slice_trace_k
)

SPEC_BENCH_PATH = Path(os.environ.get("SPECVERIFY_SPEC_BENCH", "./cache/spec_bench/question.jsonl"))


@pytest.mark.skipif(not SPEC_BENCH_PATH.exists(), reason="Spec-Bench cache not present")
def test_spec_bench_disjoint_dev_confirm_splits():
    assert sha256_file(SPEC_BENCH_PATH) == SPEC_BENCH_SHA256
    for wl in WORKLOAD_CATEGORIES:
        dev = load_spec_bench_prompts(SPEC_BENCH_PATH, wl, "dev")
        conf = load_spec_bench_prompts(SPEC_BENCH_PATH, wl, "confirm")
        assert len(dev) == 40
        assert len(conf) == 40
        dev_ids = {r["question_id"] for r in dev}
        conf_ids = {r["question_id"] for r in conf}
        assert dev_ids.isdisjoint(conf_ids)


def test_w0_controls_and_slice_k(tmp_path):
    generate_w0_controls(tmp_path, pair_name="smollm2", draft_len=8, num_contexts=4, dtype="float16", seed=123)
    meta_id, t_id, d_id, tok_id = load_trace_bundle(tmp_path / "W0_identical", mmap_mode=None)
    assert meta_id["split"] == "control"
    assert t_id.shape == (4, 9, 49152)
    assert d_id.shape == (4, 8, 49152)
    assert tok_id.shape == (4, 8)
    assert np.array_equal(t_id[:, :8, :], d_id)

    t4, d4, tok4 = slice_trace_k(t_id, d_id, tok_id, 4)
    assert t4.shape == (4, 5, 49152)
    assert d4.shape == (4, 4, 49152)
    assert tok4.shape == (4, 4)
