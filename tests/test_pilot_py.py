import sys
import torch
import _specverify as sv


def run_check(dtype_torch, dtype_sv):
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)

    gpu_variants = [
        sv.KernelVariant.FusedOneLaunchBlockPerRow,
        sv.KernelVariant.FusedTwoLaunchBlockPerRow,
        sv.KernelVariant.FusedTwoLaunchBlockPerPos,
        sv.KernelVariant.FusedOneLaunchBlockPerPos,
        sv.KernelVariant.UnfusedGpu,
        sv.KernelVariant.FusedSharedMemReduce,
        sv.KernelVariant.FusedGumbelMax
    ]
    if dtype_sv == sv.DType.F32:
        gpu_variants.append(sv.KernelVariant.NaivePilot)

    b, k, v = 4, 3, 67
    with torch.cuda.stream(stream):
        target = torch.zeros((b, k + 1, v), dtype=dtype_torch, device=device)
        draft = torch.zeros((b, k, v), dtype=dtype_torch, device=device)
        target[:, :, 5] = 4.0
        draft_tokens = torch.full((b, k), 5, dtype=torch.int32, device=device)
        accepted = torch.empty((b,), dtype=torch.int32, device=device)
        next_tok = torch.empty((b,), dtype=torch.int32, device=device)
        s_ptr = torch.cuda.current_stream(device).cuda_stream

        for var in gpu_variants:
            ws_bytes = sv.verify_workspace_bytes(b, b, k, v, dtype_sv, var, 256)
            ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device) if ws_bytes > 0 else None
            st = sv.verify(
                target.data_ptr(),
                draft.data_ptr(),
                draft_tokens.data_ptr(),
                accepted.data_ptr(),
                next_tok.data_ptr(),
                num_contexts=b,
                batch_size=b,
                draft_len=k,
                vocab_size=v,
                dtype=dtype_sv,
                temperature=1.0,
                seed=42,
                variant=var,
                workspace_ptr=ws.data_ptr() if ws is not None else 0,
                workspace_size=ws_bytes,
                stream_ptr=s_ptr
            )
            assert st == sv.Status.Ok, f"{var} failed: {sv.status_string(st)}"

        sampled = torch.empty((b, 1), dtype=torch.int32, device=device)
        st_s = sv.sample_categorical(
            target[:, 0, :].contiguous().data_ptr(),
            sampled.data_ptr(),
            num_contexts=b,
            batch_size=b,
            num_positions=1,
            vocab_size=v,
            dtype=dtype_sv,
            temperature=1.0,
            seed=42,
            stream_ptr=s_ptr
        )
        assert st_s == sv.Status.Ok, f"sample_categorical failed: {sv.status_string(st_s)}"

    sv.cuda_sync_stream(stream.cuda_stream)
    assert torch.all((accepted >= 0) & (accepted <= k)).item()
    assert torch.all((next_tok >= 0) & (next_tok < v)).item()
    assert torch.all((sampled >= 0) & (sampled < v)).item()


def main():
    assert torch.cuda.is_available(), "CUDA not available in PyTorch"
    for dt_t, dt_s in [
        (torch.float32, sv.DType.F32),
        (torch.float16, sv.DType.F16),
        (torch.bfloat16, sv.DType.BF16)
    ]:
        run_check(dt_t, dt_s)
    print("Python PyTorch CUDA stream parity check PASSED for F32, F16, BF16 across all variants")


if __name__ == "__main__":
    sys.exit(main() or 0)
