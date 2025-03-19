import argparse
import os
from pathlib import Path

from specverify.traces import capture_pair_traces, generate_w0_controls


def main():
    parser = argparse.ArgumentParser(description="Capture SpecVerify logit traces")
    parser.add_argument("--pair", choices=["qwen25", "smollm2"], required=True)
    parser.add_argument("--workloads", nargs="+", default=["W1", "W2", "W3", "W4", "W5"])
    parser.add_argument("--split", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--unlock-confirm", action="store_true")
    parser.add_argument("--num-contexts", type=int, default=16)
    parser.add_argument("--draft-len", type=int, default=8)
    parser.add_argument("--prefix-steps", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=4201)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    cache_root = os.environ.get("SPECVERIFY_CACHE_DIR", "./cache")
    parser.add_argument("--spec-bench-path", default=os.path.join(cache_root, "spec_bench", "question.jsonl"))
    parser.add_argument("--out-root", default=os.path.join(cache_root, "traces"))
    parser.add_argument("--include-w0", action="store_true")
    args = parser.parse_args()

    if args.split == "confirm" and not args.unlock_confirm:
        raise RuntimeError("confirm split is LOCKED, pass --unlock-confirm only after Research Lead freeze")

    if args.include_w0:
        generate_w0_controls(Path(args.out_root) / "control" / args.pair, pair_name=args.pair, draft_len=args.draft_len, num_contexts=args.num_contexts, dtype=args.dtype, seed=args.seed)

    saved = capture_pair_traces(
        pair_name=args.pair,
        workloads=args.workloads,
        split=args.split,
        jsonl_path=args.spec_bench_path,
        out_root=args.out_root,
        num_contexts=args.num_contexts,
        draft_len=args.draft_len,
        prefix_steps=args.prefix_steps,
        temperature=args.temperature,
        seed=args.seed,
        dtype=args.dtype
    )
    print("Saved trace bundles:", saved)


if __name__ == "__main__":
    main()
