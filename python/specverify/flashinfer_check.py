import torch
import flashinfer.sampling as fi_sampling


def verify_flashinfer_from_probs(draft_probs, draft_tokens, uniform_samples, target_probs, deterministic=True):
    b, k = draft_tokens.shape
    acc_num = torch.zeros((b,), dtype=torch.int32, device=target_probs.device)
    emit_num = torch.zeros((b,), dtype=torch.int32, device=target_probs.device)
    out_ids, acc_num, emit_num = fi_sampling.chain_speculative_sampling(
        draft_probs,
        draft_tokens.to(torch.int32),
        uniform_samples,
        target_probs,
        maybe_output_accepted_token_num=acc_num,
        maybe_output_emitted_token_num=emit_num,
        deterministic=deterministic
    )
    n_acc = (out_ids != -1).sum(dim=-1).to(torch.int32) - 1
    next_tok = out_ids.gather(1, n_acc.long().unsqueeze(1)).squeeze(1).to(torch.int32)
    return n_acc, next_tok, out_ids, emit_num


def verify_flashinfer(target_logits, draft_logits, draft_tokens, temperature=1.0, generator=None, deterministic=True):
    b, k, _ = draft_logits.shape
    inv_t = 1.0 / float(temperature)
    target_probs = torch.softmax(target_logits.float() * inv_t, dim=-1)
    draft_probs = torch.softmax(draft_logits.float() * inv_t, dim=-1)
    uniform_samples = torch.rand((b, k + 1), device=target_logits.device, dtype=torch.float32, generator=generator)
    n_acc, next_tok, _, _ = verify_flashinfer_from_probs(draft_probs, draft_tokens, uniform_samples, target_probs, deterministic=deterministic)
    return n_acc, next_tok
