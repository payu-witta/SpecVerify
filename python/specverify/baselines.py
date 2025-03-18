import torch


def _greedy_verify(target_logits, draft_tokens):
    t_argmax = torch.argmax(target_logits, dim=-1)
    matches = draft_tokens.long() == t_argmax[:, :-1]
    n_acc = torch.cumprod(matches.to(torch.int32), dim=-1).sum(dim=-1)
    next_tok = t_argmax.gather(1, n_acc.long().unsqueeze(1)).squeeze(1).to(torch.int32)
    return n_acc, next_tok


def _prepare_probs(target_logits, draft_logits, temperature):
    inv_t = 1.0 / float(temperature)
    p = torch.softmax(target_logits.float() * inv_t, dim=-1)
    q = torch.softmax(draft_logits.float() * inv_t, dim=-1)
    return p, q


def verify_b1_sequential(target_logits, draft_logits, draft_tokens, temperature=1.0, generator=None):
    b, k, _ = draft_logits.shape
    device = target_logits.device
    accepted_counts = torch.empty((b,), dtype=torch.int32, device=device)
    next_tokens = torch.empty((b,), dtype=torch.int32, device=device)
    active = torch.ones((b,), dtype=torch.bool, device=device)

    if float(temperature) == 0.0:
        for pos in range(k):
            t_arg = torch.argmax(target_logits[:, pos, :], dim=-1)
            accept = draft_tokens[:, pos].long() == t_arg
            just_rej = active & (~accept)
            if just_rej.any().item():
                accepted_counts[just_rej] = pos
                next_tokens[just_rej] = t_arg[just_rej].to(torch.int32)
            active = active & accept
            if not active.any().item():
                return accepted_counts, next_tokens
        accepted_counts[active] = k
        next_tokens[active] = torch.argmax(target_logits[active, k, :], dim=-1).to(torch.int32)
        return accepted_counts, next_tokens

    inv_t = 1.0 / float(temperature)
    for pos in range(k):
        p_i = torch.softmax(target_logits[:, pos, :].float() * inv_t, dim=-1)
        q_i = torch.softmax(draft_logits[:, pos, :].float() * inv_t, dim=-1)
        idx = draft_tokens[:, pos].long().unsqueeze(1)
        p_x = p_i.gather(1, idx).squeeze(1)
        q_x = q_i.gather(1, idx).squeeze(1)
        u = torch.rand((b,), device=device, dtype=torch.float32, generator=generator)
        accept = (p_x > 0.0) & ((q_x == 0.0) | (u * q_x <= p_x))
        just_rej = active & (~accept)
        if just_rej.any().item():
            accepted_counts[just_rej] = pos
            p_sub = p_i[just_rej]
            q_sub = q_i[just_rej]
            w = torch.clamp(p_sub - q_sub, min=0.0)
            z = w.sum(dim=-1, keepdim=True)
            probs = torch.where(z > 0.0, w / torch.where(z > 0.0, z, 1.0), p_sub)
            next_tokens[just_rej] = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1).to(torch.int32)
        active = active & accept
        if not active.any().item():
            return accepted_counts, next_tokens

    p_k = torch.softmax(target_logits[active, k, :].float() * inv_t, dim=-1)
    accepted_counts[active] = k
    next_tokens[active] = torch.multinomial(p_k, num_samples=1, generator=generator).squeeze(1).to(torch.int32)
    return accepted_counts, next_tokens


def _vectorized_accept_and_gather(target_logits, draft_logits, draft_tokens, temperature, generator):
    b, k, v = draft_logits.shape
    p, q = _prepare_probs(target_logits, draft_logits, temperature)
    idx = draft_tokens.long().unsqueeze(-1)
    p_sel = p[:, :-1, :].gather(2, idx).squeeze(-1)
    q_sel = q.gather(2, idx).squeeze(-1)
    r = torch.rand((b, k), device=target_logits.device, dtype=torch.float32, generator=generator)
    accept = (p_sel > 0.0) & ((q_sel == 0.0) | (r * q_sel <= p_sel))
    n_acc = torch.cumprod(accept.to(torch.int32), dim=-1).sum(dim=-1)

    p_idx = n_acc.long().view(b, 1, 1).expand(b, 1, v)
    p_n = p.gather(1, p_idx).squeeze(1)
    q_pos = torch.clamp(n_acc, max=k - 1).long().view(b, 1, 1).expand(b, 1, v)
    q_n = q.gather(1, q_pos).squeeze(1)
    return n_acc, p_n, q_n, k


def verify_b2_hf(target_logits, draft_logits, draft_tokens, temperature=1.0, generator=None):
    if float(temperature) == 0.0:
        return _greedy_verify(target_logits, draft_tokens)
    n_acc, p_n, q_n, k = _vectorized_accept_and_gather(target_logits, draft_logits, draft_tokens, temperature, generator)
    w = torch.clamp(p_n - q_n, min=0.0)
    z = w.sum(dim=-1, keepdim=True)
    res_probs = torch.where(z > 0.0, w / torch.where(z > 0.0, z, 1.0), p_n)
    probs = torch.where((n_acc == k).unsqueeze(1), p_n, res_probs)
    next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1).to(torch.int32)
    return n_acc, next_tok


def verify_b2_vllm(target_logits, draft_logits, draft_tokens, temperature=1.0, generator=None, tiny_clamp=False):
    if float(temperature) == 0.0:
        return _greedy_verify(target_logits, draft_tokens)
    n_acc, p_n, q_n, k = _vectorized_accept_and_gather(target_logits, draft_logits, draft_tokens, temperature, generator)
    if tiny_clamp:
        w = torch.clamp(p_n - q_n, min=torch.finfo(p_n.dtype).tiny)
        res_probs = w / w.sum(dim=-1, keepdim=True)
    else:
        w = torch.clamp(p_n - q_n, min=0.0)
        z = w.sum(dim=-1, keepdim=True)
        res_probs = torch.where(z > 0.0, w / torch.where(z > 0.0, z, 1.0), p_n)
    probs = torch.where((n_acc == k).unsqueeze(1), p_n, res_probs)
    exp_noise = torch.empty_like(probs).exponential_(1.0, generator=generator)
    next_tok = torch.argmax(probs / exp_noise, dim=-1).to(torch.int32)
    return n_acc, next_tok
