import torch

def cross_entropy(logits, targets):
    # logits: [B,N, vocab_size]
    # targets: [B, N]
    max_logits, _ = torch.max(logits, dim=-1, keepdim=True)
    shifted_logits = logits - max_logits #[B,N,V]
    log_sum_exp_logits = torch.log(torch.sum(torch.exp(shifted_logits),dim=-1,keepdim=True)) #[B,N,1]
    target_logits = torch.gather(shifted_logits, dim=-1, index=targets.unsqueeze(-1))#[B,N,1]
    loss = log_sum_exp_logits - target_logits
    loss = loss.mean()
    return loss
