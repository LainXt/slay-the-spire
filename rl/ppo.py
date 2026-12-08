"""Pure-Python GAE calculation plus PyTorch Behavior Cloning and PPO update routines."""

import random

from rl.model import TORCH_AVAILABLE, collate_batch, require_torch

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F


def compute_gae(rewards, values, dones, gamma=0.995, lam=0.95):
    """Compute Generalized Advantage Estimation (GAE) and discounted returns over a flat trajectory."""
    n = len(rewards)
    advantages = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        next_non_terminal = 0.0 if dones[t] else 1.0
        next_value = values[t + 1] if (t + 1 < n and not dones[t]) else 0.0
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        advantages[t] = gae
        returns[t] = gae + values[t]
    return advantages, returns


def bc_update(model, optimizer, dataset, batch_size=64, epochs=3, device="cpu", seed=0):
    """Supervised Behavior Cloning warm-start over (encoded, target_index) pairs."""
    require_torch()
    if not dataset:
        return {"bc_loss": 0.0, "bc_acc": 0.0}
    rng = random.Random(seed)
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    indices = list(range(len(dataset)))
    for _ in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            encoded = [dataset[i][0] for i in batch_idx]
            targets = torch.tensor([dataset[i][1] for i in batch_idx], dtype=torch.long, device=device)
            batch = collate_batch(encoded, device=device)
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                preds = torch.argmax(logits, dim=-1)
                total_correct += int((preds == targets).sum().item())
                total_loss += float(loss.item()) * len(batch_idx)
                total_items += len(batch_idx)
    return {
        "bc_loss": round(total_loss / max(1, total_items), 4),
        "bc_acc": round(total_correct / max(1, total_items), 4),
    }


def ppo_update(
    model,
    optimizer,
    transitions,
    *,
    gamma=0.995,
    gae_lambda=0.95,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.015,
    epochs=4,
    batch_size=64,
    max_grad_norm=0.5,
    target_kl=None,
    device="cpu",
    seed=0,
):
    """Run clipped PPO updates over collected transitions.

    Each transition is a dict with keys:
      encoded, action, log_prob, value, reward, done
    """
    require_torch()
    if not transitions:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}

    rewards = [t["reward"] for t in transitions]
    values = [t["value"] for t in transitions]
    dones = [t["done"] for t in transitions]
    advantages, returns = compute_gae(rewards, values, dones, gamma=gamma, lam=gae_lambda)

    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
    ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
    old_lp_t = torch.tensor([t["log_prob"] for t in transitions], dtype=torch.float32, device=device)
    old_v_t = torch.tensor(values, dtype=torch.float32, device=device)
    act_t = torch.tensor([t["action"] for t in transitions], dtype=torch.long, device=device)

    rng = random.Random(seed)
    indices = list(range(len(transitions)))
    model.train()

    pi_loss_sum = vf_loss_sum = ent_sum = kl_sum = 0.0
    updates = 0
    stop_early = False

    for _ in range(epochs):
        rng.shuffle(indices)
        epoch_kl_sum = 0.0
        epoch_batches = 0
        for start in range(0, len(indices), batch_size):
            mb = indices[start:start + batch_size]
            batch = collate_batch([transitions[i]["encoded"] for i in mb], device=device)
            logits, new_values = model(batch)
            log_probs_all = F.log_softmax(logits, dim=-1)
            probs_all = torch.exp(log_probs_all)

            mb_idx = torch.tensor(mb, dtype=torch.long, device=device)
            mb_actions = act_t[mb_idx]
            new_lp = log_probs_all.gather(1, mb_actions.unsqueeze(1)).squeeze(1)

            # Entropy over valid candidates only
            masked_p = probs_all * batch["cand_mask"].float()
            masked_lp = torch.where(batch["cand_mask"], log_probs_all, torch.zeros_like(log_probs_all))
            entropy = -(masked_p * masked_lp).sum(dim=-1).mean()

            ratio = torch.exp(new_lp - old_lp_t[mb_idx])
            mb_adv = adv_t[mb_idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            mb_ret = ret_t[mb_idx]
            v_clipped = old_v_t[mb_idx] + torch.clamp(new_values - old_v_t[mb_idx], -clip_eps, clip_eps)
            vf_loss = 0.5 * torch.max((new_values - mb_ret).pow(2), (v_clipped - mb_ret).pow(2)).mean()

            loss = policy_loss + vf_coef * vf_loss - ent_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                log_ratio = new_lp - old_lp_t[mb_idx]
                approx_kl = float(((torch.exp(log_ratio) - 1.0) - log_ratio).mean().item())
            pi_loss_sum += float(policy_loss.item())
            vf_loss_sum += float(vf_loss.item())
            ent_sum += float(entropy.item())
            kl_sum += approx_kl
            epoch_kl_sum += approx_kl
            epoch_batches += 1
            updates += 1
            if target_kl is not None and approx_kl > 1.5 * target_kl:
                stop_early = True
                break
        if stop_early or (target_kl is not None and (epoch_kl_sum / max(1, epoch_batches)) > target_kl):
            break

    denom = max(1, updates)
    return {
        "policy_loss": round(pi_loss_sum / denom, 4),
        "value_loss": round(vf_loss_sum / denom, 4),
        "entropy": round(ent_sum / denom, 4),
        "approx_kl": round(kl_sum / denom, 5),
    }
