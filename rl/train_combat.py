"""Train solver-free in-combat neural policy (`CombatNet`) via Teacher Distillation + Combat PPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
from time import perf_counter

from combat_policy import choose_combat_action, should_escalate_to_solver
from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, fallback_action, load_policies
from rl.combat_net import CombatNet, CombatRLPolicy, collate_combat_batch, encode_combat_state
from rl.lightspeed_env import LightspeedIroncladEnv
from rl.policy import load_rl_policy


_W = {}


def _worker_init(policy_dir_str, heart_path_str, macro_ckpt_str, combat_cfg):
    import torch
    torch.set_num_threads(1)
    if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
        os.add_dll_directory(r"C:\msys64\ucrt64\bin")
    heart_path = Path(heart_path_str) if heart_path_str else None
    _W["models"] = load_policies(Path(policy_dir_str), heart_path if (heart_path and heart_path.exists()) else None)
    _W["macro_rl"] = load_rl_policy(macro_ckpt_str, device="cpu") if (macro_ckpt_str and Path(macro_ckpt_str).exists()) else None
    _W["combat_model"] = CombatNet(**combat_cfg) if combat_cfg else None
    if _W["combat_model"] is not None:
        _W["combat_model"].eval()


def _collect_teacher_episode(args):
    """Run one full A20 episode using upgraded BattleScumSearcher2 to harvest expert combat pairs."""
    seed, ascension, teacher_sims = args
    import slaythespire as sts

    env = LightspeedIroncladEnv(seed=seed, ascension=ascension, mcts_sims=teacher_sims)
    models = _W["models"]
    macro_rl = _W["macro_rl"]
    agent = sts.Agent()
    agent.simulation_count_base = max(200, int(teacher_sims))
    agent.boss_simulation_multiplier = 4.0
    agent.print_logs = False

    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(seed), int(ascension))
    env.gc = gc
    env.combat_history = []
    env._last_floor = 0
    env._last_act = 1
    env._last_keys = 0
    env._last_relics = 1
    env._last_bits = {}

    samples = []
    guard = 0
    while gc.outcome == sts.GameOutcome.UNDECIDED and guard < 2000:
        guard += 1
        if gc.screen_state == sts.ScreenState.BATTLE:
            floor = int(gc.floor_num)
            act = int(gc.act)
            hp_before = int(gc.cur_hp)
            pots_before = sum(1 for p in (gc.rl_snapshot().get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
            trace = agent.play_battle_trace(gc)
            hp_after = int(gc.cur_hp)
            pots_after = sum(1 for p in (gc.rl_snapshot().get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
            hp_loss = max(0, hp_before - hp_after)
            pots_spent = max(0, pots_before - pots_after)
            # Only keep decisions from fights the player actually survived!
            if gc.outcome != sts.GameOutcome.PLAYER_LOSS:
                weight = 3.0 if floor >= 50 else (2.0 if act >= 2 else 1.0)
                if hp_loss <= 3 and pots_spent == 0:
                    weight *= 1.35  # SL ideal: minimal HP loss with zero potion spend
                elif floor < 56 and pots_spent > 0 and hp_loss > 12:
                    weight *= 0.80
                for row in trace:
                    snap = row["snapshot"]
                    raw_actions = snap.get("actions") or []
                    if len(raw_actions) < 2:
                        continue
                    chosen_bits = row["chosen_bits"]
                    target_idx = next((i for i, a in enumerate(raw_actions) if a["bits"] == chosen_bits), None)
                    if target_idx is None:
                        continue
                    enc = encode_combat_state(snap, raw_actions)
                    samples.append((enc, target_idx, weight))
            env.combat_history.append({
                "act": act,
                "floor": floor,
                "room_type": "MonsterRoom",
                "hp_loss": hp_loss,
            })
            continue
        snap_ooc = gc.rl_snapshot()
        if env._auto_step_trivial(snap_ooc):
            continue
        state = env._build_state()
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models, rl_policy=macro_rl)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        key = (ch.get("action"), ch.get("index"))
        bits = env._last_bits.get(key, next(iter(env._last_bits.values())) if env._last_bits else 0)
        gc.rl_execute_action(bits)

    victory = gc.outcome == sts.GameOutcome.PLAYER_VICTORY
    floor = int(gc.floor_num)
    return samples, floor, bool(victory and floor >= 55)


def _play_battle_solver_free(gc, mode, combat_model=None, deterministic=True):
    """Play one complete battle with ZERO MCTS solver using either tactical or neural CombatNet."""
    import slaythespire as sts

    session = sts.BattleSession(gc)
    transitions = []
    hp_start = int(gc.cur_hp)
    max_hp_start = int(gc.max_hp)
    snap_init = session.snapshot()
    pots_start = sum(1 for p in (snap_init.get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
    is_boss = bool(snap_init.get("is_boss"))
    is_elite = str(gc.cur_room).endswith("ELITE")
    floor = int(gc.floor_num)
    act = int(gc.act)
    steps = 0
    while not session.is_over() and steps < 250:
        steps += 1
        snap = session.snapshot()
        raw_actions = snap.get("actions") or []
        if not raw_actions:
            break
        if len(raw_actions) == 1:
            session.step(raw_actions[0]["bits"])
            continue
        if snap.get("is_card_select"):
            # In-combat card select (Armaments, Exhume, Exhaust One, Discovery, Headbutt...)
            session.step(raw_actions[0]["bits"])
            continue
        if mode == "tactical":
            # Build canonical state for combat_policy.choose_combat_action
            live_actions = []
            play_map = {}
            pot_map = {}
            end_bits = None
            for a in raw_actions:
                act_type = a["action"]
                if act_type == "play_card":
                    idx = a["index"]
                    entry = play_map.setdefault(idx, {"action": "play_card", "index": idx, "label": snap["hand"][idx]["name"]})
                    if "target" in a:
                        entry.setdefault("target_indices", []).append(a["target"])
                elif act_type == "use_potion":
                    idx = a["index"]
                    entry = pot_map.setdefault(idx, {"action": "use_potion", "index": idx, "label": snap["potions"][idx]["name"]})
                    if "target" in a:
                        entry.setdefault("target_indices", []).append(a["target"])
                elif act_type == "end_turn":
                    end_bits = a["bits"]
            live_actions.extend(play_map.values())
            live_actions.extend(pot_map.values())
            if end_bits is not None:
                live_actions.append({"action": "end_turn"})
            live_state = {
                "ready_for_command": True,
                "screen_type": "NONE",
                "floor": floor,
                "act": act,
                "current_hp": snap["player"]["current_hp"],
                "max_hp": snap["player"]["max_hp"],
                "room_type": "MonsterRoomBoss" if snap.get("is_boss") else "MonsterRoom",
                "potions": snap["potions"],
                "combat": snap,
                "actions": live_actions,
            }
            chosen = choose_combat_action(live_state)
            bits = raw_actions[-1]["bits"]
            if chosen is not None:
                c_act = chosen[0]
                for a in raw_actions:
                    if (
                        a["action"] == c_act.get("action")
                        and a.get("index") == c_act.get("index")
                        and a.get("target") == c_act.get("target")
                    ):
                        bits = a["bits"]
                        break
            session.step(bits)
        else:
            enc = encode_combat_state(snap, raw_actions)
            idx, lp, val = combat_model.select_action(enc, deterministic=deterministic, device="cpu")
            idx = max(0, min(len(raw_actions) - 1, idx))
            session.step(raw_actions[idx]["bits"])
            if not deterministic:
                transitions.append({
                    "encoded": enc,
                    "action": idx,
                    "log_prob": lp,
                    "value": val,
                    "reward": 0.0,
                    "done": False,
                })

    won = session.outcome() == 1  # Outcome::PLAYER_VICTORY
    snap_end = session.snapshot()
    pots_end = sum(1 for p in (snap_end.get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
    session.exit_to(gc)
    hp_end = int(gc.cur_hp)
    max_hp_end = int(gc.max_hp)
    hp_loss = max(0, hp_start - hp_end)
    pots_spent = max(0, pots_start - pots_end)
    pots_gained = max(0, pots_end - pots_start)
    max_hp_gained = max(0, max_hp_end - max_hp_start)
    if transitions:
        hp_frac = max(0.0, float(hp_end) / max(1, int(gc.max_hp)))
        hp_loss_frac = max(0.0, float(hp_loss) / max(1, int(gc.max_hp)))
        if won:
            bonus = 4.0 if floor >= 56 else (2.0 if (is_boss or floor in {16, 33, 50, 51, 55}) else 1.0)
            # SL single-fight reward: strongly minimize HP loss, and conserve potions when HP loss is low!
            clean_bonus = 0.35 if hp_loss == 0 else (0.15 if hp_loss <= 4 else 0.0)
            pot_penalty_per = 0.0 if floor >= 56 else (0.20 if is_boss else (0.35 if is_elite else 0.60))
            meta_bonus = 0.35 * pots_gained + 0.08 * max_hp_gained
            term_r = bonus + 0.55 * hp_frac - 2.2 * hp_loss_frac + clean_bonus - pot_penalty_per * pots_spent + meta_bonus
        else:
            term_r = -1.8
        transitions[-1]["reward"] = term_r
        transitions[-1]["done"] = True
    return won, transitions, hp_loss, pots_spent


def _run_solver_free_episode(args):
    seed, ascension, mode, state_dict, deterministic = args
    import slaythespire as sts

    models = _W["models"]
    macro_rl = _W["macro_rl"]
    combat_model = _W.get("combat_model")
    if mode == "neural" and combat_model is not None and state_dict is not None:
        combat_model.load_state_dict(state_dict)
        combat_model.eval()

    env = LightspeedIroncladEnv(seed=seed, ascension=ascension, mcts_sims=50)
    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(seed), int(ascension))
    env.gc = gc
    env.combat_history = []
    env._last_floor = 0
    env._last_act = 1
    env._last_keys = 0
    env._last_relics = 1
    env._last_bits = {}

    all_transitions = []
    tot_fights = 0
    tot_hp_loss = 0
    tot_pots_spent = 0
    guard = 0
    while gc.outcome == sts.GameOutcome.UNDECIDED and guard < 2000:
        guard += 1
        if gc.screen_state == sts.ScreenState.BATTLE:
            floor = int(gc.floor_num)
            act = int(gc.act)
            _, trans, hp_loss, pots_spent = _play_battle_solver_free(gc, mode, combat_model=combat_model, deterministic=deterministic)
            all_transitions.extend(trans)
            tot_fights += 1
            tot_hp_loss += hp_loss
            tot_pots_spent += pots_spent
            env.combat_history.append({
                "act": act,
                "floor": floor,
                "room_type": "MonsterRoom",
                "hp_loss": hp_loss,
            })
            continue
        snap_ooc = gc.rl_snapshot()
        if env._auto_step_trivial(snap_ooc):
            continue
        state = env._build_state()
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models, rl_policy=macro_rl)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        key = (ch.get("action"), ch.get("index"))
        bits = env._last_bits.get(key, next(iter(env._last_bits.values())) if env._last_bits else 0)
        gc.rl_execute_action(bits)

    victory = gc.outcome == sts.GameOutcome.PLAYER_VICTORY
    floor = int(gc.floor_num)
    return all_transitions, floor, bool(victory and floor >= 55), tot_fights, tot_hp_loss, tot_pots_spent


def _play_battle_hybrid(gc, combat_model, solver_sims=8000):
    """Play a battle using local CombatNet first, escalating to MCTS solver only when complex."""
    import slaythespire as sts

    session = sts.BattleSession(gc)
    floor = int(gc.floor_num)
    act = int(gc.act)
    snap0 = session.snapshot()
    live_state0 = {
        "ready_for_command": True,
        "screen_type": "NONE",
        "floor": floor,
        "act": act,
        "current_hp": snap0["player"]["current_hp"],
        "max_hp": snap0["player"]["max_hp"],
        "room_type": "MonsterRoomBoss" if snap0.get("is_boss") else ("MonsterRoomElite" if str(gc.cur_room).endswith("ELITE") else "MonsterRoom"),
        "relics": gc.rl_snapshot().get("relics", []),
        "potions": snap0["potions"],
        "combat": snap0,
    }
    escalate, _ = should_escalate_to_solver(live_state0)
    if escalate:
        agent = sts.Agent()
        agent.simulation_count_base = max(200, int(solver_sims))
        agent.boss_simulation_multiplier = 4.0
        agent.print_logs = False
        agent.play_battle(gc)
        return True

    steps = 0
    while not session.is_over() and steps < 250:
        steps += 1
        snap = session.snapshot()
        raw_actions = snap.get("actions") or []
        if not raw_actions:
            break
        if len(raw_actions) == 1 or snap.get("is_card_select"):
            session.step(raw_actions[0]["bits"])
            continue
        enc = encode_combat_state(snap, raw_actions)
        idx, _, _ = combat_model.select_action(enc, deterministic=True, device="cpu")
        idx = max(0, min(len(raw_actions) - 1, idx))
        session.step(raw_actions[idx]["bits"])
    session.exit_to(gc)
    return False


def _run_hybrid_eval_episode(args):
    seed, ascension, state_dict, solver_sims = args
    import slaythespire as sts

    models = _W["models"]
    macro_rl = _W["macro_rl"]
    combat_model = _W["combat_model"]
    if state_dict is not None:
        combat_model.load_state_dict(state_dict)
        combat_model.eval()

    env = LightspeedIroncladEnv(seed=seed, ascension=ascension, mcts_sims=50)
    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(seed), int(ascension))
    env.gc = gc
    env.combat_history = []
    env._last_floor = 0
    env._last_act = 1
    env._last_keys = 0
    env._last_relics = 1
    env._last_bits = {}

    total_fights = 0
    solver_fights = 0
    tot_hp_loss = 0
    tot_pots_spent = 0
    guard = 0
    while gc.outcome == sts.GameOutcome.UNDECIDED and guard < 2000:
        guard += 1
        if gc.screen_state == sts.ScreenState.BATTLE:
            hp_before = int(gc.cur_hp)
            pots_before = sum(1 for p in (gc.rl_snapshot().get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
            floor = int(gc.floor_num)
            act = int(gc.act)
            used_solver = _play_battle_hybrid(gc, combat_model, solver_sims=solver_sims)
            hp_loss = max(0, hp_before - int(gc.cur_hp))
            pots_after = sum(1 for p in (gc.rl_snapshot().get("potions") or []) if p.get("id") and p["id"] != "EMPTY_POTION_SLOT")
            total_fights += 1
            solver_fights += int(used_solver)
            tot_hp_loss += hp_loss
            tot_pots_spent += max(0, pots_before - pots_after)
            env.combat_history.append({
                "act": act,
                "floor": floor,
                "room_type": "MonsterRoom",
                "hp_loss": hp_loss,
            })
            continue
        snap_ooc = gc.rl_snapshot()
        if env._auto_step_trivial(snap_ooc):
            continue
        state = env._build_state()
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models, rl_policy=macro_rl)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        key = (ch.get("action"), ch.get("index"))
        bits = env._last_bits.get(key, next(iter(env._last_bits.values())) if env._last_bits else 0)
        gc.rl_execute_action(bits)

    victory = gc.outcome == sts.GameOutcome.PLAYER_VICTORY
    floor = int(gc.floor_num)
    return floor, bool(victory and floor >= 55), total_fights, solver_fights, tot_hp_loss, tot_pots_spent


def evaluate_hybrid(executor, seeds, ascension, combat_model, solver_sims=8000):
    sd = {k: v.detach().cpu() for k, v in combat_model.state_dict().items()}
    tasks = [(s, ascension, sd, solver_sims) for s in seeds]
    floors = []
    a1 = a2 = a3 = hw = tot_f = sol_f = tot_hp = tot_pots = 0
    for fl, win, tf, sf, hp_l, pot_s in executor.map(_run_hybrid_eval_episode, tasks):
        floors.append(fl)
        a1 += int(fl > 17)
        a2 += int(fl > 34)
        a3 += int(fl > 51)
        hw += int(win)
        tot_f += tf
        sol_f += sf
        tot_hp += hp_l
        tot_pots += pot_s
    n = max(1, len(floors))
    return {
        "mode": f"hybrid(local_first+solver_{solver_sims})",
        "seeds": n,
        "mean_floor": round(sum(floors) / n, 2),
        "act1_rate": round(a1 / n, 4),
        "act2_rate": round(a2 / n, 4),
        "act3_rate": round(a3 / n, 4),
        "heart_win_rate": round(hw / n, 4),
        "local_fight_share": round(1.0 - sol_f / max(1, tot_f), 4),
        "mean_hp_loss_per_fight": round(tot_hp / max(1, tot_f), 2),
        "mean_potions_spent_per_run": round(tot_pots / n, 2),
        "total_fights": tot_f,
        "solver_fights": sol_f,
    }


def evaluate_solver_free(executor, seeds, ascension, mode, combat_model=None):
    sd = {k: v.detach().cpu() for k, v in combat_model.state_dict().items()} if combat_model is not None else None
    tasks = [(s, ascension, mode, sd, True) for s in seeds]
    floors = []
    a1 = a2 = a3 = hw = tot_f = tot_hp = tot_pots = 0
    for _, fl, win, tf, hp_l, pot_s in executor.map(_run_solver_free_episode, tasks):
        floors.append(fl)
        a1 += int(fl > 17)
        a2 += int(fl > 34)
        a3 += int(fl > 51)
        hw += int(win)
        tot_f += tf
        tot_hp += hp_l
        tot_pots += pot_s
    n = max(1, len(floors))
    return {
        "mode": mode,
        "seeds": n,
        "mean_floor": round(sum(floors) / n, 2),
        "act1_rate": round(a1 / n, 4),
        "act2_rate": round(a2 / n, 4),
        "act3_rate": round(a3 / n, 4),
        "heart_win_rate": round(hw / n, 4),
        "mean_hp_loss_per_fight": round(tot_hp / max(1, tot_f), 2),
        "mean_potions_spent_per_run": round(tot_pots / n, 2),
    }


def distill_combat(model, dataset, *, epochs=12, batch_size=256, lr=1e-3, device="cuda"):
    import torch
    import torch.nn.functional as F

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(42)
    indices = list(range(len(dataset)))
    model.train()
    last_stats = {}
    for ep in range(1, epochs + 1):
        progress = (ep - 1) / max(1, epochs)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        rng.shuffle(indices)
        tot_loss = 0.0
        tot_correct = 0
        tot_n = 0
        for start in range(0, len(indices), batch_size):
            mb = indices[start:start + batch_size]
            batch = collate_combat_batch([dataset[i][0] for i in mb], device=device)
            targets = torch.tensor([dataset[i][1] for i in mb], dtype=torch.long, device=device)
            weights = torch.tensor([dataset[i][2] for i in mb], dtype=torch.float32, device=device)
            logits, _ = model(batch)
            per_item = F.cross_entropy(logits, targets, reduction="none")
            loss = (per_item * weights).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                preds = torch.argmax(logits, dim=-1)
                tot_correct += int((preds == targets).sum().item())
                tot_loss += float(loss.item()) * len(mb)
                tot_n += len(mb)
        last_stats = {"epoch": ep, "loss": round(tot_loss / max(1, tot_n), 4), "acc": round(tot_correct / max(1, tot_n), 4)}
        print(f"  Distill epoch {ep:02d}/{epochs} | loss={last_stats['loss']:.4f} | acc={last_stats['acc']:.4f}", flush=True)
    return last_stats


def combat_ppo_update(model, optimizer, transitions, *, gamma=0.99, lam=0.95, clip_eps=0.2, ent_coef=0.01,
                      target_kl=0.02, epochs=3, batch_size=256, device="cuda", seed=0):
    import torch
    import torch.nn.functional as F
    from rl.ppo import compute_gae

    if not transitions:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    rewards = [t["reward"] for t in transitions]
    values = [t["value"] for t in transitions]
    dones = [t["done"] for t in transitions]
    advantages, returns = compute_gae(rewards, values, dones, gamma=gamma, lam=lam)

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
    pi_s = vf_s = ent_s = kl_s = 0.0
    updates = 0
    stop_early = False
    for _ in range(epochs):
        rng.shuffle(indices)
        ep_kl = ep_b = 0.0
        for start in range(0, len(indices), batch_size):
            mb = indices[start:start + batch_size]
            batch = collate_combat_batch([transitions[i]["encoded"] for i in mb], device=device)
            logits, new_v = model(batch)
            lp_all = F.log_softmax(logits, dim=-1)
            p_all = torch.exp(lp_all)

            mb_idx = torch.tensor(mb, dtype=torch.long, device=device)
            new_lp = lp_all.gather(1, act_t[mb_idx].unsqueeze(1)).squeeze(1)
            masked_p = p_all * batch["cand_mask"].float()
            masked_lp = torch.where(batch["cand_mask"], lp_all, torch.zeros_like(lp_all))
            entropy = -(masked_p * masked_lp).sum(dim=-1).mean()

            ratio = torch.exp(new_lp - old_lp_t[mb_idx])
            mb_adv = adv_t[mb_idx]
            pi_loss = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv).mean()
            mb_ret = ret_t[mb_idx]
            v_clip = old_v_t[mb_idx] + torch.clamp(new_v - old_v_t[mb_idx], -clip_eps, clip_eps)
            vf_loss = 0.5 * torch.max((new_v - mb_ret).pow(2), (v_clip - mb_ret).pow(2)).mean()

            loss = pi_loss + 0.5 * vf_loss - ent_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                lr_diff = new_lp - old_lp_t[mb_idx]
                kl = float(((torch.exp(lr_diff) - 1.0) - lr_diff).mean().item())
            pi_s += float(pi_loss.item())
            vf_s += float(vf_loss.item())
            ent_s += float(entropy.item())
            kl_s += kl
            ep_kl += kl
            ep_b += 1
            updates += 1
            if target_kl and kl > 1.5 * target_kl:
                stop_early = True
                break
        if stop_early or (target_kl and (ep_kl / max(1, ep_b)) > target_kl):
            break
    d = max(1, updates)
    return {
        "policy_loss": round(pi_s / d, 4),
        "value_loss": round(vf_s / d, 4),
        "entropy": round(ent_s / d, 4),
        "approx_kl": round(kl_s / d, 5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascension", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--teacher-episodes", type=int, default=200)
    parser.add_argument("--teacher-sims", type=int, default=2000)
    parser.add_argument("--distill-epochs", type=int, default=12)
    parser.add_argument("--ppo-updates", type=int, default=40)
    parser.add_argument("--episodes-per-update", type=int, default=96)
    parser.add_argument("--ppo-lr", type=float, default=1.5e-4)
    parser.add_argument("--eval-seeds", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--macro-model", type=Path, default=DEFAULT_POLICY_DIR / "rl_ironclad_a20.pt")
    parser.add_argument("--heart", type=Path, default=DEFAULT_POLICY_DIR / "heart-expanded.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_POLICY_DIR / "rl_combat_ironclad.pt")
    args = parser.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CombatNet(d_model=args.d_model).to(device)
    eval_seeds = list(range(900000, 900000 + args.eval_seeds))

    print(
        f"CombatNet Trainer (SOLVER-FREE) | device={device} | workers={args.workers} | "
        f"teacher_eps={args.teacher_episodes} (sims={args.teacher_sims}) | ppo_updates={args.ppo_updates}x{args.episodes_per_update}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(str(DEFAULT_POLICY_DIR), str(args.heart), str(args.macro_model), dict(model.config)),
    ) as ex:
        # 1) Benchmark solver-free tactical baseline first!
        t0 = perf_counter()
        tac_ev = evaluate_solver_free(ex, eval_seeds, args.ascension, "tactical")
        print(f"SOLVER-FREE TACTICAL ({perf_counter() - t0:.1f}s): {json.dumps(tac_ev)}", flush=True)

        # 2) Teacher Distillation from upgraded BattleScumSearcher2
        if args.teacher_episodes > 0:
            t0 = perf_counter()
            dataset = []
            t_floors = []
            t_wins = 0
            tasks = [(500000 + i, args.ascension, args.teacher_sims) for i in range(args.teacher_episodes)]
            for rows, fl, hw in ex.map(_collect_teacher_episode, tasks):
                dataset.extend(rows)
                t_floors.append(fl)
                t_wins += int(hw)
            print(
                f"Harvested {len(dataset)} expert combat decisions from {args.teacher_episodes} teacher runs "
                f"(mean_floor={sum(t_floors)/max(1,len(t_floors)):.1f}, teacher_hearts={t_wins}) in {perf_counter() - t0:.1f}s",
                flush=True,
            )
            distill_stats = distill_combat(model, dataset, epochs=args.distill_epochs, device=device)
            ev = evaluate_solver_free(ex, eval_seeds, args.ascension, "neural", combat_model=model)
            print(f"SOLVER-FREE COMBATNET (after distill): {json.dumps(ev)}", flush=True)
            best_score = ev["heart_win_rate"] * 300.0 + ev["act3_rate"] * 60.0 + ev["act2_rate"] * 20.0 + ev["mean_floor"]
            model.save_checkpoint(args.out, meta={
                "character": "IRONCLAD", "stage": "distill", "distill": distill_stats,
                "eval": ev, "tactical_baseline": tac_ev,
            })
        else:
            best_score = -1.0

        # 3) Solver-Free Combat PPO fine-tuning directly in BattleSession!
        opt = torch.optim.AdamW(model.parameters(), lr=args.ppo_lr, weight_decay=1e-4)
        seed_cursor = 700000
        for upd in range(1, args.ppo_updates + 1):
            t0 = perf_counter()
            progress = (upd - 1) / max(1, args.ppo_updates)
            cur_lr = args.ppo_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for g in opt.param_groups:
                g["lr"] = cur_lr
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            seeds = [seed_cursor + i for i in range(args.episodes_per_update)]
            seed_cursor += args.episodes_per_update
            tasks = [(s, args.ascension, "neural", sd, False) for s in seeds]
            transitions = []
            ep_floors = []
            ep_wins = 0
            ep_fights = 0
            ep_hp_loss = 0
            ep_pots = 0
            for trans, fl, hw, tf, hp_l, pot_s in ex.map(_run_solver_free_episode, tasks):
                transitions.extend(trans)
                ep_floors.append(fl)
                ep_wins += int(hw)
                ep_fights += tf
                ep_hp_loss += hp_l
                ep_pots += pot_s
            ent_coef = max(0.003, 0.015 * (1.0 - upd / max(1, args.ppo_updates)))
            stats = combat_ppo_update(model, opt, transitions, ent_coef=ent_coef, device=device, seed=upd)
            print(
                f"Combat PPO {upd:02d}/{args.ppo_updates} | steps={len(transitions)} | "
                f"floor={sum(ep_floors)/max(1,len(ep_floors)):.1f} hearts={ep_wins}/{len(ep_floors)} "
                f"hp_loss/f={ep_hp_loss/max(1,ep_fights):.1f} pots/run={ep_pots/max(1,len(ep_floors)):.2f} | "
                f"{stats} | {perf_counter() - t0:.1f}s",
                flush=True,
            )
            if upd % args.eval_every == 0 or upd == args.ppo_updates:
                ev = evaluate_solver_free(ex, eval_seeds, args.ascension, "neural", combat_model=model)
                score = ev["heart_win_rate"] * 300.0 + ev["act3_rate"] * 60.0 + ev["act2_rate"] * 20.0 + ev["mean_floor"]
                print(f"  SOLVER-FREE EVAL ({args.eval_seeds} seeds): {json.dumps(ev)}", flush=True)
                if score >= best_score:
                    best_score = score
                    model.save_checkpoint(args.out, meta={
                        "character": "IRONCLAD", "stage": "ppo", "update": upd,
                        "eval": ev, "tactical_baseline": tac_ev,
                    })
                    print(f"  Saved best CombatNet -> {args.out}", flush=True)

        # 4) Final Hybrid Benchmark (CombatNet first, escalate complex fights to 8k/32k solver!)
        best_model, _ = CombatNet.load_checkpoint(args.out, device="cpu")
        t0 = perf_counter()
        hyb_ev = evaluate_hybrid(ex, eval_seeds, args.ascension, best_model, solver_sims=8000)
        print(f"HYBRID COMBATNET+SOLVER ({perf_counter() - t0:.1f}s): {json.dumps(hyb_ev)}", flush=True)


if __name__ == "__main__":
    main()
