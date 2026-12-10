"""Train Route A out-of-combat RL policy (BC warm-start + parallel PPO) on macro_sim or sts_lightspeed.

Training rollouts, evaluation, and rules comparisons all go through `local_policy.choose_action`
so the decision pipeline matches live `agent.py autoplay` identically.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

from local_policy import (
    DEFAULT_POLICY_DIR, action_key, candidates, choose_action, fallback_action, load_policies,
)
from rl.encoder import encode_decision
from rl.macro_sim import IroncladMacroEnv
from rl.model import TORCH_AVAILABLE, OutOfCombatNet, require_torch
from rl.policy import RL_SCREENS, RLPolicy, _is_eligible_option, apply_policy_guardrails
from rl.ppo import bc_update, ppo_update


_WORKER_STATE = {}


class _RecordingRLPolicy(RLPolicy):
    """Stochastic RLPolicy passed directly into `choose_action` during PPO rollouts."""

    def __init__(self, model, device="cpu"):
        super().__init__(model, device=device)
        self.last_record = None

    def choose(self, state, options, heart_model=None, deterministic=False):
        self.last_record = None
        if state.get("screen_type") not in RL_SCREENS:
            return None
        eligible = [o for o in options if _is_eligible_option(state, o)]
        if len(eligible) < 2:
            return None
        forced, eligible = apply_policy_guardrails(state, eligible)
        if forced is not None:
            return forced
        if len(eligible) < 2:
            return eligible[0] if eligible else None
        encoded = encode_decision(state, eligible, heart_model=heart_model)
        idx, log_prob, value = self.model.select_action(encoded, deterministic=False, device=self.device)
        if 0 <= idx < len(eligible):
            self.last_record = {
                "encoded": encoded,
                "action": idx,
                "log_prob": log_prob,
                "value": value,
            }
            return eligible[idx]
        return None


def make_env(env_name, seed, ascension=20, mcts_sims=2500):
    if env_name == "macro":
        return IroncladMacroEnv(seed=seed, ascension=ascension)
    if env_name == "lightspeed":
        from rl.lightspeed_env import LightspeedIroncladEnv
        return LightspeedIroncladEnv(seed=seed, ascension=ascension, mcts_sims=mcts_sims)
    raise ValueError(f"Unknown env: {env_name}")


def _worker_init(policy_dir_str, heart_path_str, model_config):
    if TORCH_AVAILABLE:
        import torch
        torch.set_num_threads(1)
    heart_path = Path(heart_path_str) if heart_path_str else None
    models = load_policies(Path(policy_dir_str), heart_path if (heart_path and heart_path.exists()) else None)
    _WORKER_STATE["models"] = models
    _WORKER_STATE["heart"] = models.get("a20_heart")
    _WORKER_STATE["model"] = OutOfCombatNet(**model_config) if (TORCH_AVAILABLE and model_config) else None
    if _WORKER_STATE["model"] is not None:
        _WORKER_STATE["model"].eval()


def _run_bc_episode(args):
    env_name, seed, ascension, mcts_sims = args
    models = _WORKER_STATE["models"]
    heart = _WORKER_STATE["heart"]
    env = make_env(env_name, seed, ascension=ascension, mcts_sims=mcts_sims)
    rows = []
    try:
        state, done = env.reset()
        while not done:
            options = candidates(state)
            if not options:
                break
            selected = choose_action(state, models)
            if selected is None:
                fb = fallback_action(state)
                choice = fb if fb is not None else options[0]
            else:
                choice = selected[0]
            if state.get("screen_type") in RL_SCREENS:
                eligible = [o for o in options if _is_eligible_option(state, o)]
                if len(eligible) >= 2:
                    target_key = action_key(choice)
                    target_idx = next(
                        (i for i, opt in enumerate(eligible) if action_key(opt) == target_key),
                        None,
                    )
                    if target_idx is not None:
                        encoded = encode_decision(state, eligible, heart)
                        rows.append((encoded, target_idx))
            state, _, done, _ = env.step(choice)
    except RuntimeError as error:
        return [], f"seed {seed}: {error}"
    return rows, None


def _run_ppo_episode(args):
    env_name, seed, ascension, mcts_sims, state_dict, mode = args
    # mode: "train" | "eval_rl" | "eval_rules"
    models = _WORKER_STATE["models"]
    model = _WORKER_STATE.get("model")
    if mode != "eval_rules" and model is not None:
        if state_dict is not None:
            model.load_state_dict(state_dict)
            model.eval()
        dev = next(model.parameters()).device
        rl_policy = _RecordingRLPolicy(model, device=dev) if mode == "train" else RLPolicy(model, device=dev)
    else:
        rl_policy = None

    env = make_env(env_name, seed, ascension=ascension, mcts_sims=mcts_sims)
    ep_steps = []
    info = {}
    state = {}
    try:
        state, done = env.reset()
        while not done:
            options = candidates(state)
            if not options:
                break
            if isinstance(rl_policy, _RecordingRLPolicy):
                rl_policy.last_record = None
            selected = choose_action(state, models, rl_policy=rl_policy)
            if selected is None:
                fb = fallback_action(state)
                choice = fb if fb is not None else options[0]
            else:
                choice = selected[0]
            next_state, reward, done, info = env.step(choice)
            if mode == "train":
                rec = rl_policy.last_record if isinstance(rl_policy, _RecordingRLPolicy) else None
                if rec is not None:
                    ep_steps.append({**rec, "reward": reward, "done": done})
                elif ep_steps:
                    ep_steps[-1]["reward"] += reward
                    ep_steps[-1]["done"] = done
            state = next_state
    except RuntimeError as error:
        return [], info.get("floor", state.get("floor", 0)), False, f"seed {seed}: {error}"
    floor = info.get("floor", state.get("floor", 0))
    return ep_steps, floor, bool(info.get("heart_victory")), None


def collect_bc_dataset(env_name, episodes, ascension, heart_model, mcts_sims=2500, seed_offset=10000, executor=None):
    seeds = [seed_offset + ep for ep in range(episodes)]
    tasks = [(env_name, s, ascension, mcts_sims) for s in seeds]
    dataset = []
    if executor is not None:
        for rows, err in executor.map(_run_bc_episode, tasks):
            if err:
                print(f"Skipping BC {err}", flush=True)
            else:
                dataset.extend(rows)
        return dataset

    models = load_policies(DEFAULT_POLICY_DIR, heart_model if (heart_model and Path(heart_model).exists()) else None)
    _WORKER_STATE["models"] = models
    _WORKER_STATE["heart"] = models.get("a20_heart")
    for task in tasks:
        rows, err = _run_bc_episode(task)
        if err:
            print(f"Skipping BC {err}", flush=True)
        else:
            dataset.extend(rows)
    return dataset


def _cpu_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def evaluate_policy(
    model,
    env_name,
    seeds,
    ascension,
    models_dict,
    mcts_sims=2500,
    device="cpu",
    executor=None,
    use_rl=True,
):
    """Evaluate through the exact live `choose_action` pipeline (either RL or pure rules)."""
    mode = "eval_rl" if (use_rl and model is not None) else "eval_rules"
    if model is not None:
        model.eval()
    floors = []
    act_clears = [0, 0, 0]
    heart_wins = 0

    if executor is not None:
        sd = _cpu_state_dict(model) if mode == "eval_rl" else None
        tasks = [(env_name, s, ascension, mcts_sims, sd, mode) for s in seeds]
        for _, floor, win, err in executor.map(_run_ppo_episode, tasks):
            if err:
                print(f"Eval error ({err})", flush=True)
            floors.append(floor)
            if floor > 17:
                act_clears[0] += 1
            if floor > 34:
                act_clears[1] += 1
            if floor > 51:
                act_clears[2] += 1
            heart_wins += int(win)
    else:
        _WORKER_STATE["models"] = models_dict
        _WORKER_STATE["heart"] = models_dict.get("a20_heart")
        _WORKER_STATE["model"] = model
        for seed in seeds:
            _, floor, win, err = _run_ppo_episode((env_name, seed, ascension, mcts_sims, None, mode))
            if err:
                print(f"Eval error ({err})", flush=True)
            floors.append(floor)
            if floor > 17:
                act_clears[0] += 1
            if floor > 34:
                act_clears[1] += 1
            if floor > 51:
                act_clears[2] += 1
            heart_wins += int(win)

    n = max(1, len(seeds))
    return {
        "mode": "rl" if mode == "eval_rl" else "rules",
        "seeds": len(seeds),
        "mean_floor": round(sum(floors) / n, 2),
        "act1_rate": round(act_clears[0] / n, 4),
        "act2_rate": round(act_clears[1] / n, 4),
        "act3_rate": round(act_clears[2] / n, 4),
        "heart_win_rate": round(heart_wins / n, 4),
    }


def _append_log(log_path, record):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    default_workers = max(1, min(12, (os.cpu_count() or 4) - 2))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("macro", "lightspeed"), default="macro")
    parser.add_argument("--ascension", type=int, default=20)
    parser.add_argument("--mcts-sims", type=int, default=3000, help="Combat MCTS playouts per move when --env lightspeed.")
    parser.add_argument("--eval-mcts-sims", type=int, help="Optional combat MCTS budget for evaluation (defaults to --mcts-sims).")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel rollout worker processes (1 = single-process).")
    parser.add_argument("--bc-episodes", type=int, default=None, help="Behavior cloning warm-start episodes (default: 0 when --resume is set, else 40).")
    parser.add_argument("--bc-epochs", type=int, default=4)
    parser.add_argument("--ppo-updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument("--eval-seeds", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--compare-only", action="store_true", help="Only compare rules baseline vs --resume checkpoint on eval seeds.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ppo-lr", type=float, default=None, help="Optional separate initial learning rate for PPO updates (cosine decayed to 10%%).")
    parser.add_argument("--target-kl", type=float, default=0.025, help="Early-stop PPO epochs when approx KL exceeds this threshold (<=0 disables).")
    parser.add_argument("--seed-offset", type=int, default=1, help="Starting training seed for PPO rollouts.")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heart", type=Path, default=DEFAULT_POLICY_DIR / "heart-expanded.json")
    parser.add_argument("--resume", type=Path, help="Optional checkpoint to resume from or compare.")
    parser.add_argument("--out", type=Path, default=DEFAULT_POLICY_DIR / "rl_ironclad_a20.pt")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    require_torch()
    import torch

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    workers = max(1, args.workers)
    eval_sims = args.eval_mcts_sims or args.mcts_sims
    heart_path = args.heart if args.heart.exists() else None
    models = load_policies(DEFAULT_POLICY_DIR, heart_path)

    if args.resume and args.resume.exists():
        model, meta = OutOfCombatNet.load_checkpoint(args.resume, device=device)
        print(f"Loaded checkpoint {args.resume} (meta={meta})", flush=True)
    else:
        model = OutOfCombatNet(d_model=args.d_model).to(device)

    if args.bc_episodes is None:
        args.bc_episodes = 0 if (args.resume and args.resume.exists()) else 40

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    eval_seed_list = list(range(900000, 900000 + args.eval_seeds))
    log_path = args.out.with_suffix(".log.jsonl")
    latest_path = args.out.with_name(args.out.stem + ".latest.pt")

    print(
        f"Route A RL trainer | env={args.env} | device={device} | workers={workers} "
        f"| mcts_sims={args.mcts_sims} | eps/upd={args.episodes_per_update} | A{args.ascension}",
        flush=True,
    )

    executor = None
    if workers > 1:
        ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(str(DEFAULT_POLICY_DIR), str(heart_path) if heart_path else "", dict(model.config)),
        )

    try:
        # Always establish the apples-to-apples rules baseline through the exact same choose_action entry point.
        t0 = perf_counter()
        rules_ev = evaluate_policy(None, args.env, eval_seed_list, args.ascension, models, eval_sims, device, executor=executor, use_rl=False)
        print(f"RULES BASELINE ({perf_counter() - t0:.1f}s): {json.dumps(rules_ev)}", flush=True)
        if args.compare_only:
            t0 = perf_counter()
            rl_ev = evaluate_policy(model, args.env, eval_seed_list, args.ascension, models, eval_sims, device, executor=executor, use_rl=True)
            print(f"RL MODEL       ({perf_counter() - t0:.1f}s): {json.dumps(rl_ev)}", flush=True)
            return

        _append_log(log_path, {"stage": "rules_baseline", "eval": rules_ev})

        def _eval_score(ev):
            return (
                ev["heart_win_rate"] * 450.0
                + ev["act3_rate"] * 60.0
                + ev["act2_rate"] * 20.0
                + ev["mean_floor"]
            )

        if args.bc_episodes > 0:
            t0 = perf_counter()
            bc_data = collect_bc_dataset(args.env, args.bc_episodes, args.ascension, heart_path, args.mcts_sims, executor=executor)
            bc_stats = bc_update(model, optimizer, bc_data, epochs=args.bc_epochs, device=device)
            ev = evaluate_policy(model, args.env, eval_seed_list, args.ascension, models, eval_sims, device, executor=executor, use_rl=True)
            dt = round(perf_counter() - t0, 1)
            print(f"BC warm-start ({len(bc_data)} decisions, {dt}s): {bc_stats} | eval={ev}", flush=True)
            _append_log(log_path, {"stage": "bc", "decisions": len(bc_data), "seconds": dt, "bc": bc_stats, "eval": ev})
            model.save_checkpoint(args.out, meta={"character": "IRONCLAD", "stage": "bc", "env": args.env, "eval": ev, "rules_baseline": rules_ev})
            best_score = _eval_score(ev)
        elif args.resume and args.resume.exists():
            resume_ev = evaluate_policy(model, args.env, eval_seed_list, args.ascension, models, eval_sims, device, executor=executor, use_rl=True)
            print(f"RESUME BASELINE: {json.dumps(resume_ev)}", flush=True)
            _append_log(log_path, {"stage": "resume_baseline", "eval": resume_ev})
            best_score = _eval_score(resume_ev)
        else:
            best_score = -1.0

        train_seed = args.seed_offset
        ppo_base_lr = args.ppo_lr if args.ppo_lr is not None else args.lr
        target_kl = args.target_kl if args.target_kl and args.target_kl > 0 else None
        for update in range(1, args.ppo_updates + 1):
            t0 = perf_counter()
            progress = (update - 1) / max(1, args.ppo_updates)
            cur_lr = ppo_base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            transitions = []
            ep_floors = []
            ep_wins = 0
            seeds = [train_seed + i for i in range(args.episodes_per_update)]
            train_seed += args.episodes_per_update

            model.eval()
            if executor is not None:
                sd = _cpu_state_dict(model)
                tasks = [(args.env, s, args.ascension, args.mcts_sims, sd, "train") for s in seeds]
                for ep_steps, floor, win, err in executor.map(_run_ppo_episode, tasks):
                    if err:
                        print(f"Skipping train {err}", flush=True)
                        continue
                    transitions.extend(ep_steps)
                    ep_floors.append(floor)
                    ep_wins += int(win)
            else:
                _WORKER_STATE["models"] = models
                _WORKER_STATE["heart"] = models.get("a20_heart")
                _WORKER_STATE["model"] = model
                for s in seeds:
                    ep_steps, floor, win, err = _run_ppo_episode((args.env, s, args.ascension, args.mcts_sims, None, "train"))
                    if err:
                        print(f"Skipping train {err}", flush=True)
                        continue
                    transitions.extend(ep_steps)
                    ep_floors.append(floor)
                    ep_wins += int(win)

            ent_coef = max(0.004, 0.02 * (1.0 - update / max(1, args.ppo_updates)))
            stats = ppo_update(model, optimizer, transitions, gamma=0.998, ent_coef=ent_coef, target_kl=target_kl, device=device, seed=update)
            elapsed = round(perf_counter() - t0, 1)
            mean_fl = round(sum(ep_floors) / max(1, len(ep_floors)), 1)
            print(
                f"Update {update:03d}/{args.ppo_updates} | steps={len(transitions)} | "
                f"train_floor={mean_fl} wins={ep_wins}/{len(ep_floors)} | {stats} | {elapsed}s",
                flush=True,
            )
            _append_log(log_path, {"stage": "ppo", "update": update, "steps": len(transitions),
                                   "train_floor": mean_fl, "wins": ep_wins, "stats": stats, "seconds": elapsed})

            if update % args.eval_every == 0 or update == args.ppo_updates:
                ev = evaluate_policy(model, args.env, eval_seed_list, args.ascension, models, eval_sims, device, executor=executor, use_rl=True)
                score = _eval_score(ev)
                print(f"  EVAL ({args.eval_seeds} seeds): {json.dumps(ev)} (vs rules floor={rules_ev['mean_floor']})", flush=True)
                _append_log(log_path, {"stage": "eval", "update": update, "eval": ev})
                model.save_checkpoint(latest_path, meta={"character": "IRONCLAD", "stage": "ppo", "update": update, "env": args.env, "eval": ev})
                if score >= best_score:
                    best_score = score
                    model.save_checkpoint(args.out, meta={"character": "IRONCLAD", "stage": "ppo", "update": update, "env": args.env, "eval": ev, "rules_baseline": rules_ev})
                    print(f"  Saved best checkpoint -> {args.out}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
