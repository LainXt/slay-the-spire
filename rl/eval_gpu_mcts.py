"""Benchmark RTX 4060 Batched GPU MCTS (`GpuCombatNet`) on fixed and unseen random A20 seeds."""

import argparse
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
    os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import numpy as np
import slaythespire as sts
from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, fallback_action, load_policies
from rl.gpu_mcts_server import GpuMctsServer
from rl.lightspeed_env import LightspeedIroncladEnv


def _run_seed_proc(args):
    seed, mcts_sims = args
    _nn_mode = os.environ.get("STS_NN_MODE", "v2").lower()
    _nn_files = ("combat_puct_nn.bin", "combat_puct_nn_v2.bin") if _nn_mode == "v2" else ("combat_puct_nn.bin",)
    for name in _nn_files:
        p = DEFAULT_POLICY_DIR / name
        if p.is_file():
            sts.load_combat_nn_bytes(p.read_bytes())
    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    return _run_seed((seed, mcts_sims, models))


def _run_seed(args):
    seed, mcts_sims, models = args
    env = LightspeedIroncladEnv(seed=seed, ascension=20, mcts_sims=mcts_sims)
    state, _ = env.reset(seed=seed)
    done = False
    while not done:
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        state, _, done, _ = env.step(ch)
    fl = int(env.gc.floor_num)
    win = (env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY and fl >= 55)
    act = int(env.gc.act)
    cards = [str(c.id).split(".")[-1] for c in env.gc.deck]
    pots = [p.get("id", p.get("name", "")) for p in (state.get("potions") or []) if p.get("id") != "Potion Slot"]
    hp = int(env.gc.cur_hp)
    enc = str(env.gc.encounter).split(".")[-1]
    boss = str(env.gc.boss).split(".")[-1]
    return {
        "seed": seed,
        "floor": fl,
        "act": act,
        "win": win,
        "deck_n": len(cards),
        "cards": cards,
        "pots": pots,
        "gold": int(env.gc.gold),
        "max_hp": int(env.gc.max_hp),
        "hp": hp,
        "enc": enc,
        "boss": boss,
    }


def eval_suite(name, seeds, mcts_sims, workers, models, use_process_pool=False, autopsy=False):
    t0 = time.time()
    results = []
    if use_process_pool:
        tasks = [(s, mcts_sims) for s in seeds]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_run_seed_proc, tasks):
                results.append(r)
    else:
        tasks = [(s, mcts_sims, models) for s in seeds]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_run_seed, tasks):
                results.append(r)
    dt = time.time() - t0
    n = len(results)
    wins = sum(1 for r in results if r["win"])
    act1 = sum(1 for r in results if r["floor"] >= 17)
    act2 = sum(1 for r in results if r["floor"] >= 34)
    act3 = sum(1 for r in results if r["floor"] >= 52)
    mf = float(np.mean([r["floor"] for r in results]))
    act4_conv = (100.0 * wins / act3) if act3 > 0 else 0.0
    losses = [r for r in results if not r["win"]]
    loss_acts = Counter(
        "Act1" if r["floor"] < 17 else
        "Act2" if r["floor"] < 34 else
        "Act3" if r["floor"] < 52 else
        ("ShieldSpear" if r["floor"] == 55 else "Heart")
        for r in losses
    )
    print(
        f"[{name}] n={n} sims={mcts_sims} | Heart={wins}/{n} ({100*wins/n:.1f}%) "
        f"| MeanFloor={mf:.2f} | Act1={100*act1/n:.1f}% Act2={100*act2/n:.1f}% Act3={100*act3/n:.1f}% "
        f"| Act4Conv={act4_conv:.1f}% | {dt:.1f}s",
        flush=True,
    )
    print(f"  Loss breakdown: {dict(loss_acts)}", flush=True)
    if losses:
        top_enc = Counter(r["enc"] for r in losses).most_common(8)
        print(f"  Top fatal encounters: {top_enc}", flush=True)
        if autopsy:
            key_set = {
                "CORRUPTION", "FEEL_NO_PAIN", "DARK_EMBRACE", "BARRICADE", "DEMON_FORM",
                "DISARM", "SHOCKWAVE", "IMPERVIOUS", "SHRUG_IT_OFF", "LIMIT_BREAK",
                "SPOT_WEAKNESS", "OFFERING", "FEED", "REAPER", "FLAME_BARRIER",
                "SECOND_WIND", "TRUE_GRIT", "BATTLE_TRANCE", "ENTRENCH", "BODY_SLAM",
            }
            for r in losses:
                cards = r["cards"]
                kc = [c for c in cards if c in key_set]
                st = sum(1 for c in cards if c == "STRIKE_RED")
                df = sum(1 for c in cards if c == "DEFEND_RED")
                print(
                    f"    seed={r['seed']} fl={r['floor']:2d} enc={r['enc']:18s} "
                    f"deck={r['deck_n']:2d}(S={st},D={df}) maxHP={r['max_hp']} pots={r['pots']} key={kc[:10]}",
                    flush=True,
                )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="policies/gpu_combat_net.pt")
    ap.add_argument("--mcts-sims", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--suite", choices=["fixed", "random", "both"], default="both")
    ap.add_argument("--cpu-baseline", action="store_true", help="Disable GPU server and evaluate CPU PUCT v3 instead")
    ap.add_argument("--autopsy", action="store_true", help="Print per-loss deck/potion/encounter autopsy")
    args = ap.parse_args()

    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    fixed_seeds = list(range(900000, 900000 + args.n))
    rng = random.Random(20261211)
    random_seeds = [rng.randint(1000000, 999999999) for _ in range(args.n)]

    _nn_mode = os.environ.get("STS_NN_MODE", "v2").lower()
    _nn_files = ("combat_puct_nn.bin", "combat_puct_nn_v2.bin") if _nn_mode == "v2" else ("combat_puct_nn.bin",)
    for name in _nn_files:
        p = DEFAULT_POLICY_DIR / name
        if p.is_file():
            sts.load_combat_nn_bytes(p.read_bytes())

    srv = None
    if args.cpu_baseline:
        print(f"Running CPU PUCT v3 baseline (sims={args.mcts_sims})...", flush=True)
    else:
        print(f"Starting RTX 4060 Two-Tier GPU+CPU MCTS Server ({args.ckpt}, sims={args.mcts_sims})...", flush=True)
        srv = GpuMctsServer(args.ckpt, max_batch=256, target_batch=128, wait_ms=0.35).start()

    try:
        if args.suite in ("fixed", "both"):
            eval_suite("FIXED-900k", fixed_seeds, args.mcts_sims, args.workers, models, use_process_pool=args.cpu_baseline, autopsy=args.autopsy)
        if args.suite in ("random", "both"):
            eval_suite("UNSEEN-RAND", random_seeds, args.mcts_sims, args.workers, models, use_process_pool=args.cpu_baseline, autopsy=args.autopsy)
    finally:
        if srv is not None:
            print("GPU Server Stats:", srv.stats(), flush=True)
            srv.stop()


if __name__ == "__main__":
    main()
