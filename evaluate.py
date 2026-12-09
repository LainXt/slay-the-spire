"""Run fixed-seed batches against a live modded game and summarize outcomes."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

from agent import Client, ClientError, autoplay, normalize_character
from engine_combat import DEFAULT_ENGINE_PORT, EngineCombat, EngineError
from expert_policy import load_expert
from game_bridge import DEFAULT_PORT, SEED_RE, VALID_CHARACTERS
from local_policy import DEFAULT_POLICY_DIR, load_policies


ACT_THRESHOLDS = (17, 34, 51)


def parse_seed_file(path):
    seeds = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            seeds.append(line)
    return seeds


def return_to_menu(client, timeout=180):
    deadline = monotonic() + timeout
    while True:
        try:
            state = client.get_state()
        except ClientError:
            if monotonic() >= deadline:
                raise RuntimeError("Could not reach the main menu.")
            sleep(2)
            continue
        if not state.get("in_game") and state.get("can_start"):
            return state
        if state.get("in_game"):
            if state.get("screen_type") == "GAME_OVER":
                if state.get("ready_for_command") and any(
                    a.get("action") == "proceed" for a in state.get("actions", ())
                ):
                    try:
                        client.act(state["state_id"], action="proceed")
                    except ClientError:
                        pass
            else:
                raise RuntimeError("A run is in progress. Finish or abandon it in the game before evaluating.")
        if monotonic() >= deadline:
            raise RuntimeError("Could not reach the main menu.")
        sleep(1)


def start_run(client, character, ascension, seed, timeout=120):
    state = None
    try:
        state = client.start(character, ascension, seed)
    except ClientError as error:
        if "too long" not in str(error).lower():
            raise
    deadline = monotonic() + timeout
    while True:
        if state is not None and state.get("in_game") and state.get("ready_for_command"):
            return state
        if monotonic() >= deadline:
            raise RuntimeError(f"Started seed {seed}, but the run did not become ready in time.")
        sleep(1)
        try:
            state = client.get_state()
        except ClientError:
            state = None


def act_for_floor(floor):
    if floor <= 17:
        return "1"
    if floor <= 34:
        return "2"
    if floor <= 51:
        return "3"
    return "4"


def acts_cleared_for(floor, victory):
    return sum(floor > threshold for threshold in ACT_THRESHOLDS) + (1 if victory is True and floor >= 55 else 0)


def summarize_trace(path):
    path = Path(path)
    floor = 0
    victory = None
    a20_heart_victory = False
    stalled = None
    fights = 0
    hp_lost_by_act = {"1": 0, "2": 0, "3": 0, "4": 0}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                state = row.get("state") or {}
                row_floor = state.get("floor")
                if isinstance(row_floor, int) and row_floor > floor:
                    floor = row_floor
                kind = row.get("kind")
                if kind == "fight":
                    fights += 1
                    hp_before = state.get("current_hp")
                    hp_after = row.get("hp_after")
                    # Note: hp_after is captured after combat ends and includes post-combat healing
                    # such as Burning Blood.
                    if isinstance(hp_before, (int, float)) and isinstance(hp_after, (int, float)):
                        act = act_for_floor(row_floor if isinstance(row_floor, int) else 0)
                        hp_lost_by_act[act] += max(0, hp_before - hp_after)
                elif kind == "stop":
                    result = row.get("result") or {}
                    res_floor = result.get("floor")
                    if isinstance(res_floor, int) and res_floor > floor:
                        floor = res_floor
                    if "victory" in result:
                        victory = result["victory"]
                    if "a20_heart_victory" in result:
                        a20_heart_victory = bool(result["a20_heart_victory"])
                    stalled = result.get("stalled")
    return {
        "floor": floor,
        "victory": victory,
        "a20_heart_victory": a20_heart_victory,
        "stalled": stalled,
        "fights": fights,
        "hp_lost_by_act": hp_lost_by_act,
        "acts_cleared": acts_cleared_for(floor, victory),
    }


def aggregate(summaries):
    runs = len(summaries)
    if runs == 0:
        return {
            "runs": 0,
            "mean_floor": 0.0,
            "act1_clear_rate": 0.0,
            "act2_clear_rate": 0.0,
            "act3_clear_rate": 0.0,
            "heart_wins": 0,
            "stalls": 0,
            "mean_hp_lost_by_act": {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0},
        }
    return {
        "runs": runs,
        "mean_floor": round(sum(s["floor"] for s in summaries) / runs, 2),
        "act1_clear_rate": round(sum(s["acts_cleared"] >= 1 for s in summaries) / runs, 4),
        "act2_clear_rate": round(sum(s["acts_cleared"] >= 2 for s in summaries) / runs, 4),
        "act3_clear_rate": round(sum(s["acts_cleared"] >= 3 for s in summaries) / runs, 4),
        "heart_wins": sum(bool(s.get("a20_heart_victory")) for s in summaries),
        "stalls": sum(bool(s.get("stalled") or s.get("error")) for s in summaries),
        "mean_hp_lost_by_act": {
            act: round(sum(s["hp_lost_by_act"][act] for s in summaries) / runs, 2)
            for act in ("1", "2", "3", "4")
        },
    }


def evaluate(client, seeds, character, ascension, out_dir, run_autoplay):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.jsonl"
    summaries = []
    for index, seed in enumerate(seeds):
        return_to_menu(client)
        start_run(client, character, ascension, seed)
        trace = out_dir / f"{seed}.jsonl"
        result = {}
        error = None
        try:
            result = run_autoplay(trace) or {}
        except (ClientError, EngineError, OSError, ValueError) as exc:
            error = str(exc)
        stats = summarize_trace(trace)
        if isinstance(result.get("floor"), int) and result["floor"] > stats["floor"]:
            stats["floor"] = result["floor"]
        if stats["victory"] is None and "victory" in result:
            stats["victory"] = result["victory"]
        if not stats["a20_heart_victory"] and result.get("a20_heart_victory"):
            stats["a20_heart_victory"] = True
        if result.get("stalled"):
            stats["stalled"] = result["stalled"]
        stats["acts_cleared"] = acts_cleared_for(stats["floor"], stats["victory"])
        summary = {"seed": seed, **stats, "result": result, "error": error}
        summaries.append(summary)
        with summary_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(
            f'{seed} floor={summary["floor"]} victory={summary["victory"]} '
            f'stalled={summary["stalled"] or summary["error"]}',
            flush=True,
        )
        if summary["stalled"] or summary["error"]:
            remaining = seeds[index + 1:]
            print(
                "Run stalled or errored while still open in the game (CommunicationMod cannot abandon a run). "
                "Finish or abandon it manually before continuing.",
                flush=True,
            )
            if remaining:
                print("Remaining seeds: " + " ".join(remaining), flush=True)
            break
    agg = aggregate(summaries)
    (out_dir / "aggregate.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(agg, ensure_ascii=False, indent=2), flush=True)
    return summaries, agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", nargs="+", help="One or more uppercase seed codes.")
    group.add_argument("--seed-file", type=Path, help="File with one seed per line (# comments and blanks ignored).")
    parser.add_argument("--character", default="IRONCLAD", help="Character name or alias (ironclad, silent, defect, watcher).")
    parser.add_argument("--ascension", type=int, default=20)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("training-data") / f'eval-{datetime.now().strftime("%Y%m%d-%H%M%S")}',
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--engine-port", type=int, default=DEFAULT_ENGINE_PORT)
    parser.add_argument("--combat-timeout", type=float, default=180)
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    default_heart = DEFAULT_POLICY_DIR / "heart-expanded.json"
    parser.add_argument("--heart", type=Path, default=default_heart if default_heart.is_file() else None,
                        help="Override A20 card, campfire, and boss-relic weights.")
    parser.add_argument("--rl-model", type=Path, help="Optional Route A PyTorch checkpoint for out-of-combat decisions.")
    parser.add_argument("--combat-backend", choices=("hybrid", "local", "engine"), default="hybrid",
                        help="Combat backend: 'hybrid' uses local AI first and escalates complex/boss/lethal fights to solver (default); also supports 'local' and 'engine'.")
    parser.add_argument("--combat-model", type=Path, default=None,
                        help="Optional trained neural CombatNet checkpoint for local combat.")
    parser.add_argument("--expert-mode", choices=("nosl", "sl", "all", "off"), default="nosl")
    parser.add_argument("--max-actions", type=int, default=3000)
    args = parser.parse_args()

    if not 0 <= args.ascension <= 20:
        parser.error("--ascension must be between 0 and 20.")
    if args.max_actions < 1:
        parser.error("--max-actions must be positive.")
    if not 1 <= args.port <= 65535 or not 1 <= args.engine_port <= 65535 or not 0 < args.combat_timeout < float("inf"):
        parser.error("Choose valid ports and a positive, finite combat timeout.")

    seeds = args.seeds if args.seeds is not None else parse_seed_file(args.seed_file)
    if not seeds:
        parser.error("No seeds supplied.")
    bad = [seed for seed in seeds if not SEED_RE.fullmatch(seed)]
    if bad:
        parser.error(f'Invalid seed code(s): {", ".join(bad)}')

    character = args.character if args.character in VALID_CHARACTERS else normalize_character(args.character)
    allow_local_combat = args.combat_backend in {"local", "hybrid"}
    client = Client(args.port, allow_combat=allow_local_combat)
    engine = None if args.combat_backend == "local" else EngineCombat(args.engine_port, args.combat_timeout)
    models = load_policies(args.policy_dir, args.heart)
    expert = load_expert(args.policy_dir, args.expert_mode)
    rl_policy = None
    if args.rl_model is not None:
        from rl.policy import load_rl_policy
        rl_policy = load_rl_policy(args.rl_model)
    combat_net = None
    if allow_local_combat:
        default_cm = DEFAULT_POLICY_DIR / "rl_combat_ironclad.pt"
        cm_path = args.combat_model or (default_cm if character == "IRONCLAD" and default_cm.is_file() else None)
        if cm_path is not None and cm_path.is_file():
            from rl.combat_net import load_combat_policy
            combat_net = load_combat_policy(cm_path)

    def run_autoplay(trace_path):
        return autoplay(
            client,
            models,
            args.max_actions,
            False,
            expert,
            engine,
            trace=trace_path,
            unattended=True,
            rl_policy=rl_policy,
            combat_backend=args.combat_backend,
            combat_net=combat_net,
        )

    try:
        evaluate(client, seeds, character, args.ascension, args.out, run_autoplay)
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation stopped.\n")
    except (RuntimeError, ClientError, EngineError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
