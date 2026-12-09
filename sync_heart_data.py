"""Download, filter, deduplicate, and retrain 4-character A20 Heart out-of-combat policies."""

import argparse
from itertools import chain
import json
from pathlib import Path
from urllib.request import Request, urlopen

from local_policy import DEFAULT_POLICY_DIR
from train_heart import export_filtered_runs, train
from train_policy import HISTORY_SUFFIXES, history_records, write_model


MAT1G3R_ZIP_URL = "https://github.com/MaT1g3R/Slay-the-Spire-data/archive/refs/heads/master.zip"
DEFAULT_SOURCES_DIR = Path("training-data") / "sources"
DEFAULT_CLEAN_OUT = Path("training-data") / "a20h-clean.jsonl.gz"
DEFAULT_MODEL_OUT = DEFAULT_POLICY_DIR / "heart-expanded.json"
DEFAULT_STEAM_RUNS = Path(r"D:\steam\steamapps\common\SlayTheSpire\runs")
DEFAULT_EXCLUDED_SUBPATHS = ("bad-silent", "lose-all-gold-max-hp-sample")


def download_archive(url, dest_path, *, force=False, timeout=120):
    """Download a public run-history archive atomically unless already cached."""
    dest_path = Path(dest_path)
    if dest_path.is_file() and dest_path.stat().st_size > 0 and not force:
        return dest_path, False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = Request(url, headers={"User-Agent": "sts1-agent-data-sync/1.0"})
    with urlopen(req, timeout=timeout) as response, tmp_path.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path, True


def _has_history_files(path):
    path = Path(path)
    if not path.exists():
        return False
    if path.is_file():
        return path.suffix.lower() in HISTORY_SUFFIXES
    return any(p.is_file() and p.suffix.lower() in HISTORY_SUFFIXES for p in path.rglob("*"))


def collect_source_paths(
    *,
    sources_dir=DEFAULT_SOURCES_DIR,
    dump_paths=(),
    priority_paths=(),
    include_steam=False,
    steam_runs=DEFAULT_STEAM_RUNS,
    public_archive=None,
):
    """Split available run-history inputs into base dumps vs curated high-priority sources."""
    sources_dir = Path(sources_dir)
    base = []
    priority = []

    megacrit_dir = sources_dir / "megacrit"
    if _has_history_files(megacrit_dir):
        base.append(megacrit_dir)
    for item in dump_paths:
        p = Path(item)
        if _has_history_files(p):
            base.append(p)

    streamer_dir = sources_dir / "priority"
    if _has_history_files(streamer_dir):
        priority.append(streamer_dir)
    for item in priority_paths:
        p = Path(item)
        if _has_history_files(p):
            priority.append(p)

    if include_steam and _has_history_files(steam_runs):
        priority.append(Path(steam_runs))

    if public_archive and _has_history_files(public_archive):
        if base:
            priority.append(Path(public_archive))
        else:
            base.append(Path(public_archive))

    if not base and priority:
        # Promote priority sources into base when no separate large dump is present.
        base, priority = priority, []
    return base, priority


def run_sync(
    *,
    sources_dir=DEFAULT_SOURCES_DIR,
    dump_paths=(),
    priority_paths=(),
    include_steam=False,
    steam_runs=DEFAULT_STEAM_RUNS,
    fetch_public=True,
    refresh=False,
    strict_quality=False,
    min_playtime=300,
    min_timestamp=None,
    no_mods=False,
    priority_weight=3.0,
    clean_out=DEFAULT_CLEAN_OUT,
    model_out=DEFAULT_MODEL_OUT,
    reference_path=None,
):
    sources_dir = Path(sources_dir)
    public_zip = sources_dir / "Slay-the-Spire-data-master.zip"
    downloaded = False
    if fetch_public:
        public_zip, downloaded = download_archive(MAT1G3R_ZIP_URL, public_zip, force=refresh)
    elif not public_zip.is_file():
        public_zip = None

    base_paths, priority_sources = collect_source_paths(
        sources_dir=sources_dir,
        dump_paths=dump_paths,
        priority_paths=priority_paths,
        include_steam=include_steam,
        steam_runs=steam_runs,
        public_archive=public_zip,
    )
    if not base_paths and not priority_sources:
        raise SystemExit(
            f"No run-history sources found under {sources_dir}. "
            "Run without --offline to download public A20H data, or pass --dump / --priority paths."
        )

    filter_kwargs = {
        "strict_quality": strict_quality,
        "min_playtime": min_playtime,
        "min_timestamp": min_timestamp,
        "no_mods": no_mods,
    }
    all_runs = chain.from_iterable(
        history_records(p, exclude_subpaths=DEFAULT_EXCLUDED_SUBPATHS)
        for p in (*base_paths, *priority_sources)
    )
    export_summary = export_filtered_runs(all_runs, clean_out, **filter_kwargs)

    reference = None
    ref_file = Path(reference_path) if reference_path else (Path(model_out) if Path(model_out).is_file() else None)
    if ref_file and ref_file.is_file():
        reference = json.loads(ref_file.read_text(encoding="utf-8"))

    model = train(
        chain.from_iterable(history_records(p, exclude_subpaths=DEFAULT_EXCLUDED_SUBPATHS) for p in base_paths),
        reference=reference,
        priority_runs=chain.from_iterable(
            history_records(p, exclude_subpaths=DEFAULT_EXCLUDED_SUBPATHS) for p in priority_sources
        ),
        priority_weight=priority_weight,
        **filter_kwargs,
    )
    write_model(Path(model_out), model)

    low_chars = [
        char for char in ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")
        if model["characters"].get(char, 0) < 200
    ]
    return {
        "downloaded_public": downloaded,
        "base_sources": [str(p) for p in base_paths],
        "priority_sources": [str(p) for p in priority_sources],
        "export": export_summary,
        "model_out": str(model_out),
        "episodes": model["episodes"],
        "characters": model["characters"],
        "evaluation": model["evaluation"],
        "low_data_characters": low_chars,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR,
                        help="Cache directory for downloaded archives and drop-in megacrit/ or priority/ folders.")
    parser.add_argument("--dump", type=Path, action="append", default=[],
                        help="Large raw archive or folder (e.g. Mega Crit 2020-07..11 .json.gz / .tar.gz).")
    parser.add_argument("--priority", type=Path, action="append", default=[],
                        help="Curated high-winrate v2.2 NoSL .run directory/archive weighted higher during training.")
    parser.add_argument("--priority-weight", type=float, default=3.0,
                        help="Weight multiplier for priority sources when combined with a large dump (default: 3.0).")
    parser.add_argument("--include-steam", action="store_true",
                        help="Also include local Steam runs folder as a curated source.")
    parser.add_argument("--steam-runs", type=Path, default=DEFAULT_STEAM_RUNS)
    parser.add_argument("--offline", action="store_true", help="Do not download from GitHub; use cached/local files only.")
    parser.add_argument("--refresh", action="store_true", help="Re-download the public GitHub archive even if cached.")
    parser.add_argument("--strict-quality", action="store_true",
                        help="Reject seeded runs, non-prod runs, and implausible playtime.")
    parser.add_argument("--min-playtime", type=int, default=300)
    parser.add_argument("--min-timestamp", type=int, default=None,
                        help="Filter runs older than this Unix timestamp (e.g. 1593561600 for 2020-07-01+).")
    parser.add_argument("--no-mods", action="store_true")
    parser.add_argument("--clean-out", type=Path, default=DEFAULT_CLEAN_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()

    report = run_sync(
        sources_dir=args.sources_dir,
        dump_paths=args.dump,
        priority_paths=args.priority,
        include_steam=args.include_steam,
        steam_runs=args.steam_runs,
        fetch_public=not args.offline,
        refresh=args.refresh,
        strict_quality=args.strict_quality,
        min_playtime=args.min_playtime,
        min_timestamp=args.min_timestamp,
        no_mods=args.no_mods,
        priority_weight=args.priority_weight,
        clean_out=args.clean_out,
        model_out=args.out,
        reference_path=args.reference,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["low_data_characters"]:
        print(
            "\nTip: Fewer than 200 A20H runs for "
            + ", ".join(report["low_data_characters"])
            + f". Drop Mega Crit 2020-07..11 slices into {args.sources_dir / 'megacrit'} "
            + f"(or streamer v2.2 NoSL packs into {args.sources_dir / 'priority'}) and re-run."
        )


if __name__ == "__main__":
    main()
