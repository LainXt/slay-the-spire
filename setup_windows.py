"""Generate or install the Windows launch config for CommunicationMod."""

import argparse
import base64
import codecs
import locale
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from game_bridge import DEFAULT_PORT


def launch_command(port, encoding, training_character=None, training_seed=None):
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    script = Path(__file__).resolve().with_name("game_bridge.py")
    # CommunicationMod splits on whitespace, even inside quotes. Encode the
    # launch script so Java sees only tokens without spaces or unicode paths.
    expression = f"& {quote(sys.executable)} {quote(script)} --port {port} --encoding {quote(encoding)}"
    if training_character:
        expression += f" --training-character {quote(training_character)}"
    if training_seed:
        expression += f" --training-seed {quote(training_seed)}"
    expression += "; exit $LASTEXITCODE"
    encoded = base64.b64encode(expression.encode("utf-16-le")).decode("ascii")
    return f"powershell.exe -NoProfile -NonInteractive -EncodedCommand {encoded}"


def configure(path, command):
    original = path.read_bytes() if path.exists() else b""
    contents = original.decode("iso-8859-1")
    newline = "\r\n" if "\r\n" in contents else "\n"
    for key, value in (("command", command), ("runAtGameStart", "true")):
        pattern = re.compile(rf"(?m)^[ \t]*{key}(?:[ \t]*[:=][ \t]*|[ \t]+)[^\r\n]*")
        line = f"{key}={value}"
        if pattern.search(contents):
            contents = pattern.sub(lambda _: line, contents)
        else:
            if contents and not contents.endswith(("\r", "\n")):
                contents += newline
            contents += line + newline

    updated = contents.encode("iso-8859-1")
    if updated == original:
        return None
    backup = None
    if path.exists():
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = path.with_name(f"{path.name}.{timestamp}.bak")
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".properties.sts1-agent.tmp")
    temporary.write_bytes(updated)
    temporary.replace(path)
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write the config and back up any existing file.")
    parser.add_argument("--cjk", action="store_true", help="Use the Communication Mod CJK config directory.")
    parser.add_argument("--config", type=Path, help="Override the CommunicationMod config file path.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--training-character", choices=("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"),
                        help="Start one A20 game in the explicitly specified isolated training config.")
    parser.add_argument("--training-seed", help="Replay a specific in-game seed in the training profile.")
    parser.add_argument("--encoding", help="Override the game's text encoding.")
    args = parser.parse_args()
    if args.training_character and not args.config:
        parser.error("Specify the isolated CommunicationMod --config for training starts.")
    if args.training_seed and (not args.training_character or not re.fullmatch(r"[0-9A-Z]{1,13}", args.training_seed)):
        parser.error("Supply a training character and a valid uppercase seed code.")
    if sys.platform != "win32":
        parser.error("This setup helper requires Windows.")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    encoding = args.encoding or ("utf-8" if args.cjk else locale.getencoding())
    try:
        codecs.lookup(encoding)
    except LookupError:
        parser.error(f"Unknown encoding: {encoding}")

    mod_id = "CommunicationModCJK" if args.cjk else "CommunicationMod"
    path = args.config or Path(os.environ["LOCALAPPDATA"]) / "ModTheSpire" / mod_id / "config.properties"
    command = launch_command(args.port, encoding, args.training_character, args.training_seed)
    if not args.apply:
        print(path)
        print(f"command={command}\nrunAtGameStart=true")
        return

    backup = configure(path, command)
    print(f"CommunicationMod config: {path}")
    if backup:
        print(f"Previous config: {backup}")


if __name__ == "__main__":
    main()
