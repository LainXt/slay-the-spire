"""Build the Java 8 companion against local Slay the Spire and solver JARs."""

import argparse
from os import pathsep
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True, help="SlayTheSpire installation directory.")
    parser.add_argument("--workshop", type=Path, required=True, help="Steam workshop/content/646570 directory.")
    parser.add_argument("--solver", type=Path, required=True, help="STS1 Engine Solver 1.0.25 JAR.")
    parser.add_argument("--javac", default="javac", help="Java 9+ compiler executable.")
    parser.add_argument("--ecj", type=Path, help="Use a Java 8-compatible Eclipse compiler JAR instead of javac.")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "sts1-agent-combat-companion.jar")
    args = parser.parse_args()
    dependencies = (
        args.game / "desktop-1.0.jar", args.workshop / "1605060445" / "ModTheSpire.jar",
        args.workshop / "1605833019" / "BaseMod.jar", args.solver,
    )
    for dependency in dependencies:
        if not dependency.is_file():
            parser.error(f"Missing JAR: {dependency}")
    companion = ROOT / "engine_companion"
    sources = sorted((companion / "src").glob("*.java"))
    if not sources:
        parser.error("Companion sources are missing.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sts1-companion-") as compiler_dir:
        java = args.game / "jre" / "bin" / "java.exe"
        compiler = [str(java), "-jar", str(args.ecj), "-8", "-proc:none"] if args.ecj else [args.javac, "--release", "8"]
        classpath = pathsep.join(str(p.resolve()) for p in dependencies)
        command = [*compiler, "-encoding", "UTF-8", "-cp", classpath, "-d", compiler_dir, *map(str, sources)]
        subprocess.run(command, check=True)
        with ZipFile(args.out, "w", ZIP_DEFLATED) as jar:
            jar.write(companion / "ModTheSpire.json", "ModTheSpire.json")
            for path in sorted(Path(compiler_dir).rglob("*.class")):
                jar.write(path, path.relative_to(compiler_dir))
    print(args.out.resolve())


if __name__ == "__main__":
    main()
