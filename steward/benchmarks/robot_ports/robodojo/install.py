"""Register an independent RoboDojo asset directory with Steward benchmark."""
import argparse
import json
from pathlib import Path
import sys


def install(root, python=sys.executable, source=None, assets=None):
    directory = root / "scenarios"
    directory.mkdir(parents=True, exist_ok=True)
    assets = assets or (source / "Assets" if source else root / "Assets")
    assets = assets.resolve(strict=True)
    command = ["{python}", str(Path(__file__).with_name("port.py").resolve()), "--assets", str(assets),
               "--task", "{task}", "--seed", "{seed}", "--layout", "{layout}", "--backend", "{backend}"]
    if source:
        command.extend(["--source", str(source.resolve(strict=True))])
    path = directory / "robodojo.toml"
    text = f'''version = 1
[scene.robodojo]
body = "robodojo-arx-x5"
python = {json.dumps(str(Path(python).resolve(strict=True)))}
port = {json.dumps(command)}
smoke = {json.dumps(command)}
requires = {json.dumps([str(assets / "Robots/x5"), str(assets / "Eval_Layout/RoboDojo/arx_x5")])}
[scene.robodojo.params]
task = "stack_blocks"
seed = "0"
layout = "0"
backend = "cpu"
'''
    if path.exists() and path.read_text(encoding="utf8") == text:
        return path
    with path.open("x", encoding="utf8") as f:
        f.write(text)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--assets", type=Path, help="Shared read-only Assets directory")
    parser.add_argument("--source", type=Path, help="Official RoboDojo checkout for the Isaac backend")
    args = parser.parse_args()
    print(install(args.root, args.python, args.source, args.assets))
