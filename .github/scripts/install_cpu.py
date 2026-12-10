"""Install AMSDNN with the CPU build of PyTorch.

The project pins ``torch==2.10.0``. The CPU index publishes that release as
``2.10.0+cpu``, and that local version does not satisfy an exact
``==2.10.0`` requirement. A plain ``pip install .`` would therefore replace
the CPU wheel with the CUDA wheel from PyPI. This script installs the CPU
wheel first, installs every other dependency, then installs this project
with ``--no-deps``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def requirement_name(spec: str) -> str:
    body = spec.split(";", 1)[0].strip()
    for separator in ("[", "=", "<", ">", "!", "~", " "):
        body = body.split(separator, 1)[0]
    return body.strip().lower()


def with_cpu_local_version(spec: str) -> str:
    if ";" in spec:
        body, marker = (part.strip() for part in spec.split(";", 1))
    else:
        body, marker = spec.strip(), ""
    if "==" in body and "+" not in body:
        body = f"{body}+cpu"
    return f"{body}; {marker}" if marker else body


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME",
        help="also install this optional-dependency group; repeatable",
    )
    args = parser.parse_args()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    dependencies = list(project["dependencies"])
    optional = project.get("optional-dependencies", {})
    for extra in args.extra:
        try:
            dependencies.extend(optional[extra])
        except KeyError:
            known = ", ".join(sorted(optional)) or "(none)"
            raise SystemExit(
                f"Unknown extra {extra!r}. Known extras: {known}."
            ) from None

    torch_specs: list[str] = []
    other_specs: list[str] = []
    for spec in dependencies:
        if requirement_name(spec) == "torch":
            torch_specs.append(with_cpu_local_version(spec))
        else:
            other_specs.append(spec)
    if not torch_specs:
        raise SystemExit("pyproject.toml does not list a torch dependency.")

    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run(
        [sys.executable, "-m", "pip", "install", *torch_specs, "--index-url", CPU_INDEX]
    )
    if other_specs:
        run([sys.executable, "-m", "pip", "install", *other_specs])
    run([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(ROOT)])

    torch_version = importlib.metadata.version("torch")
    if not torch_version.endswith("+cpu"):
        raise SystemExit(
            f"Expected the CPU build of PyTorch, found torch {torch_version}."
        )
    print(f"Installed amsdnn with torch {torch_version}.", flush=True)


if __name__ == "__main__":
    main()
