"""Remove remaining OneDrive path strings from notebook source cells."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

MARKERS = ("OneDrive", "Accelerometry project", "NHANES acc")


def repo_prefix() -> str:
    return (
        "import sys\n"
        "from pathlib import Path\n\n"
        "_REPO_ROOT = Path.cwd().parent.parent\n"
        "sys.path.insert(0, str(_REPO_ROOT))\n"
    )


def fix_source(text: str, survival_var: str) -> str:
    if not any(m in text for m in MARKERS):
        return text

    lines = text.splitlines(keepends=True)
    out: list[str] = []
    for line in lines:
        if any(m in line for m in MARKERS):
            if "feature_dir = r" in line or "metadata_dir = r" in line:
                continue
            if "_acm_dir = _Path" in line:
                if "_REPO_ROOT = Path.cwd().parent.parent" not in text:
                    out.append(repo_prefix())
                out.append("from repo_paths import SURVIVAL_ACM as _acm_dir\n")
                text = text  # noqa: B018 — prefix once handled below
                continue
            if "_cv_dir = _Path" in line:
                if "_REPO_ROOT = Path.cwd().parent.parent" not in "".join(out):
                    out.append(repo_prefix())
                out.append(f"from repo_paths import {survival_var} as _cv_dir\n")
                continue
            # stdout / comments in source — drop path-only lines
            if "Saved C:" in line or line.strip().startswith("#"):
                out.append(line)
                continue
            if "knitr::" in line or "read.csv(paste0" in line:
                continue
            continue
        out.append(line)

    new = "".join(out)
    if "_acm_dir" in new or "_cv_dir" in new or "from repo_paths import" in new:
        if "_REPO_ROOT = Path.cwd().parent.parent" not in new:
            new = new.replace(
                "from repo_paths import",
                repo_prefix() + "from repo_paths import",
                1,
            )
    return new


def process_ipynb(path: Path) -> bool:
    survival_var = "SURVIVAL_ACM" if path.parent.name == "acm" else "SURVIVAL_CV"
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for cell in data.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", [])
        if isinstance(src, str):
            src = [src]
        old = "".join(src)
        new = fix_source(old, survival_var)
        if new != old:
            cell["source"] = [new]
            changed = True
    if changed:
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main() -> None:
    for p in REPO.rglob("*.ipynb"):
        if process_ipynb(p):
            print("cleaned", p.relative_to(REPO))


if __name__ == "__main__":
    main()