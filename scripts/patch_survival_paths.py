"""Patch survival notebook paths for portable repo layout."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

ONEDRIVE_ACM = re.compile(
    r"_acm_dir = _Path\(r'C:\\\\Users\\\\georg\\\\OneDrive[^']+'\)\n",
)
ONEDRIVE_CV = re.compile(
    r'_cv_dir = _Path\(r["\']C:\\\\Users\\\\georg\\\\OneDrive[^"\']+["\']\)\n',
)

RAW_FAMILIES = {"enmo", "svm", "mad"}


def family_from_name(name: str) -> str:
    base = name.replace("survival_", "").replace(".ipynb", "")
    for suffix in ("_smallcovar", "_q3"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def feature_dir_expr(family: str) -> str:
    return "FEATURE_RAW_ACC_OUTPUT" if family in RAW_FAMILIES else "FEATURE_PHYSIONET"


def repo_paths_prefix() -> str:
    return (
        "import sys\n"
        "from pathlib import Path\n\n"
        "_REPO_ROOT = Path.cwd().parent.parent\n"
        "sys.path.insert(0, str(_REPO_ROOT))\n"
    )


def patch_paths_in_text(text: str, survival_var: str) -> str:
    text = ONEDRIVE_ACM.sub(f"from repo_paths import {survival_var} as _acm_dir\n", text)
    text = ONEDRIVE_CV.sub(f"from repo_paths import {survival_var} as _cv_dir\n", text)

    for needle in (
        f"from repo_paths import {survival_var} as _acm_dir\n",
        f"from repo_paths import {survival_var} as _cv_dir\n",
        f"from repo_paths import {survival_var} as HERE\n",
    ):
        if needle in text and "_REPO_ROOT = Path.cwd().parent.parent" not in text:
            text = text.replace(needle, repo_paths_prefix() + needle)

    text = re.sub(
        r"metadata_dir \+ '\\\\mortality_df\.csv'",
        "metadata_dir / 'mortality_df.csv'",
        text,
    )
    text = re.sub(
        r"metadata_dir \+ '\\\\metadata\.csv'",
        "metadata_dir / 'metadata.csv'",
        text,
    )
    text = re.sub(
        r"pd\.read_csv\(feature_dir \+ '\\\\([^']+)'\)",
        r"pd.read_csv(feature_dir / '\1')",
        text,
    )
    return text


def patch_survival_first_cell(source: list[str], path: Path, is_acm: bool) -> str:
    text = "".join(source)
    if "from repo_paths import FEATURE_METADATA" in text:
        return patch_paths_in_text(text, "SURVIVAL_ACM" if is_acm else "SURVIVAL_CV")

    family = family_from_name(path.name)
    fdir = feature_dir_expr(family)
    survival_import = "SURVIVAL_ACM" if is_acm else "SURVIVAL_CV"

    text = re.sub(
        r"ROOT_DIR = Path\.cwd\(\)\.parent\.parent\n\n"
        r"feature_dir = ROOT_DIR[^\n]+\n"
        r"metadata_dir = ROOT_DIR[^\n]+\n\n?",
        "",
        text,
    )
    text = re.sub(
        r"feature_dir = r'c:\\\\Users\\\\georg\\\\OneDrive[^']+'\n"
        r"metadata_dir = r'c:\\\\Users\\\\georg\\\\OneDrive[^']+'\n\n?",
        "",
        text,
    )
    text = re.sub(r"from pathlib import Path\n\n", "", text)
    if "import sys\n" not in text:
        text = "import sys\n" + text

    block = (
        f"from pathlib import Path\n\n"
        f"_REPO_ROOT = Path.cwd().parent.parent\n"
        f"sys.path.insert(0, str(_REPO_ROOT))\n"
        f"from repo_paths import FEATURE_METADATA, {fdir}, {survival_import}\n\n"
        f"feature_dir = {fdir}\n"
        f"metadata_dir = FEATURE_METADATA\n\n"
    )

    m = re.search(r"\n(N_BOOT|ACC_FAMILY)", text)
    if m:
        text = text[: m.start() + 1] + block + text[m.start() + 1 :]
    else:
        text = block + text

    return patch_paths_in_text(text, survival_import)


def patch_ph_assumptions_first_cell(source: list[str], survival_var: str) -> str:
    text = "".join(source)
    if "feature_dir_physionet = FEATURE_PHYSIONET" in text:
        return patch_paths_in_text(text, survival_var)

    new = re.sub(
        r'feature_dir_physionet = Path\(r"C:\\Users\\georg\\OneDrive[^"]+"\)\n'
        r'feature_dir_raw = Path\(r"C:\\Users\\georg\\OneDrive[^"]+"\)\n'
        r'metadata_dir = Path\(r"C:\\Users\\georg\\OneDrive[^"]+"\)\n',
        "feature_dir_physionet = FEATURE_PHYSIONET\n"
        "feature_dir_raw = FEATURE_RAW_ACC_OUTPUT\n"
        "metadata_dir = FEATURE_METADATA\n",
        text,
    )
    new = re.sub(
        r'HERE = Path\(r"C:\\Users\\georg\\OneDrive[^"]+"\)\n',
        f"from repo_paths import {survival_var} as HERE\n",
        new,
    )
    if new != text:
        if "from repo_paths import FEATURE_METADATA" not in new:
            insert = (
                repo_paths_prefix()
                + "from repo_paths import FEATURE_METADATA, FEATURE_PHYSIONET, FEATURE_RAW_ACC_OUTPUT\n\n"
            )
            new = re.sub(
                r"(import sys\n)?from pathlib import Path\n\n",
                insert,
                new,
                count=1,
            )
        text = new
    return patch_paths_in_text(text, survival_var)


def patch_notebook(path: Path) -> bool:
    is_acm = path.parent.name == "acm"
    survival_var = "SURVIVAL_ACM" if is_acm else "SURVIVAL_CV"
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = False

    for i, cell in enumerate(data.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", [])
        if isinstance(src, str):
            src = [src]
        old = "".join(src)

        if path.name.startswith("survival_") and i == 0:
            new = patch_survival_first_cell(src, path, is_acm)
        elif path.name.startswith("ph_assumptions") and i == 0:
            new = patch_ph_assumptions_first_cell(src, survival_var)
        else:
            new = patch_paths_in_text(old, survival_var)

        if new != old:
            cell["source"] = [new]
            changed = True

    if changed:
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main() -> None:
    paths = (
        list((REPO / "survival" / "acm").glob("survival_*.ipynb"))
        + list((REPO / "survival" / "cv").glob("survival_*.ipynb"))
        + list((REPO / "survival" / "acm").glob("ph_assumptions_*.ipynb"))
        + list((REPO / "survival" / "cv").glob("ph_assumptions_*.ipynb"))
    )
    for p in paths:
        if patch_notebook(p):
            print("patched", p.relative_to(REPO))


if __name__ == "__main__":
    main()