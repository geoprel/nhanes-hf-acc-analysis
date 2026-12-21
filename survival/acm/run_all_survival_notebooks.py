# """Execute all survival_*.ipynb notebooks sequentially with the survival conda env.

# Writes per-notebook logs under results/batch_logs/ and a summary JSON.
# """
# from __future__ import annotations

# import json
# import sys
# import time
# import traceback
# from datetime import datetime, timezone
# from pathlib import Path

# import nbformat
# from nbclient import NotebookClient

# HERE = Path(__file__).resolve().parent
# LOG_DIR = HERE / "results" / "batch_logs"
# KERNEL = "survival"  # miniforge envs/survival with lifelines
# TIMEOUT = None  # no cell timeout; bootstraps are long


# def main():
#     LOG_DIR.mkdir(parents=True, exist_ok=True)
#     notebooks = sorted(HERE.glob("survival_*.ipynb"))
#     if not notebooks:
#         print("No survival_*.ipynb found", file=sys.stderr)
#         sys.exit(1)

#     stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
#     summary_path = LOG_DIR / f"batch_summary_{stamp}.json"
#     summary = {"started_utc": stamp, "notebooks": []}

#     print(f"Batch start: {len(notebooks)} notebooks", flush=True)
#     print(f"Logs: {LOG_DIR}", flush=True)

#     for nb_path in notebooks:
#         entry = {
#             "notebook": nb_path.name,
#             "started_utc": datetime.now(timezone.utc).isoformat(),
#             "status": "running",
#         }
#         log_path = LOG_DIR / f"{nb_path.stem}_{stamp}.log"
#         print(f"\n=== {nb_path.name} ===", flush=True)
#         t0 = time.perf_counter()
#         try:
#             nb = nbformat.read(nb_path, as_version=4)
#             client = NotebookClient(
#                 nb,
#                 timeout=TIMEOUT,
#                 kernel_name=KERNEL,
#                 resources={"metadata": {"path": str(HERE)}},
#             )
#             # Capture stdout/stderr from execute into log via redirect
#             with log_path.open("w", encoding="utf-8") as logf:
#                 logf.write(f"Executing {nb_path.name}\n")
#                 logf.flush()
#                 client.execute(cwd=str(HERE))
#             # persist executed notebook (keeps outputs / results_io side effects already on disk)
#             nbformat.write(nb, nb_path)
#             elapsed = time.perf_counter() - t0
#             entry.update(
#                 status="ok",
#                 elapsed_sec=round(elapsed, 1),
#                 finished_utc=datetime.now(timezone.utc).isoformat(),
#                 log=str(log_path),
#             )
#             print(f"OK {nb_path.name} in {elapsed/60:.1f} min", flush=True)
#         except Exception as exc:
#             elapsed = time.perf_counter() - t0
#             err = traceback.format_exc()
#             with log_path.open("a", encoding="utf-8") as logf:
#                 logf.write("\n\nFAILED\n")
#                 logf.write(err)
#             entry.update(
#                 status="failed",
#                 error=str(exc),
#                 elapsed_sec=round(elapsed, 1),
#                 finished_utc=datetime.now(timezone.utc).isoformat(),
#                 log=str(log_path),
#             )
#             print(f"FAILED {nb_path.name}: {exc}", flush=True)
#             # continue to next notebook
#         summary["notebooks"].append(entry)
#         summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

#     summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
#     n_ok = sum(1 for e in summary["notebooks"] if e["status"] == "ok")
#     n_fail = sum(1 for e in summary["notebooks"] if e["status"] == "failed")
#     summary["n_ok"] = n_ok
#     summary["n_failed"] = n_fail
#     summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
#     print(f"\nBatch done: {n_ok} ok, {n_fail} failed. Summary: {summary_path}", flush=True)
#     sys.exit(1 if n_fail else 0)


# if __name__ == "__main__":
#     main()



"""Execute all survival_*.ipynb notebooks sequentially.

Notebooks run with the same Python that runs this script, so activate the
conda env first. No registered Jupyter kernel is needed.

Writes per-notebook logs under results/batch_logs/ and a summary JSON.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "results" / "batch_logs"
KERNEL = "current-env"  # temporary kernel, built from sys.executable
TIMEOUT = None  # no cell timeout; bootstraps are long


def current_env_kernel(spec_root: str) -> KernelManager:
    """Kernel manager pinned to sys.executable, ignoring installed kernelspecs."""
    spec_dir = Path(spec_root) / KERNEL
    spec_dir.mkdir(exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": KERNEL,
        "language": "python",
    }
    (spec_dir / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
    return KernelManager(
        kernel_name=KERNEL,
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[spec_root]),
    )


def execute_notebook(nb) -> None:
    with tempfile.TemporaryDirectory() as spec_root:
        km = current_env_kernel(spec_root)
        client = NotebookClient(
            nb,
            km=km,
            timeout=TIMEOUT,
            resources={"metadata": {"path": str(HERE)}},
        )
        try:
            client.execute(cwd=str(HERE))
        finally:
            # we supplied km, so nbclient leaves shutdown to us
            if client.kc is not None:
                client.kc.stop_channels()
            if km.has_kernel:
                km.shutdown_kernel(now=True)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    notebooks = sorted(HERE.glob("survival_*.ipynb"))
    if not notebooks:
        print("No survival_*.ipynb found", file=sys.stderr)
        sys.exit(1)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = LOG_DIR / f"batch_summary_{stamp}.json"
    summary = {"started_utc": stamp, "notebooks": []}

    print(f"Batch start: {len(notebooks)} notebooks", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    print(f"Logs: {LOG_DIR}", flush=True)

    for nb_path in notebooks:
        entry = {
            "notebook": nb_path.name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
        }
        log_path = LOG_DIR / f"{nb_path.stem}_{stamp}.log"
        print(f"\n=== {nb_path.name} ===", flush=True)
        t0 = time.perf_counter()
        try:
            nb = nbformat.read(nb_path, as_version=4)
            # Capture stdout/stderr from execute into log via redirect
            with log_path.open("w", encoding="utf-8") as logf:
                logf.write(f"Executing {nb_path.name}\n")
                logf.flush()
                execute_notebook(nb)
            # persist executed notebook (keeps outputs / results_io side effects already on disk)
            nbformat.write(nb, nb_path)
            elapsed = time.perf_counter() - t0
            entry.update(
                status="ok",
                elapsed_sec=round(elapsed, 1),
                finished_utc=datetime.now(timezone.utc).isoformat(),
                log=str(log_path),
            )
            print(f"OK {nb_path.name} in {elapsed/60:.1f} min", flush=True)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            err = traceback.format_exc()
            with log_path.open("a", encoding="utf-8") as logf:
                logf.write("\n\nFAILED\n")
                logf.write(err)
            entry.update(
                status="failed",
                error=str(exc),
                elapsed_sec=round(elapsed, 1),
                finished_utc=datetime.now(timezone.utc).isoformat(),
                log=str(log_path),
            )
            print(f"FAILED {nb_path.name}: {exc}", flush=True)
            # continue to next notebook
        summary["notebooks"].append(entry)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    n_ok = sum(1 for e in summary["notebooks"] if e["status"] == "ok")
    n_fail = sum(1 for e in summary["notebooks"] if e["status"] == "failed")
    summary["n_ok"] = n_ok
    summary["n_failed"] = n_fail
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBatch done: {n_ok} ok, {n_fail} failed. Summary: {summary_path}", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()