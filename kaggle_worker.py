"""Stage a private Kaggle notebook, or launch its two sampling workers."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from threading import Thread
import time


JOBS = ("mdlm_T1024_s2", "fb_T1024_s2", "remdm-loop_T1024_eta0.02_s2")
SOURCE_FILES = ("jobs.py", "model.py", "sample.py", "samplers.py", "kaggle_worker.py")
SOURCE_DIR = PurePosixPath("/tmp/remdm-repro")
WORKING = Path("/kaggle/working")
BATCH_SIZE = 16
SESSION_MINUTES = 690


def restore_shards(inputs, output):
    restored = 0
    for job in JOBS:
        for source in sorted(inputs.glob(f"**/samples/{job}/shard_[0-9][0-9][0-9][0-9][0-9].pt")):
            target = output / "samples" / job / source.name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
            restored += 1
    return restored


def stream_worker(gpu, proc, log):
    with proc.stdout:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[GPU {gpu}] {line}", end="", flush=True)


def run():
    import torch
    from huggingface_hub import hf_hub_download

    deadline = time.monotonic() + SESSION_MINUTES * 60
    devices = [torch.cuda.get_device_name(gpu) for gpu in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("T4" not in name for name in devices):
        raise RuntimeError(f"Expected two T4 GPUs, found {devices}")
    print(f"Detected CUDA devices: {devices}; batch size {BATCH_SIZE} per GPU", flush=True)

    output = WORKING / "runs"
    print(f"Restored {restore_shards(Path('/kaggle/input'), output)} finished shards", flush=True)
    hf_hub_download("kuleshov-group/mdlm-owt", "model.safetensors")
    minutes_left = (deadline - time.monotonic()) / 60
    if minutes_left <= 0:
        raise RuntimeError("No sampling time remains after setup")

    workers = []
    with ExitStack() as stack:
        for gpu in range(len(devices)):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), REMDM_OUT=str(output))
            command = [sys.executable, "-u", str(SOURCE_DIR / "sample.py"), "--no-supervise",
                       "--worker", f"{gpu}/{len(devices)}", "--batch-size", str(BATCH_SIZE),
                       "--max-minutes", str(minutes_left), "--only", *JOBS]
            log = stack.enter_context((WORKING / f"w{gpu}.log").open("w", encoding="utf-8"))
            proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            stack.callback(proc.terminate)
            reader = Thread(target=stream_worker, args=(gpu, proc, log))
            reader.start()
            workers.append((proc, reader))
        exit_codes = []
        for proc, reader in workers:
            exit_codes.append(proc.wait())
            reader.join()

    shard_counts = {job: len(list((output / "samples" / job).glob("shard_*.pt"))) for job in JOBS}
    summary = {"devices": devices, "batch_size": BATCH_SIZE, "exit_codes": exit_codes,
               "shards": shard_counts}
    (WORKING / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)
    if all(exit_codes):
        raise RuntimeError(f"Both sampling workers failed: {exit_codes}")
    if any(exit_codes):
        print("A sampling worker failed. See its log; finished shards are in the output.", flush=True)


def code_cell(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


def stage(folder, owner, title):
    repo = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            f"# {title}\n", f"\nSampler source snapshot: `{revision}`.\n",
            "\nRuns the three second-seed jobs with one fp16 worker per T4. "
            "Attach the previous session's output to restore completed shards.\n",
        ]},
        code_cell(f"from pathlib import Path\nPath({str(SOURCE_DIR)!r}).mkdir(exist_ok=True)\n"),
    ]
    for filename in SOURCE_FILES:
        source = (repo / filename).read_text(encoding="utf-8")
        cells.append(code_cell(f"%%writefile {SOURCE_DIR / filename}\n{source}"))
    cells.append(code_cell(
        "import subprocess, sys\n"
        f"subprocess.run([sys.executable, '-u', {str(SOURCE_DIR / 'kaggle_worker.py')!r}, 'run'], check=True)\n"
    ))
    notebook = {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3",
    }}, "nbformat": 4, "nbformat_minor": 4}
    slug = title.lower().replace(" ", "-")
    filename = f"{slug}.ipynb"
    metadata = {"id": f"{owner}/{slug}", "title": title, "code_file": filename,
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in ((filename, notebook), ("kernel-metadata.json", metadata)):
        (folder / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_parser = commands.add_parser("stage", help="build the notebook and Kaggle metadata")
    stage_parser.add_argument("folder", type=Path)
    stage_parser.add_argument("--owner", required=True, help="Kaggle username")
    stage_parser.add_argument("--title", default="ReMDM Second Seed T4x2")
    commands.add_parser("run", help="launch both workers inside Kaggle")
    args = parser.parse_args()
    if args.command == "run":
        run()
    else:
        stage(args.folder, args.owner, args.title)


if __name__ == "__main__":
    main()
