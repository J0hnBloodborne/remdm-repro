"""Run the sampling worker on a Colab VM, driven from this PC by the Colab CLI.

A Colab VM is reclaimed about 25 minutes after its kernel goes idle, so this
script keeps a heartbeat cell running in the kernel for as long as the worker
runs. Every 5 minutes it downloads finished shards into <out>/samples. When
the VM is lost it starts a new one, uploads the shards it already has (so they
are not computed again) and starts the worker again. Stop it with Ctrl+C; the
VM keeps running until it goes idle, or stop it with `colab stop -s <name>`.

Needs the Colab CLI (pip install google-colab-cli, Python >= 3.12), logged in
once. Set COLAB_CLI to the colab executable if it is not on PATH.

  python colab_cli_worker.py                     # Colab's jobs (see README)
  python colab_cli_worker.py --jobs mdlm_T128 ar
"""
import argparse
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

COLAB = os.environ.get("COLAB_CLI", "colab")
ENV = {**os.environ, "MSYS_NO_PATHCONV": "1"}  # Git Bash must not rewrite /content paths
HERE = Path(__file__).parent
REPO, ROUT = "/content/remdm", "/content/runs"
COLAB_JOBS = ["mdlm_T128", "mdlm_T512", "fb_T128", "fb_T512",
              "remdm-cap_T128_eta0.04", "remdm-cap_T512_eta0.04", "ar"]


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}", flush=True)


def colab(*args, stdin=None, timeout=300):
    r = subprocess.run([COLAB, *args], input=stdin, capture_output=True, text=True,
                       timeout=timeout, env=ENV, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def cell(session, code, timeout=300):
    return colab("exec", "-s", session, "--timeout", str(timeout), stdin=code, timeout=timeout + 60)


def alive(session):
    return f"[{session}]" in colab("sessions")


def out_dir():
    return Path(os.environ.get("REMDM_OUT", HERE / "runs"))


def upload_tar(session, paths, root, remote):
    """Pack local paths (relative to root) into one tar and upload it."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "up.tar"
        with tarfile.open(t, "w") as tf:
            for p in paths:
                tf.add(root / p, arcname=str(p).replace("\\", "/"))
        print(colab("upload", "-s", session, str(t), remote).strip())


def new_session(session, gpu, jobs):
    log(f"creating session {session} ({gpu})")
    print(colab("new", "-s", session, "--gpu", gpu, timeout=900).strip())
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "code.tar"
        subprocess.run(["git", "-C", str(HERE), "archive", "-o", str(t), "HEAD"], check=True)
        print(colab("upload", "-s", session, str(t), "/content/code.tar").strip())
    have = [p.relative_to(out_dir()) for j in jobs for p in (out_dir() / "samples" / j).glob("shard_*.pt")]
    if have:
        upload_tar(session, have, out_dir(), "/content/have.tar")
    print(cell(session, f"""%%bash
mkdir -p {REPO} {ROUT}/logs && tar -xf /content/code.tar -C {REPO}
touch {ROUT}/downloaded.txt
if [ -f /content/have.tar ]; then tar -xf /content/have.tar -C {ROUT} && tar -tf /content/have.tar >> {ROUT}/downloaded.txt; fi
pip install -q gdown omegaconf 2>&1 | tail -1
echo shards uploaded: $(tar -tf /content/have.tar 2>/dev/null | wc -l)
""", timeout=600).strip())


def start_worker(session, jobs, batch):
    # Popen in its own session: a %%bash cell with a background job never returned.
    print(cell(session, f"""import os, subprocess
if subprocess.run(['pgrep', '-f', 'sample.py'], capture_output=True).returncode == 0:
    print('worker already running')
else:
    subprocess.Popen(['python', '-u', 'sample.py', '--batch-size', '{batch}', '--only', *{jobs!r}],
                     cwd='{REPO}', env={{**os.environ, 'REMDM_OUT': '{ROUT}', 'HF_HOME': '/content/hf_cache'}},
                     stdin=subprocess.DEVNULL, stdout=open('{ROUT}/logs/worker.log', 'ab'),
                     stderr=subprocess.STDOUT, start_new_session=True)
    print('worker started')
""").strip())


# The heartbeat cell holds the kernel, so other cells cannot run beside it. It
# therefore packs new shards into /content/bundles/*.tar itself and prints their
# names; the driver fetches them with `colab download`, which needs no kernel.
HEARTBEAT = f"""import glob, os, subprocess, tarfile, time
R = '{ROUT}'
def last():
    return subprocess.run(['tail', '-n', '1', R + '/logs/worker.log'], capture_output=True, text=True).stdout.strip()
def bundle():
    done = set(open(R + '/downloaded.txt').read().split())
    new = sorted(p for p in (os.path.relpath(f, R) for f in glob.glob(R + '/samples/*/*.pt')) if p not in done)
    if not new:
        return
    os.makedirs('/content/bundles', exist_ok=True)
    name = '/content/bundles/' + time.strftime('%Y%m%d_%H%M%S') + '.tar'
    with tarfile.open(name + '.tmp', 'w') as tf:
        for p in new:
            tf.add(R + '/' + p, arcname=p)
    os.replace(name + '.tmp', name)
    with open(R + '/downloaded.txt', 'a') as f:
        f.write(''.join(p + chr(10) for p in new))
    print('BUNDLE', name, len(new), flush=True)
while subprocess.run(['pgrep', '-f', 'sample.py'], capture_output=True).returncode == 0:
    print('heartbeat |', last(), flush=True)
    bundle()
    time.sleep(300)
bundle()
print('worker exited |', last(), flush=True)
"""


def fetch(session, bundles):
    """Download and extract each remote bundle; return the ones that failed."""
    failed = []
    for b in bundles:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp) / "bundle.tar"
            try:
                colab("download", "-s", session, b, str(t))
                with tarfile.open(t) as tf:
                    n = len(tf.getmembers())
                    tf.extractall(out_dir(), filter="data")
                log(f"downloaded {b} ({n} shards)")
            except (OSError, tarfile.TarError, subprocess.TimeoutExpired) as e:  # missing or partial download
                log(f"download of {b} failed ({e}); will retry")
                failed.append(b)
    return failed


def new_bundles(hb_log, start):
    with open(hb_log, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        text = f.read()
    return text, [line.split()[1] for line in text.splitlines() if line.startswith("BUNDLE ")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="remdm")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--jobs", nargs="*", default=COLAB_JOBS)
    args = ap.parse_args()
    s = args.session
    pending = []  # bundles announced but not downloaded yet
    while True:
        if not alive(s):
            pending = []  # they were on the lost VM; the worker computes them again
            new_session(s, args.gpu, args.jobs)
        start_worker(s, args.jobs, args.batch_size)
        hb_log = out_dir() / "logs" / f"colab_{s}_heartbeat.log"
        hb_log.parent.mkdir(parents=True, exist_ok=True)
        with open(hb_log, "a", encoding="utf-8") as f:
            hb = subprocess.Popen([COLAB, "exec", "-s", s, "--timeout", "0"], stdin=subprocess.PIPE,
                                  stdout=f, stderr=subprocess.STDOUT, text=True, env=ENV,
                                  encoding="utf-8", errors="replace")
        start = hb_log.stat().st_size
        hb.stdin.write(HEARTBEAT)
        hb.stdin.close()
        seen = 0
        while hb.poll() is None:
            time.sleep(60)
            text, announced = new_bundles(hb_log, start)
            pending = fetch(s, pending + announced[seen:])
            seen = len(announced)
        text, announced = new_bundles(hb_log, start)
        print(text[-500:].strip())
        if not alive(s):
            log("session lost; starting a new one")
            continue
        pending = fetch(s, pending + announced[seen:])
        if "worker exited" in text:
            for _ in range(5):
                if not pending:
                    break
                pending = fetch(s, pending)
            if pending:
                log(f"not downloaded: {pending}; the session stays up, fetch them by hand")
                return
            log("worker finished; stopping the session")
            print(colab("stop", "-s", s))
            return
        log("heartbeat connection dropped; restarting the kernel (the worker keeps running)")
        colab("restart-kernel", "-s", s)


if __name__ == "__main__":
    main()
