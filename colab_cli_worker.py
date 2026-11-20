"""Run the sampling worker on a Colab VM, driven from this PC by the Colab CLI.

A Colab VM is reclaimed about 25 minutes after its kernel goes idle, so this
script keeps a heartbeat cell running in the kernel for as long as the worker
runs. Every 10 minutes it downloads finished shards into <out>/samples. When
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
DOWNLOAD_EVERY = 600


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


HEARTBEAT = f"""import subprocess, time
def last():
    return subprocess.run(['tail', '-n', '1', '{ROUT}/logs/worker.log'], capture_output=True, text=True).stdout.strip()
while subprocess.run(['pgrep', '-f', 'sample.py'], capture_output=True).returncode == 0:
    print('heartbeat |', last(), flush=True)
    time.sleep(300)
print('worker exited |', last(), flush=True)
"""


def download(session):
    """Fetch shards not downloaded yet; mark them downloaded only after extraction."""
    out = cell(session, f"""%%bash
cd {ROUT} && find samples -name '*.pt' | sort | comm -23 - <(sort -u downloaded.txt) > /content/new.txt
n=$(wc -l < /content/new.txt); [ $n -gt 0 ] && tar -cf /content/bundle.tar -T /content/new.txt; echo NEW $n
""")
    n = int(out.split("NEW")[-1].split()[0]) if "NEW" in out else 0
    if n == 0:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "bundle.tar"
        colab("download", "-s", session, "/content/bundle.tar", str(t))
        with tarfile.open(t) as tf:
            tf.extractall(out_dir(), filter="data")
    cell(session, f"%%bash\ncat /content/new.txt >> {ROUT}/downloaded.txt\n")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="remdm")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--jobs", nargs="*", default=COLAB_JOBS)
    args = ap.parse_args()
    s = args.session
    while True:
        if not alive(s):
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
        last_dl = time.time()
        while hb.poll() is None:
            time.sleep(15)
            if time.time() - last_dl > DOWNLOAD_EVERY:
                last_dl = time.time()
                try:
                    log(f"downloaded {download(s)} shards")
                except Exception as e:  # a failed download is retried next round
                    log(f"download failed: {e}")
        with open(hb_log, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            text = f.read()
        print(text[-500:].strip())
        if not alive(s):
            log("session lost; starting a new one")
            continue
        log(f"downloaded {download(s)} shards")
        if "worker exited" in text:
            log("worker finished; stopping the session")
            print(colab("stop", "-s", s))
            return
        log("heartbeat connection dropped; restarting the kernel (the worker keeps running)")
        colab("restart-kernel", "-s", s)


if __name__ == "__main__":
    main()
