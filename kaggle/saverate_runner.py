"""Bulwark save-rate games for one Kaggle CPU session: the engine defends the worse side of benchmark positions
against Stockfish 19 (scripts/saverate.py). Positions are split across sessions with --shard SESSION/SESSIONS.

Each entry of CONFIGS is one (tag, engine options, engine nodes, Stockfish nodes) setting; every setting plays the
same positions, so settings compare paired by position. Output: /kaggle/working/<tag>.s<SESSION>.jsonl (one game per
line). If an earlier version's output is attached, finished games are skipped (resume).
Merge on the laptop: cat results/kaggle_saverate/s*/<tag>.s*.jsonl > <tag>.jsonl; scripts/saverate_stats.py.

Input: the bulwark-match dataset (bulwark.bundle; the engine uses its embedded default net). Stockfish 19 and the 3-5 piece Syzygy tables
are downloaded (Internet on). Pushed by scripts/kaggle_match.sh with KIND=saverate, which fills in the parameters.
"""
import glob
import json
import os
import shutil
import subprocess
import time

# ---- parameters (scripts/kaggle_match.sh rewrites these lines) ----
SESSION = 0
SESSIONS = 5
HOURS = 3.0
CONC = 4
SET = "benchsets/calibration.epd"
CONFIGS = "[]"     # JSON: [{"tag": "cal-sf25k", "eopt": ["DefenseMode=false"], "enodes": 50000, "sfnodes": 25000}, ...]
# --------------------------------------------------------------------

START = time.time()
W = os.environ.get("MR_WORK", "/kaggle/working")
T = os.environ.get("MR_TMP", "/kaggle/temp_bw")
INPUT = os.environ.get("MR_INPUT", "/kaggle/input")
os.makedirs(T, exist_ok=True)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def find(name):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"{name} not found under {INPUT}")
    return hits[0]


print("CPUs:", os.cpu_count(), flush=True)
REPO = f"{T}/bulwark"
sh(f"git clone -q '{find('bulwark.bundle')}' {REPO} && cd {REPO} && git log --oneline -1")
sh(f"cd {REPO} && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j4 --target bulwark > /dev/null")
sh("python3 -c \"import chess\" 2>/dev/null || pip install -q chess")
SF = f"{T}/sf/stockfish/stockfish-linux-x86-64-universal"
if not os.path.exists(SF):
    os.makedirs(f"{T}/sf", exist_ok=True)
    sh(f"curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C {T}/sf")
TB = f"{T}/syzygy"
if len(glob.glob(f"{TB}/*.rtbw")) < 100:
    os.makedirs(TB, exist_ok=True)
    for kind in ("3-4-5-wdl", "3-4-5-dtz"):
        url = f"https://tablebase.lichess.ovh/tables/standard/{kind}/"
        sh(f"curl -sfL {url} | grep -o 'href=\"[^\"]*rtb[wz]\"' | sed 's/href=\"//;s/\"//' | "
           f"sed 's#^#{url}#' | xargs -P 8 -n 1 curl -sfL -O --output-dir {TB}")
print("tablebase WDL files:", len(glob.glob(f"{TB}/*.rtbw")), flush=True)

for cfg in json.loads(CONFIGS):
    out = f"{W}/{cfg['tag']}.s{SESSION}.jsonl"
    prev = [p for p in glob.glob(f"{INPUT}/**/{cfg['tag']}.s{SESSION}.jsonl", recursive=True)]
    if prev and not os.path.exists(out):
        shutil.copyfile(prev[0], out)
    left = HOURS * 3600 - (time.time() - START)
    if left < 300:
        print("time budget used; skipping", cfg["tag"], flush=True)
        continue
    eopts = " ".join(f"--eopt '{o}'" for o in cfg.get("eopt", []))
    lim = f"--etc {cfg['etc']}" if cfg.get("etc") else f"--enodes {cfg.get('enodes', 50000)}"
    cmd = (f"timeout {int(left - 120)} python3 -u {REPO}/scripts/saverate.py --set {REPO}/{SET} --engine {REPO}/build/bulwark "
           f"{eopts} {lim} --sf {SF} --sfnodes {cfg['sfnodes']} --syzygy {TB} --concurrency {CONC} "
           f"--shard {SESSION}/{SESSIONS} --out {out}")
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    n = sum(1 for _ in open(out)) if os.path.exists(out) else 0
    saved = sum(json.loads(l)["saved"] for l in open(out)) if n else 0
    print(f"== {cfg['tag']}: {n} games, saved {saved} (exit {r.returncode}, {(time.time() - START) / 60:.0f} min)", flush=True)
print("DONE", flush=True)
