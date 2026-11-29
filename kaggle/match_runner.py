"""Bulwark match runner for one Kaggle CPU session (no GPU): engine A vs engine B, same binary, only EvalFile differs,
or (NEW_TUNE set) a second build whose src/tune.h defaults are patched, e.g. "LmrBase=81 LmrDiv=244", vs the plain build.

Plays chunks of game pairs with fastchess until HOURS is used up, each chunk with its own opening seed, and writes the
summed pentanomial counts to /kaggle/working/results.json after every chunk, so a session that ends early keeps all
finished games. Several sessions (different SESSION values) are merged on the laptop with scripts/merge_penta.py.

Input: the bulwark-match dataset (bulwark.bundle, the .nnue files, 8moves_v3.pgn, fastchess.bin).
Pushed by scripts/kaggle_match.sh, which fills in the parameters below.
"""
import glob
import json
import os
import re
import subprocess
import time

# ---- parameters (scripts/kaggle_match.sh rewrites these lines) ----
SESSION = 0
HOURS = 3.0
CONC = 3
TC = "8+0.08"
NEW = "net-fcab4618.nnue"
BASE = "net-d4c4338d.nnue"
NEW_TUNE = ""                  # "Name=value ..." patched into src/tune.h for the new engine (empty: same binary)
SF_ELO = 0                     # > 0: the base engine is Stockfish 19 with UCI_LimitStrength at this UCI_Elo (gauntlet)
ROUNDS_PER_CHUNK = 9           # 18 games per chunk
FIRST_CHUNK_EST_S = 600        # time budget assumed for the first chunk
# --------------------------------------------------------------------

START = time.time()
W = os.environ.get("MR_WORK", "/kaggle/working")
T = os.environ.get("MR_TMP", "/kaggle/temp_bw")
INPUT = os.environ.get("MR_INPUT", "/kaggle/input")
os.makedirs(T, exist_ok=True)


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, text=True, **kw)


def find(name):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"{name} not found under {INPUT}")
    return hits[0]


print("CPUs:", os.cpu_count(), flush=True)
sh(f"git clone -q '{find('bulwark.bundle')}' {T}/bulwark && cd {T}/bulwark && git log --oneline -1")
sh(f"cd {T}/bulwark && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j4 --target bulwark > /dev/null")
ENGINE = f"{T}/bulwark/build/bulwark"
NEW_ENGINE = ENGINE
if NEW_TUNE:
    sh(f"cp -r {T}/bulwark {T}/bulwark-new && rm -rf {T}/bulwark-new/build")
    src = open(f"{T}/bulwark-new/src/tune.h").read()
    for kv in NEW_TUNE.split():
        k, v = kv.split("=")
        src, n = re.subn(rf"X\({k}, -?\d+,", f"X({k}, {int(v)},", src)
        assert n == 1, k
    open(f"{T}/bulwark-new/src/tune.h", "w").write(src)
    sh(f"cd {T}/bulwark-new && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j4 --target bulwark > /dev/null")
    NEW_ENGINE = f"{T}/bulwark-new/build/bulwark"
FC = f"{T}/fastchess"
sh(f"cp '{find('fastchess.bin')}' {FC} && chmod +x {FC}")
if subprocess.run(f"{FC} -version", shell=True, capture_output=True).returncode != 0:   # rebuild if it will not run
    sh(f"git clone -q --depth 1 https://github.com/Disservin/fastchess {T}/fc && make -C {T}/fc -j4 > /dev/null && cp {T}/fc/fastchess {FC}")
NEW_P, BOOK = find(NEW), find("8moves_v3.pgn")
BASE_P = find(BASE) if not SF_ELO else ""
BASE_ENGINE, BASE_OPTS = ENGINE, [f"option.EvalFile={BASE_P}"]
if SF_ELO:
    BASE_ENGINE = f"{T}/sf/stockfish/stockfish-linux-x86-64-universal"
    if not os.path.exists(BASE_ENGINE):
        os.makedirs(f"{T}/sf", exist_ok=True)
        sh(f"curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C {T}/sf")
    BASE_OPTS = ["option.UCI_LimitStrength=true", f"option.UCI_Elo={SF_ELO}"]
nps = {}
for name, p, e in (("new", NEW_P, NEW_ENGINE), ("base", BASE_P, ENGINE)):
    out = subprocess.run(f"printf 'setoption name EvalFile value {p}\\nbench 12\\nquit\\n' | {e}", shell=True,
                         capture_output=True, text=True).stdout
    m = re.search(r"Nodes/second: (\d+)", out)
    nps[name] = int(m.group(1)) if m else None
print("nps", nps, flush=True)

penta = [0, 0, 0, 0, 0]
res = {"session": SESSION, "tc": TC, "conc": CONC, "new": NEW, "base": f"stockfish UCI_Elo {SF_ELO}" if SF_ELO else BASE, "new_tune": NEW_TUNE, "nps": nps, "chunks": 0,
       "penta": penta, "time_losses": 0, "cpus": os.cpu_count()}
chunk_s = []
while True:
    left = HOURS * 3600 - (time.time() - START)
    est = max(chunk_s) if chunk_s else FIRST_CHUNK_EST_S
    if left < est * 1.1:
        break
    seed = SESSION * 100003 + res["chunks"] + 1
    pgn = f"{T}/chunk.pgn"
    if os.path.exists(pgn):
        os.remove(pgn)
    t0 = time.time()
    out = subprocess.run(
        [FC, "-engine", f"cmd={NEW_ENGINE}", "name=new", f"option.EvalFile={NEW_P}",
         "-engine", f"cmd={BASE_ENGINE}", "name=base", *BASE_OPTS,
         "-each", f"tc={TC}", "option.Hash=16", "option.Threads=1",
         "-openings", f"file={BOOK}", "format=pgn", "order=random", "-srand", str(seed),
         "-repeat", "-games", "2", "-rounds", str(ROUNDS_PER_CHUNK), "-concurrency", str(CONC),
         "-resign", "movecount=3", "score=600", "-draw", "movenumber=40", "movecount=8", "score=10",
         "-maxmoves", "250", "-pgnout", f"file={pgn}", "-report", "penta=true"],
        capture_output=True, text=True).stdout
    chunk_s.append(time.time() - t0)
    m = re.findall(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]", out)
    if not m:
        print(out[-2000:], flush=True)
        raise SystemExit("no pentanomial line in fastchess output")
    for i, v in enumerate(m[-1]):
        penta[i] += int(v)
    res["time_losses"] += open(pgn).read().count('Termination "time forfeit"')
    res["chunks"] += 1
    res["minutes"] = round((time.time() - START) / 60, 1)
    with open(f"{W}/results.json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(f"{W}/results.json.tmp", f"{W}/results.json")
    print(f"chunk {res['chunks']} ({chunk_s[-1] / 60:.1f} min): penta {penta}, pairs {sum(penta)}, "
          f"time losses {res['time_losses']}", flush=True)
print("DONE", json.dumps(res), flush=True)
