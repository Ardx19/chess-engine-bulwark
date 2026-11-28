"""Bulwark n4x on one Kaggle GPU: N4 continued from its step-300000 checkpoint to 600k steps (scripts/gpu_queue.sh n4x).

Inputs (kernel-metadata.json): the bulwark-match dataset (bulwark.bundle), the outputs of bulwark-data-lc0-s0..s4
(the 1.5B-position dataset) and of bulwark-train-n4 (its ckpt/run-n4/step-300000.pt). If an earlier version of this
kernel is attached too, training resumes from its ckpt/run-n4x. Checkpoints every 10 min; clean stop at STOP_AFTER_H.
Converted from kaggle/bulwark_train_n4.ipynb.
"""
import glob, json, os, shutil, signal, subprocess, threading, time

STOP_AFTER_H = 11.0
KILL_AFTER_H = 11.5
RUNS = "n4x"
CKPT_EVERY_S = 600
START = time.time()
WORK, TMP = "/kaggle/working", "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
print("CPUs:", os.cpu_count(), flush=True)

# Code
bundles = glob.glob("/kaggle/input/**/bulwark.bundle", recursive=True)
assert bundles, "attach the bulwark-match dataset"
CODE = f"{TMP}/bulwark"
sh(f"git clone -q '{bundles[0]}' {CODE} && cd {CODE} && git log --oneline -1")
sh(f"cd {CODE} && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j{os.cpu_count()} --target bulwark > /dev/null")
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "enable the GPU"

# Data: train linked, val/test copied and stripped of positions that also occur in train
found = {}
for f in glob.glob("/kaggle/input/**/bulwark_data/s*/training/*/s*-*.bin", recursive=True):
    found.setdefault((f.split("/")[-2], f.split("/")[-1]), f)
sessions = sorted({n.split("-")[0] for _, n in found})
print("sessions:", sessions, flush=True)
assert sessions == ["s0", "s1", "s2", "s3", "s4"], "attach the outputs of all five data notebooks"
DATA = f"{CODE}/data/training"
shutil.rmtree(DATA, ignore_errors=True)
for split in ("train", "val", "test"):
    os.makedirs(f"{DATA}/{split}")
for (split, name), f in sorted(found.items()):
    (os.symlink if split == "train" else shutil.copyfile)(f, f"{DATA}/{split}/{name}")
sh(f"cd {CODE} && python3 -m pipeline.check_splits --training {DATA} --drop-overlap | grep -E 'records|overlap_with_train'")

# Restore: an earlier n4x version's output if attached, else seed run-n4x with N4's step-300000 checkpoint
prev = [d for d in glob.glob("/kaggle/input/**/ckpt/run-n4x", recursive=True) if glob.glob(f"{d}/step-*.pt")]
if prev:
    root = os.path.dirname(os.path.dirname(max(prev, key=lambda d: max(int(p.rsplit('-', 1)[1].split('.')[0]) for p in glob.glob(f"{d}/step-*.pt")))))
    print("resuming n4x from", root, flush=True)
    for sub in ("ckpt", "nets", "logs"):
        if os.path.isdir(f"{root}/{sub}"):
            shutil.copytree(f"{root}/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)
else:
    seed = glob.glob("/kaggle/input/**/ckpt/run-n4/step-300000.pt", recursive=True)
    assert seed, "attach the output of bulwark-train-n4"
    os.makedirs(f"{WORK}/ckpt/run-n4x", exist_ok=True)
    shutil.copyfile(seed[0], f"{WORK}/ckpt/run-n4x/step-300000.pt")
    shutil.copyfile(os.path.join(os.path.dirname(seed[0]), "config.yaml"), f"{WORK}/ckpt/run-n4x/config.yaml")
    print("seeded run-n4x from", seed[0], flush=True)

# Train
env = dict(os.environ, DATA=DATA, CKPT=f"{WORK}/ckpt", NETS=f"{WORK}/nets", LOGS=f"{WORK}/logs",
           GPU_MEM_FRACTION="0.9", TORCH_THREADS="2", LOADER_WORKERS=str(max(1, os.cpu_count() - 1)),
           TRAIN_STOP_AT=str(int(START + STOP_AFTER_H * 3600)), RUNS=RUNS, CKPT_EVERY_S=str(CKPT_EVERY_S),
           PYTHONUSERBASE=os.path.expanduser("~/.local"))
p = subprocess.Popen(["bash", "scripts/gpu_queue.sh"], cwd=CODE, env=env, start_new_session=True,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def watchdog():
    while p.poll() is None:
        if time.time() > START + KILL_AFTER_H * 3600:
            print(f"[watchdog] still running after {KILL_AFTER_H} h: stopping", flush=True)
            subprocess.run("pkill -TERM -f 'nnue.train'", shell=True)
            time.sleep(60)
            if p.poll() is None:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            return
        time.sleep(10)


threading.Thread(target=watchdog, daemon=True).start()
for line in p.stdout:
    print(line, end="", flush=True)
print("queue exit code", p.wait(), flush=True)

# Report
m = f"{WORK}/ckpt/run-n4x/metrics.jsonl"
vals = [json.loads(l) for l in open(m)] if os.path.exists(m) else []
vl = [(v["step"], v["val_logloss"]) for v in vals if "val_logloss" in v]
print("n4x", "DONE" if os.path.exists(f"{WORK}/ckpt/run-n4x/DONE") else "NOT DONE", "last val", vl[-3:] if vl else "-")
for f in sorted(glob.glob(f"{WORK}/logs/*.log")):
    for line in open(f):
        if line.startswith("verifynet"):
            print(os.path.basename(f), line.strip())
if os.path.exists(f"{WORK}/logs/evaluate.json"):
    print(open(f"{WORK}/logs/evaluate.json").read())
for d in glob.glob(f"{WORK}/ckpt/run-n4x"):   # keep the output small: the seed copy is not needed any more
    s = sorted(glob.glob(f"{d}/step-*.pt"), key=lambda x: int(x.rsplit('-', 1)[1].split('.')[0]))
    for x in s[:-1]:
        os.remove(x)
