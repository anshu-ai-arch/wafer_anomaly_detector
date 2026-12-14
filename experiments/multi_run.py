"""Run several agent_eval configurations one after another in one Kaggle session.
Each run gets its own output folder; a failed run does not stop the others.

    --preset=sem_models | sem_shots | wm_shots"""
import os, shutil, subprocess, sys, time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = "/kaggle/tmp/hf"  # model weights go to the temp disk, not the output folder
ARMS3 = "--arms=V1:1:0:0:full,V2:1:1:0:full,V4:1:1:2:full"
PRESETS = {
    "sem_models": [
        ("qwen3.5-2b", ["--dataset=carinthia_s", "--model=Qwen/Qwen3.5-2B", ARMS3, "--explain=0"]),
        ("internvl3.5-4b", ["--dataset=carinthia_s", "--model=OpenGVLab/InternVL3_5-4B-HF", ARMS3, "--explain=0"]),
        ("qwen3.5-9b", ["--dataset=carinthia_s", "--model=Qwen/Qwen3.5-9B", ARMS3, "--explain=0", "--split-gpus"]),
    ],
    "sem_shots": [(f"shots{k}", ["--dataset=carinthia_s", f"--shots={k}", "--arms=V2:1:1:0:full,V4:1:1:2:full", "--explain=0"]) for k in (1, 2, 10)],
    "sem_crop": [(f"shots{k}", ["--dataset=carinthia_s", f"--shots={k}", "--arms=V2c:1:1:0:full:crop,V5:1:1:2:full:crop", "--explain=0"]) for k in (1, 5)],
    "wm_shots": [(f"shots{k}", ["--dataset=wm811k", f"--shots={k}", "--arms=V4:1:1:3:denoised", "--explain=0"]) for k in (1, 2, 10)],
}
preset = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--preset="))
smoke = ["--smoke"] if "--smoke" in sys.argv else []
for tag, args in PRESETS[preset]:
    os.makedirs(tag, exist_ok=True)
    t = time.time()
    print(f"\n===== {tag}: {args}; free disk {shutil.disk_usage('/kaggle/tmp').free / 1e9:.0f} GB", flush=True)
    rc = subprocess.run([sys.executable, os.path.join(SRC, "experiments", "agent_eval.py")] + args + smoke, cwd=tag,
                        env={**os.environ, "PYTHONPATH": SRC}).returncode
    print(f"===== {tag}: exit {rc} after {time.time() - t:.0f}s", flush=True)
    shutil.rmtree("/kaggle/tmp/hf/hub", ignore_errors=True)  # free the disk for the next model
