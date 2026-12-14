"""Run an experiment script on a Kaggle GPU from this machine.

Bundles the `specagent/` package and the experiment script into one
self-contained Kaggle script kernel, pushes it, waits, and downloads the
output folder. Raw data never comes back: experiments keep data under
/kaggle/tmp and write only results to /kaggle/working.

    python tools/kaggle_run.py experiments/phase1_baselines.py \
        --name specagent-p1-baselines --datasets qingyi/wm811k-wafer-map \
        --out results/phase1 [--script-args=--smoke]
"""
import argparse, base64, io, json, pathlib, shlex, subprocess, sys, time, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER = '''import base64, io, os, runpy, shutil, sys, zipfile
SRC = "/kaggle/tmp/_src"
os.makedirs(SRC, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(SRC)
sys.path.insert(0, SRC)
os.chdir("/kaggle/working")
sys.argv = [SCRIPT] + ARGS
runpy.run_path(os.path.join(SRC, SCRIPT), run_name="__main__")
'''


def sh(*cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    text = "\n".join(l for l in (out.stdout + out.stderr).splitlines() if "outdated" not in l)
    return out.returncode, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--name", required=True)
    ap.add_argument("--user", default="anshutiwari70")
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--kernels", nargs="*", default=[], help="other kernels whose output to attach")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--script-args", default="", help="arguments passed to the experiment script")
    a = ap.parse_args()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "specagent").rglob("*.py")):
            z.write(p, p.relative_to(ROOT))
        for p in sorted((ROOT / "definitions").rglob("*.json")):
            z.write(p, p.relative_to(ROOT))
        for p in sorted((ROOT / "experiments").glob("*.py")):
            z.write(p, p.relative_to(ROOT))
    extra = shlex.split(a.script_args)
    code = (f"BUNDLE = {base64.b64encode(buf.getvalue()).decode()!r}\n"
            f"SCRIPT = {a.script!r}\nARGS = {extra!r}\n" + RUNNER)

    build = ROOT / ".kaggle_build" / a.name
    build.mkdir(parents=True, exist_ok=True)
    (build / "run.py").write_text(code)
    kid = f"{a.user}/{a.name}"
    (build / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": a.name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.no_gpu,
        "enable_internet": True, "dataset_sources": a.datasets,
        "competition_sources": [], "kernel_sources": a.kernels}, indent=1))
    rc, text = sh("kaggle", "kernels", "push", "-p", str(build))
    print(text)
    if rc or "error" in text.lower():
        sys.exit(1)
    if a.no_wait:
        return
    t0 = time.time()
    while True:
        time.sleep(30)
        _, st = sh("kaggle", "kernels", "status", kid)
        state = st.split("KernelWorkerStatus.")[-1].strip('" \n') if "KernelWorkerStatus" in st else st
        print(f"[{int(time.time() - t0):5d}s] {state}", flush=True)
        if state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
            break
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    _, text = sh("kaggle", "kernels", "output", kid, "-p", str(out))
    print(text)
    log = out / f"{a.name}.log"
    if log.exists():
        try:
            lines = [e.get("data", "") for e in json.loads(log.read_text())]
        except Exception:
            lines = log.read_text().splitlines(True)
        print("".join(lines)[-6000:])
    sys.exit(0 if state == "COMPLETE" else 2)


if __name__ == "__main__":
    main()
