"""Push a percent-format script (# %% cells) as a private Kaggle notebook with the
project source bundled in the first cell. The rendered notebook stays on Kaggle.

    python tools/kaggle_notebook.py demo/demo.py --name specagent-demo [--datasets ...]"""
import argparse, base64, io, json, pathlib, subprocess, sys, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("script"); ap.add_argument("--name", required=True); ap.add_argument("--user", default="anshutiwari70")
ap.add_argument("--datasets", nargs="*", default=[])
a = ap.parse_args()

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ("specagent/**/*.py", "definitions/**/*.json"):
        for p in sorted(ROOT.glob(pat)):
            z.write(p, p.relative_to(ROOT))
boot = ("# setup: unpack the project source (specagent package + definition packs)\n"
        "import base64, io, sys, zipfile, warnings, logging\n"
        f"zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))).extractall('/kaggle/tmp/_src')\n"
        "sys.path.insert(0, '/kaggle/tmp/_src'); warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)\n")
cells = [{"cell_type": "code", "metadata": {"_kg_hide-input": True}, "source": boot, "outputs": [], "execution_count": None}]
for chunk in (ROOT / a.script).read_text().split("# %%")[1:]:
    head, _, body = chunk.partition("\n")
    if "[markdown]" in head:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "source": body.strip(), "outputs": [], "execution_count": None})
build = ROOT / ".kaggle_build" / a.name
build.mkdir(parents=True, exist_ok=True)
(build / "demo.ipynb").write_text(json.dumps({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
                                               "nbformat": 4, "nbformat_minor": 5}))
(build / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.user}/{a.name}", "title": a.name, "code_file": "demo.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": a.datasets,
    "competition_sources": [], "kernel_sources": []}, indent=1))
out = subprocess.run(["kaggle", "kernels", "push", "-p", str(build)], capture_output=True, text=True)
print("\n".join(l for l in (out.stdout + out.stderr).splitlines() if "outdated" not in l))
