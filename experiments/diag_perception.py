"""Diagnostic: does the image reach the VLM correctly, and what limits it on wafer maps?
Checks (a) trivial pictures, (b) float16 vs bfloat16 weights, (c) simple
questions about wafer maps that have a known answer from the data."""
import json, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

from specagent.data import wm811k
from specagent.vlm import VLM

MODEL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "Qwen/Qwen3.5-4B")
SYS = "You are a careful visual inspector."
out = {}


def shapes():
    ims = {}
    ims["solid red"] = Image.new("RGB", (448, 448), (220, 30, 30))
    im = Image.new("RGB", (448, 448), "white"); ImageDraw.Draw(im).ellipse((40, 250, 180, 390), fill="black"); ims["black circle bottom-left on white"] = im
    im = Image.new("RGB", (448, 448), "white"); ImageDraw.Draw(im).rectangle((300, 40, 420, 120), fill=(0, 0, 255)); ims["blue rectangle top-right on white"] = im
    im = Image.new("RGB", (448, 448), "black"); ImageDraw.Draw(im).line((20, 20, 420, 420), fill="yellow", width=8); ims["yellow diagonal line on black"] = im
    return ims


df = wm811k.load_split()
cal = df[df["split"] == "calib"]
samples = pd = None
import pandas as pd
samples = pd.concat([g.head(6) for _, g in cal.groupby("label")])


def fail_frac(m):
    m = np.asarray(m)
    return float((m == 2).sum() / max((m > 0).sum(), 1))


for tag, dtype, dev in (("float16", torch.float16, "cuda:0"), ("bfloat16", torch.bfloat16, "cuda:1")):
    m = VLM(MODEL, dev, dtype)
    res = {"shapes": {}, "wafer": []}
    for name, im in shapes().items():
        res["shapes"][name] = m.generate(SYS, [im, "Describe this image in one short sentence."], 40)
    for _, r in samples.iterrows():
        for size in (448, 896):
            im = wm811k.render(r["waferMap"], size)
            p, mass = m.choose(SYS, [im, "Wafer map: black = outside wafer, blue = passing die, yellow = failing die.\n"
                                         "Roughly what share of the wafer is yellow?\nA. under 10%\nB. 10% to 50%\nC. over 50%\nAnswer with the letter only."], 3)
            desc = m.generate(SYS, [im, "Wafer map: black = outside wafer, blue = passing die, yellow = failing die. "
                                        "Where are the yellow dies? One short sentence."], 50) if size == 448 else None
            res["wafer"].append({"label": r["label"], "size": size, "shape": list(np.asarray(r["waferMap"]).shape),
                                 "fail_frac": round(fail_frac(r["waferMap"]), 3), "share_answer": "ABC"[int(p.argmax())],
                                 "share_probs": [round(float(x), 3) for x in p], "desc": desc})
    out[tag] = res
    print(tag, json.dumps(res["shapes"], indent=1), flush=True)
    for w in res["wafer"]:
        print(tag, w, flush=True)
    del m
    torch.cuda.empty_cache()

json.dump(out, open("diag.json", "w"), indent=1)
