"""Dataset adapters: one interface for the labeler experiments.

An adapter gives: classes, the definition pack, items (id, label, split) and
view(id, name) -> (list of PIL images of that item, legend text)."""
import numpy as np
import pandas as pd

from . import cards as cardlib


class WM811K:
    name = "wm811k"
    system = "You are a semiconductor yield engineer who classifies wafer bin maps into failure pattern classes."
    views = ("blue_yellow", "red_on_grey", "white_on_dark", "smooth", "denoised", "both", "clusters")
    default_view = "blue_yellow"

    def __init__(self):
        from .data import wm811k
        self.m = wm811k
        self.pack, self.classes = cardlib.load("wm811k"), wm811k.CLASSES
        df = wm811k.load_split()
        df = df[df["split"].isin(["ref", "calib", "test"])]
        self.items = pd.DataFrame({"id": df["row"].astype(int).values, "label": df["label"].values, "split": df["split"].values})
        self._maps = dict(zip(self.items["id"], df["waferMap"].values))

    def view(self, i, name=None):
        m, wm, L = self.m, self._maps[i], self.m.LEGENDS
        name = name or self.default_view
        if name == "clusters":
            from .cluster_view import LEGEND, render_clusters
            return [render_clusters(wm)], LEGEND
        if name in m.STYLES:
            return [m.render(wm, style=name)], L[name]
        sm = m.render(wm, style="red_on_grey", smooth=True)
        dn = m.render(m.denoise(wm), style="red_on_grey", smooth=True)
        if name == "smooth":
            return [sm], L["red_on_grey"]
        if name == "denoised":
            return [dn], L["red_on_grey"] + " Isolated single failing dies have been removed so that only grouped failures are shown."
        return [sm, dn], L["red_on_grey"] + (" The first picture shows all failing dies. The second picture shows the same wafer "
                                             "with isolated single failing dies removed, so only grouped failures remain.")


class CarinthiaS:
    name = "carinthia_s"
    system = "You are a semiconductor defect review engineer who classifies SEM defect images."
    views = ("full", "zoom", "crop")
    default_view = "full"

    def __init__(self, cap=200):
        from .data import carinthia
        from .data.splits import cap_per_class, stratified_split
        self.m = carinthia
        self.pack = cardlib.load("carinthia_s")
        names = self.pack["label_names"]
        self.classes = [c["class"] for c in self.pack["cards"]]
        df = carinthia.load()
        df["split"] = stratified_split(df["label"].values, seed=0, min_class=30)  # same split as Phase 1
        df = df[df["split"].isin(["ref", "calib", "test"]) & df["label"].isin(list(names))].copy()
        # class 3 is 87% of the data: cap calib/test so one run stays short (ref is left whole)
        df["split"] = cap_per_class(df["label"].values, df["split"].values, {"calib": cap, "test": cap}, seed=0)
        df = df[df["split"].isin(["ref", "calib", "test"])]
        self.items = pd.DataFrame({"id": df["filename"].values, "label": [names[l] for l in df["label"]], "split": df["split"].values})
        self._paths = dict(zip(df["filename"], df["image_path"]))
        self._masks = dict(zip(df["filename"], df["mask_path"]))

    def box(self, i):
        """Defect bounding box (x0, y0, x1, y1) from the dataset's mask, or None."""
        return self.m.mask_box(self._masks[i])[0]

    def view(self, i, name=None):
        im = self.m.open_image(self._paths[i])
        L = self.pack["image_legend"]
        if (name or self.default_view) == "full":
            return [im], L
        if name == "crop":  # enlarged crop around the marked defect; only meaningful for example images
            from .specdoc import crop_to
            return [crop_to(im, self.box(i))], L
        w, h = im.size
        zoom = im.crop((w // 4, h // 4, w - w // 4, h - h // 4)).resize((w, h))
        return [im, zoom], L + " The first picture is the full image. The second picture is the central part of the same image, enlarged two times."


def get(name):
    return {"wm811k": WM811K, "carinthia_s": CarinthiaS}[name]()
