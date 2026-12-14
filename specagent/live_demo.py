"""Frozen CPU ridge inference and local demo server."""
import argparse
import hashlib
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import joblib
import sklearn
import numpy as np
from scipy import ndimage
from threadpoolctl import threadpool_limits
from .wafer_geometry import WaferCandidate, wafer_features
from .wafer_scratch import scratch_ridge_features
from .orchestrator import Orchestrator

class FrozenRidge(WaferCandidate):
    def geometry_scores(self, wafer_map, filename):
        features = np.r_[wafer_features(wafer_map, local_clusters=True), scratch_ridge_features(wafer_map)]
        with threadpool_limits(limits=2):
            scores = self.model.predict_proba(features[None])[0]
        return dict(zip(self.model.classes_, map(float, scores)))

def load_candidate(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "ridge_manifest.json").read_text())
    if sklearn.__version__ != manifest['sklearn_version']:
        raise ValueError(f"Use scikit-learn {manifest['sklearn_version']} from the frozen model environment")
    checkpoint = folder / "ridge_model.joblib"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    if manifest["feature"] != "geometry_plus_ridge":
        raise ValueError("Unexpected feature configuration")
    model = joblib.load(checkpoint)  # Only load your own trusted model artifact.
    model.n_jobs = 2
    return FrozenRidge(model, manifest["thresholds"], minimum_margins=manifest["minimum_margins"])

def ridge_view(wafer):
    # Display the same multiscale Hessian response used in scratch_ridge_features.
    active = np.pad(wafer > 0, 1)
    image = np.pad(wafer == 2, 1).astype(float)
    strength = np.zeros(active.shape)
    for sigma in (.8, 1.4, 2.2):
        support = ndimage.gaussian_filter(active.astype(float), sigma, mode="constant")
        smoothed = ndimage.gaussian_filter(image, sigma, mode="constant")
        density = np.divide(smoothed, support, out=np.zeros_like(smoothed), where=support > .1)
        yy = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(2, 0))
        xx = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(0, 2))
        yx = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(1, 1))
        delta = np.hypot(yy-xx, 2*yx)
        response = np.maximum(-(yy+xx-delta)/2 - np.abs((yy+xx+delta)/2), 0)
        strength = np.maximum(strength, np.where(active & (support >= .65), response, 0))
    return strength[1:-1, 1:-1].tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts/ridge")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--examples", default="artifacts/demo/demo_examples.json")
    args = ap.parse_args()
    candidate = load_candidate(args.artifacts)
    cards = [{"class": c} for c in candidate.model.classes_]
    orchestrator = Orchestrator(None, cards, wafer_candidate=candidate)
    html = Path(__file__).with_name("demo.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/examples":
                path = Path(args.examples)
                payload = path.read_bytes() if path.exists() else b'[]'
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.end_headers(); self.wfile.write(payload); return
            if self.path != "/":
                self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.end_headers(); self.wfile.write(html)
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2000000: raise ValueError("Input exceeds size limit")
                body = json.loads(self.rfile.read(length))
                wafer = np.asarray(body["map"])
                if wafer.ndim != 2 or max(wafer.shape) > 512: raise ValueError("Use a 2D map up to 512 by 512")
                case = orchestrator.label(None, "uploaded-wafer", measurement_input={"kind":"wafer_map","map":wafer})["case_file"]
                case["ridge_response"] = ridge_view(wafer)
                case["scratch_features"] = scratch_ridge_features(wafer).tolist()
                payload = json.dumps(case, allow_nan=False).encode()
                self.send_response(200)
            except (ValueError, KeyError, TypeError) as exc:
                payload = json.dumps({"error":str(exc)}).encode()
                self.send_response(400)
            self.send_header("Content-Type","application/json")
            self.end_headers(); self.wfile.write(payload)
    print(f"Frozen CPU demo: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()

if __name__ == "__main__": main()

