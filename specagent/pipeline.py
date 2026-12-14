"""Command-line labeler (the prototype inference pipeline).

    python -m specagent.pipeline --images DIR --pack definitions/carinthia_s/cards.json \\
        --examples DIR --out labels.jsonl [--shortlist 2] [--label-mode single|multi]
        [--metadata meta.csv] [--notes "free text from the engineer"] [--model Qwen/Qwen3.5-4B]

  --images    folder of images to label
  --pack      definition pack: Defect Cards JSON (class, summary, criteria, not_this_class)
  --examples  optional folder with one sub-folder per class holding a few example images
  --metadata  optional CSV with a 'filename' column plus any columns (tool, process_step, layer, ...)
Writes one JSON object per image: predicted class(es), confidence, explanation,
criteria check, alternatives, review flag. Needs a GPU; offline processing."""
import argparse, csv, json, pathlib
from contextlib import nullcontext
from PIL import Image

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch-memory", type=pathlib.Path, help="SQLite file retaining case records")
    ap.add_argument("--batch-id", help="unique ID for this batch")
    ap.add_argument("--novelty-threshold", type=float, help="cosine threshold calibrated for this reference set")
    ap.add_argument("--case-log", type=pathlib.Path, help="write case records for the batch as JSONL")
    ap.add_argument("--input-kind", choices=["sem", "unspecified"], default="unspecified",
                    help="mark a batch as SEM, sending images without approved evidence to review")
    ap.add_argument("--measurement-inputs", type=pathlib.Path, help="JSON evidence manifest keyed by image filename")
    ap.add_argument("--wafer-scores", type=pathlib.Path,
                    help="JSON filename-to-class-score manifest for the frozen wafer candidate path")
    ap.add_argument("--wafer-thresholds", type=pathlib.Path,
                    help="JSON class-to-acceptance-threshold mapping for --wafer-scores")
    ap.add_argument("--examples"); ap.add_argument("--metadata"); ap.add_argument("--notes")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--shortlist", type=int, default=0)
    ap.add_argument("--widen-shortlist", action="store_true", help="retry a narrow low-confidence shortlist once")
    ap.add_argument("--label-mode", choices=["single", "multi"], default="single")
    ap.add_argument("--review-threshold", type=float, default=0.5); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-explain", action="store_true"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--system", default="You are a semiconductor defect review engineer who classifies defect images.")
    a = ap.parse_args(argv)

    if a.case_log and a.case_log.resolve() == pathlib.Path(a.out).resolve():
        ap.error("--case-log must be a separate file from --out")

    if bool(a.batch_memory) != bool(a.batch_id):
        ap.error("--batch-memory and --batch-id must be used together")
    paths = [pathlib.Path(a.out), a.case_log, a.batch_memory]
    resolved = [path.resolve() for path in paths if path is not None]
    if len(set(resolved)) != len(resolved):
        ap.error("output, case log and batch memory must use separate paths")
    if a.novelty_threshold is not None and not a.examples:
        ap.error("--novelty-threshold requires --examples")
    from .batch_memory import BatchMemory
    memory = BatchMemory(a.batch_memory) if a.batch_memory else None

    from . import agent
    from .embed import Embedder
    from .vlm import VLM
    pack = json.loads(pathlib.Path(a.pack).read_text())
    classes = [c["class"] for c in pack["cards"]]
    from .orchestrator import Orchestrator
    wafer_candidate = None
    if bool(a.wafer_scores) != bool(a.wafer_thresholds):
        ap.error("--wafer-scores and --wafer-thresholds must be supplied together")
    if a.wafer_scores:
        from .wafer_geometry import SavedScoreWaferCandidate
        try:
            saved_scores = json.loads(a.wafer_scores.read_text())
            thresholds = json.loads(a.wafer_thresholds.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            ap.error(f"could not read wafer candidate artifacts: {exc}")
        wafer_candidate = SavedScoreWaferCandidate(saved_scores, thresholds,
                                                   local_clusters=False)
    measurements = json.loads(a.measurement_inputs.read_text()) if a.measurement_inputs else {}
    if not isinstance(measurements, dict):
        ap.error("--measurement-inputs must contain a filename-to-evidence mapping")
    refs = emb = None
    if a.examples:
        ims, labs = [], []
        for c in classes:
            for p in sorted((pathlib.Path(a.examples) / c).glob("*")):
                if p.suffix.lower() in EXT:
                    ims.append(Image.open(p).convert("RGB")); labs.append(c)
        missing = [c for c in classes if c not in labs]
        if missing:
            raise SystemExit(f"no example images for classes: {missing}")
        emb = Embedder("facebook/dinov2-base", a.device)
        refs = agent.References(ims, labs, emb.images(ims), classes)
    meta = {}
    if a.metadata:
        for row in csv.DictReader(open(a.metadata)):
            name = row.pop("filename")
            meta[name] = {k: v for k, v in row.items() if v not in ("", None)}
    lab = agent.Labeler(VLM(a.model, a.device), pack, a.system, refs, emb, a.shortlist, a.label_mode,
                        a.review_threshold, a.temperature, a.notes, not a.no_explain)
    orchestrator = Orchestrator(lab, pack["cards"], widen_shortlist=a.widen_shortlist,
                                novelty_threshold=a.novelty_threshold,
                                wafer_candidate=wafer_candidate)
    files = sorted(p for p in pathlib.Path(a.images).iterdir() if p.suffix.lower() in EXT)
    case_context = a.case_log.open("w") if a.case_log else nullcontext()
    with open(a.out, "w") as f, case_context as case_log:
        for k, p in enumerate(files):
            evidence = measurements.get(p.name)
            if evidence is None and a.input_kind == "sem":
                evidence = {"kind": "unverified_sem"}
            with Image.open(p) as im:
                rec = orchestrator.label(im.convert("RGB"), p.name, meta.get(p.name),
                                         measurement_input=evidence)
            if memory is not None:
                memory.save(a.batch_id, rec["case_file"])
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if case_log is not None:
                case_log.write(json.dumps(rec["case_file"], allow_nan=False) + "\n")
                case_log.flush()
            print(f"[{k + 1}/{len(files)}] {p.name}: {rec['predicted_classes']} ({rec['confidence']:.2f})"
                  + ("  -> review" if rec["needs_review"] else ""), flush=True)


if __name__ == "__main__":
    main()
