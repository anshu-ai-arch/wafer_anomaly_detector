"""GPU replay of simulated approvals and reference updates on fixed SEM splits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.part8_orchestrator_eval import CachedEmbeddings, sample
from specagent.agent import Labeler, References
from specagent.batch_memory import BatchMemory
from specagent.corrections import CorrectionLedger
from specagent.datasets import CarinthiaS
from specagent.embed import Embedder
from specagent.orchestrator import Orchestrator
from specagent.vlm import VLM


def main():
    ds = CarinthiaS()
    ref = sample(ds.items, "ref", 3)
    calib = sample(ds.items, "calib", 2)
    test = sample(ds.items, "test", 3)
    splits = [set(map(str, group.id)) for group in (ref, calib, test)]
    assert all(not (a & b) for a, b in ((splits[0], splits[1]), (splits[0], splits[2]), (splits[1], splits[2])))
    images = {str(i): ds.view(i, "full")[0][0] for group in (ref, calib, test) for i in group.id}
    encoder = Embedder("facebook/dinov2-base", "cuda:0")
    features = dict(zip(images, encoder.images(images.values(), batch=8)))
    cache = CachedEmbeddings({id(image): features[i] for i, image in images.items()})
    del encoder
    torch.cuda.empty_cache()
    model_id = "Qwen/Qwen3.5-4B"
    model = VLM(model_id, "cuda:0")

    def label_cases(group, refs):
        ref_ids, ref_labels = zip(*refs)
        pool = References([images[i] for i in ref_ids], list(ref_labels),
                          np.stack([features[i] for i in ref_ids]), ds.classes)
        labeler = Labeler(model, ds.pack, ds.system, pool, cache, shortlist=2, explain=False)
        orchestrator = Orchestrator(labeler, ds.pack["cards"])
        cases = []
        for i, truth in zip(group.id, group.label):
            ident = str(i)
            case = orchestrator.label(images[ident], ident,
                                      measurement_input={"kind": "unverified_sem"})["case_file"]
            assert case["route"] == "review" and case["measurement_source"] == "estimated"
            cases.append({"case": case, "truth": truth})
        return cases

    initial_refs = list(zip(map(str, ref.id), ref.label))
    original = label_cases(calib, initial_refs)
    before = label_cases(test, initial_refs)
    edits, added = [], []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "memory.sqlite"
        memory, ledger = BatchMemory(path), CorrectionLedger(path)
        # Confirmed labels are also useful examples. Only changed labels count as corrections.
        for row in original:
            case, truth = row["case"], row["truth"]
            image = case["image"]
            memory.save("calib", case)
            if case["predicted_classes"] != [truth]:
                event = ledger.propose("calib", image, [truth], allowed_labels=ds.classes,
                                       reviewer="simulator", reason="calibration label")
                ledger.decide("calib", image, event["version"], approver="simulation approver",
                              reason="reference truth confirmed", approve=True)
                edits.append({"image": image, "events": ledger.history("calib", image)})
                assert ledger.approved_labels("calib", image) == [truth]
                added.append((image, truth))
        stored = memory.load("calib")
        assert stored == sorted((row["case"] for row in original), key=lambda case: case["image"])
        after = label_cases(test, initial_refs + added) if added else before
    def correct(rows):
        return sum(row["case"]["predicted_classes"] == [row["truth"]] for row in rows)
    result = {"model": model_id, "simulated_approvals": True,
              "reference_ids": [i for i, _ in initial_refs], "original_calibration": original,
              "stored_calibration": stored, "approved_corrections": edits,
              "before": before, "after": after, "before_correct": correct(before),
              "after_correct": correct(after), "before_n": len(before), "reran_after": bool(added)}
    Path("correction_eval.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(len(edits), correct(before), correct(after), len(before), flush=True)


if __name__ == "__main__":
    main()
