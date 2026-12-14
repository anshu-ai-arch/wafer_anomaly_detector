from PIL import Image

from specagent.orchestrator import Orchestrator


class StubLabeler:
    def __init__(self, name, review=False):
        self.name = name
        self.review = review

    def label(self, image, filename, metadata):
        return {"predicted_classes": [self.name], "needs_review": self.review,
                "review_reasons": ["model uncertainty"] if self.review else []}


def test_sem_rule_approved_mask_and_unverified_image():
    card = {"class": "Scratch", "numeric_rules": [
        {"id": "shape", "field": "aspect_ratio", "op": ">", "threshold": 5, "unit": "ratio"}
    ]}
    image = Image.new("L", (32, 32))
    mask = [[int(y == 16 and 3 <= x < 29) for x in range(32)] for y in range(32)]
    orchestrator = Orchestrator(StubLabeler("Scratch"), [card])
    approved = orchestrator.label(image, "sample.png", measurement_input={
        "kind": "reviewed_mask", "mask": mask, "review_id": "review-7"})
    assert approved["numeric_checks"][0]["outcome"] == "pass"
    assert approved["case_file"]["review_id"] == "review-7"
    assert not approved["needs_review"]

    unverified = orchestrator.label(image, "sample.png", measurement_input={"kind": "unverified_sem"})
    assert unverified["numeric_checks"][0]["outcome"] == "unknown"
    assert unverified["case_file"]["route"] == "review"


def test_wafer_rule_uses_bins_and_preserves_existing_review():
    card = {"class": "Wafer", "numeric_rules": [
        {"id": "fail", "field": "fail_fraction", "op": ">", "threshold": .4, "unit": "fraction"}
    ]}
    orchestrator = Orchestrator(StubLabeler("Wafer", review=True), [card])
    result = orchestrator.label(Image.new("L", (2, 2)), "wafer.png",
                                measurement_input={"kind": "wafer_map", "map": [[0, 1], [2, 0]]})
    assert result["numeric_checks"][0]["checks"][0]["value"] == .5
    assert result["numeric_checks"][0]["outcome"] == "pass"
    assert result["case_file"]["route"] == "review"


def test_invalid_measurement_fails_to_review_even_without_numeric_rules():
    result = Orchestrator(StubLabeler("Scratch"), [{"class": "Scratch"}]).label(
        Image.new("L", (4, 4)), "bad.png",
        measurement_input={"kind": "reviewed_mask", "mask": [[1]], "review_id": "bad-id"})
    assert result["case_file"]["route"] == "review"
    assert result["case_file"]["tools"][-1]["outcome"] == "invalid"


def test_batch_cli_logs_matching_cases_on_cpu(tmp_path, monkeypatch):
    import json
    from specagent import pipeline, vlm

    class FakeVLM:
        def __init__(self, model, device):
            assert device == "cpu"

        def choose(self, *_):
            return [0.99, 0.01], None

        def generate(self, *_):
            return '{"criteria":[{"criterion":1,"met":"yes"}]}'

    monkeypatch.setattr(vlm, "VLM", FakeVLM)
    images = tmp_path / "images"
    images.mkdir()
    for name in ("approved.png", "unverified.png"):
        Image.new("L", (32, 32)).save(images / name)
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps({"image_legend": "SEM", "cards": [
        {"class": "Scratch", "summary": "line", "criteria": ["thin"], "numeric_rules": [
            {"id": "shape", "field": "aspect_ratio", "op": ">", "threshold": 5, "unit": "ratio"}]},
        {"class": "Other", "summary": "other", "criteria": ["other"]}]}))
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"approved.png": {"kind": "reviewed_mask", "review_id": "R1",
        "mask": [[int(y == 16 and 3 <= x < 29) for x in range(32)] for y in range(32)]}}))
    output, log = tmp_path / "labels.jsonl", tmp_path / "cases.jsonl"
    pipeline.main(["--images", str(images), "--pack", str(pack), "--device", "cpu",
                   "--out", str(output), "--case-log", str(log), "--input-kind", "sem",
                   "--measurement-inputs", str(evidence)])
    results = [json.loads(line) for line in output.read_text().splitlines()]
    cases = [json.loads(line) for line in log.read_text().splitlines()]
    assert cases == [result["case_file"] for result in results]
    assert [case["route"] for case in cases] == ["accepted_by_pipeline", "review"]
    assert cases[0]["visual_checks"][0]["outcome"] == "pass"
    assert cases[1]["numeric_checks"][0]["outcome"] == "unknown"


def test_shortlist_widening_reuses_retrieval_and_preserves_sem_review():
    import numpy as np
    from specagent.agent import Labeler, References

    class Embedder:
        calls = 0
        def images(self, images):
            self.calls += 1
            return np.array([[1., 0., 0.]])

    class VLM:
        widths = []
        def choose(self, system, parts, count):
            self.widths.append(count)
            return ([.51, .49] if count == 2 else [.05, .05, .90]), None
        def generate(self, *args):
            return '{"criteria":[{"criterion":1,"met":"yes"}]}'

    classes = ["A", "B", "C"]
    image = Image.new("L", (16, 16))
    cards = [{"class": c, "summary": c, "criteria": ["shape"]} for c in classes]
    refs = References([image] * 3, classes, np.eye(3), classes)
    model, encoder = VLM(), Embedder()
    labeler = Labeler(model, {"cards": cards, "image_legend": "test"}, "test",
                      refs, encoder, shortlist=2, review_threshold=.6)
    output = Orchestrator(labeler, cards, widen_shortlist=True).label(
        image, "unverified.png", measurement_input={"kind": "unverified_sem"})
    assert model.widths == [2, 3] and encoder.calls == 1
    assert output["predicted_classes"] == ["C"]
    assert output["case_file"]["route"] == "review"
    assert output["case_file"]["retrieval"][0]["reference_index"] == 0
    assert [attempt["candidate"] for attempt in output["case_file"]["shortlist_attempts"]] == ["A", "C"]


def test_novelty_is_review_only_and_memory_persists(tmp_path):
    import pytest
    from specagent.batch_memory import BatchMemory
    from specagent.corrections import propose_correction

    class RetrievalLabeler(StubLabeler):
        def label(self, image, filename, metadata):
            record = super().label(image, filename, metadata)
            record["retrieval"] = [{"class": self.name, "similarity": .8}]
            return record

    image = Image.new("L", (2, 2))
    cards = [{"class": "Scratch"}]
    accepted_similarity = Orchestrator(RetrievalLabeler("Scratch"), cards, novelty_threshold=.7)
    sem = accepted_similarity.label(image, "sem.png", measurement_input={"kind": "unverified_sem"})
    assert sem["case_file"]["novelty"]["outcome"] == "within_reference"
    assert sem["case_file"]["route"] == "review"

    novel = Orchestrator(RetrievalLabeler("Scratch"), cards, novelty_threshold=.9).label(image, "wafer.png")
    assert novel["case_file"]["novelty"]["outcome"] == "novel" and novel["needs_review"]
    db = tmp_path / "cases.sqlite"
    memory = BatchMemory(db)
    memory.save("batch-1", sem["case_file"])
    memory.save("batch-1", sem["case_file"])
    assert BatchMemory(db).load("batch-1") == [sem["case_file"]]
    assert not memory.load("batch-2")
    with pytest.raises(ValueError):
        memory.save("batch-1", sem["case_file"] | {"route": "accepted_by_pipeline"})
    proposal = propose_correction(sem["case_file"], ["Particle"], reviewer="engineer", reason="mask inspection")
    assert proposal["status"] == "proposed" and proposal["original_classes"] == ["Scratch"]
    assert BatchMemory(db).load("batch-1") == [sem["case_file"]]
