import numpy as np

from specagent.orchestrator import Orchestrator
from specagent.wafer_geometry import SavedScoreWaferCandidate, WaferCandidate


class GeometryModel:
    classes_ = ["Scratch", "Loc"]

    def predict_proba(self, features):
        assert features.shape == (1, 53)
        return np.array([[0.8, 0.2]])


def test_wafer_fusion_candidate_is_logged_and_review_threshold_applies():
    candidate = WaferCandidate(GeometryModel(), .9, qwen_weight=.75,
                               qwen_scores=lambda image, name: {"Scratch": .04, "Loc": .96})
    orchestrator = Orchestrator(None, [{"class": name} for name in GeometryModel.classes_],
                                wafer_candidate=candidate)
    record = orchestrator.label(None, "wafer", measurement_input={
        "kind": "wafer_map", "map": [[1, 1], [2, 1]],
    })
    case = record["case_file"]
    assert case["predicted_classes"] == ["Loc"]
    assert case["route"] == "review"
    assert case["wafer_classifier"]["geometry_scores"]["Scratch"] == .8
    assert case["measurement_source"] == "wafer_bin_map"


def test_invalid_wafer_goes_to_review():
    orchestrator = Orchestrator(None, [], wafer_candidate=WaferCandidate(GeometryModel(), .5))
    case = orchestrator.label(None, "wafer", measurement_input={
        "kind": "wafer_map", "map": [[3]],
    })["case_file"]
    assert case["route"] == "review"
    assert case["predicted_classes"] == []


def test_review_threshold_is_selected_by_predicted_class():
    wafer = [[1, 1], [2, 1]]
    accepts = WaferCandidate(GeometryModel(), {"Scratch": .75, "Loc": .95})
    reviews = WaferCandidate(GeometryModel(), {"Loc": .75})

    assert not accepts.label(wafer, None, "wafer")["needs_review"]
    assert reviews.label(wafer, None, "wafer")["needs_review"]


def test_wafer_margin_defers_only_when_configured():
    wafer = [[1, 1], [2, 1]]
    candidate = WaferCandidate(GeometryModel(), .75, minimum_margins={"Scratch": .65})
    record = candidate.label(wafer, None, "wafer")
    assert record["needs_review"]
    assert record["wafer_classifier"]["minimum_margin"] == .65
    assert record["wafer_classifier"]["score_margin"] < .65
    assert not WaferCandidate(GeometryModel(), .75, minimum_margins={"Loc": .65}).label(
        wafer, None, "wafer"
    )["needs_review"]


def test_malformed_wafer_scores_and_unknown_class_go_to_review():
    class SavedCandidate(WaferCandidate):
        def __init__(self, scores):
            super().__init__(None, .5)
            self.scores = scores

        def geometry_scores(self, wafer_map, filename):
            return self.scores

    wafer = {"kind": "wafer_map", "map": [[1, 1], [2, 1]]}
    for scores in ({"Loc": np.nan}, {"Loc": 1.1}, {"NewClass": 1.0}):
        orchestrator = Orchestrator(None, [{"class": "Loc"}], wafer_candidate=SavedCandidate(scores))
        case = orchestrator.label(None, "wafer", measurement_input=wafer)["case_file"]
        assert case["route"] == "review"
        assert case["predicted_classes"] == []
        assert case["tools"][0]["outcome"] == "unavailable"


def test_loc_verifier_only_recovers_eligible_loc_and_fails_closed():
    wafer = {"kind": "wafer_map", "map": [[1, 1], [2, 1]]}
    calls = []

    class SavedLoc(WaferCandidate):
        def geometry_scores(self, wafer_map, filename):
            return {"Loc": .6, "Scratch": .4}

    def verify(wafer_map, filename):
        calls.append(filename)
        return .99 if filename == "valid" else np.nan

    cards = [{"class": "Loc"}, {"class": "Scratch"}]
    candidate = SavedLoc(None, .65, loc_verifier=verify, loc_verifier_threshold=.95)
    agent = Orchestrator(None, cards, wafer_candidate=candidate)
    accepted = agent.label(None, "valid", measurement_input=wafer)["case_file"]
    reviewed = agent.label(None, "invalid", measurement_input=wafer)["case_file"]
    assert accepted["route"] == "accepted_by_pipeline"
    assert reviewed["route"] == "review"
    assert reviewed["wafer_classifier"]["loc_verification"]["outcome"] == "unavailable"

    disabled = SavedLoc(None, {"Loc": None}, loc_verifier=verify, loc_verifier_threshold=.95)
    assert disabled.label(wafer["map"], None, "disabled")["needs_review"]
    assert calls == ["valid", "invalid"]


def test_saved_score_candidate_uses_normal_orchestrator_path():
    candidate = SavedScoreWaferCandidate(
        {"wafer": {"Loc": .9, "Scratch": .1}}, {"Loc": .8, "Scratch": .8}
    )
    agent = Orchestrator(None, [{"class": "Loc"}, {"class": "Scratch"}],
                         wafer_candidate=candidate)
    case = agent.label(None, "wafer", measurement_input={
        "kind": "wafer_map", "map": [[1, 1], [2, 1]],
    })["case_file"]
    assert case["predicted_classes"] == ["Loc"]
    assert case["route"] == "accepted_by_pipeline"
    assert case["tools"][0] == {"tool": "wafer_classifier", "outcome": "completed"}
