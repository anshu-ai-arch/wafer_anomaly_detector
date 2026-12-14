import pytest

from specagent.batch_memory import BatchMemory
from specagent.corrections import CorrectionLedger


def test_correction_approval_history_preserves_original_sem_review(tmp_path):
    path = tmp_path / "batch.sqlite"
    original = {"image": "sem.png", "predicted_classes": ["Scratch"],
                "route": "review", "measurement_source": "estimated"}
    memory, ledger = BatchMemory(path), CorrectionLedger(path)
    memory.save("batch", original)

    def propose(labels):
        return ledger.propose("batch", "sem.png", labels, reviewer="Engineer",
                              reason="visual review", allowed_labels=["Scratch", "Particle"])

    with pytest.raises(ValueError, match="unknown class"):
        propose(["missing"])
    proposal = propose(["Particle"])
    assert ledger.approved_labels("batch", "sem.png") is None
    with pytest.raises(ValueError, match="independent"):
        ledger.decide("batch", "sem.png", 1, approver="engineer", reason="checked", approve=True)
    ledger.decide("batch", "sem.png", proposal["version"], approver="Lead", reason="checked", approve=True)
    with pytest.raises(ValueError, match="already decided"):
        ledger.decide("batch", "sem.png", 1, approver="Lead", reason="again", approve=True)
    second = propose(["Scratch"])
    ledger.decide("batch", "sem.png", second["version"], approver="Lead", reason="wrong", approve=False)
    reopened = CorrectionLedger(path)
    assert [event["version"] for event in reopened.history("batch", "sem.png")] == [1, 2, 3, 4]
    assert reopened.approved_labels("batch", "sem.png") == ["Particle"]
    assert memory.load("batch") == [original]
