"""Build audit records for human label corrections (Step 12)."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from .batch_memory import BatchMemory



def propose_correction(case, labels, *, reviewer, reason):
    """Capture a proposed correction without modifying the original case."""
    if case.get("route") != "review":
        raise ValueError("correction must reference a reviewed case")
    if not reviewer.strip() or not reason.strip():
        raise ValueError("reviewer and reason are required")
    if (not isinstance(labels, list)
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(labels) != len(set(labels))):
        raise ValueError("corrected labels must be a list of distinct names")
    return {"image": case["image"], "original_classes": list(case["predicted_classes"]),
            "proposed_classes": list(labels), "reviewer": reviewer.strip(),
            "reason": reason.strip(), "status": "proposed"}


class CorrectionLedger:
    """Append versioned proposals and decisions alongside immutable batch cases."""

    def __init__(self, path):
        self.path = path
        BatchMemory(path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS correction_events (
                batch TEXT NOT NULL, image TEXT NOT NULL, version INTEGER NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY (batch, image, version))""")

    @staticmethod
    def _history(db, batch, image):
        return [json.loads(row[0]) for row in db.execute(
            "SELECT payload FROM correction_events WHERE batch=? AND image=? ORDER BY version",
            (batch, image))]

    @staticmethod
    def _append(db, batch, image, version, event):
        event = {**event, "version": version, "created_at": datetime.now(timezone.utc).isoformat()}
        db.execute("INSERT INTO correction_events VALUES (?, ?, ?, ?)",
                   (batch, image, version, json.dumps(event, allow_nan=False)))
        return event

    def history(self, batch, image):
        with closing(sqlite3.connect(self.path)) as db:
            return self._history(db, batch, image)

    def propose(self, batch, image, labels, *, reviewer, reason, allowed_labels):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            stored = db.execute("SELECT payload FROM cases WHERE batch=? AND image=?", (batch, image)).fetchone()
            if stored is None:
                raise ValueError("original batch case does not exist")
            proposal = propose_correction(json.loads(stored[0]), labels, reviewer=reviewer, reason=reason)
            if not set(labels) <= set(allowed_labels):
                raise ValueError("correction contains an unknown class")
            history = self._history(db, batch, image)
            if history and history[-1]["status"] == "proposed":
                raise ValueError("resolve the pending proposal before creating another")
            return self._append(db, batch, image, len(history) + 1, proposal)

    def decide(self, batch, image, proposal_version, *, approver, reason, approve):
        approver, reason = approver.strip(), reason.strip()
        if not approver or not reason or type(approve) is not bool:
            raise ValueError("approver, reason and a boolean decision are required")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            history = self._history(db, batch, image)
            if not history or history[-1]["status"] != "proposed" or history[-1]["version"] != proposal_version:
                raise ValueError("proposal is missing, stale, or already decided")
            proposal = history[-1]
            if approver.casefold() == proposal["reviewer"].casefold():
                raise ValueError("approval requires an independent reviewer")
            return self._append(db, batch, image, len(history) + 1, {
                "status": "approved" if approve else "rejected",
                "proposal_version": proposal_version, "approver": approver, "reason": reason,
                "proposed_classes": proposal["proposed_classes"],
            })

    def approved_labels(self, batch, image):
        for event in reversed(self.history(batch, image)):
            if event["status"] == "approved":
                return event["proposed_classes"]
        return None
