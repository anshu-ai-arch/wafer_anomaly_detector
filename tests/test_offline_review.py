import json

import pytest

from specagent.batch_memory import BatchMemory
from specagent.review_cli import main as review
from specagent.review_report import main as report


def test_offline_review_approval_and_export(tmp_path, capsys, monkeypatch):
    db = tmp_path / "cases.sqlite"
    case = {"image": "sem.png", "route": "review", "predicted_classes": ["Scratch"],
            "measurement_source": "estimated", "review_reasons": ["measurement requires review"]}
    BatchMemory(db).save("demo", case)
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps({"cards": [{"class": "Scratch"}, {"class": "Particle"}]}))
    base = [str(db), "demo", "sem.png"]
    review(base + ["propose", "--pack", str(pack), "--reviewer", "Engineer",
                   "--reason", "Checked", "--label", "Particle"])
    version = str(json.loads(capsys.readouterr().out)["version"])
    with pytest.raises(SystemExit):
        review(base + ["approve", version, "--approver", "engineer", "--reason", "Self"])
    review(base + ["approve", version, "--approver", "Lead", "--reason", "Confirmed"])
    assert json.loads(capsys.readouterr().out)["status"] == "approved"
    html = tmp_path / "review.html"
    monkeypatch.setattr("sys.argv", ["review_report", str(db), "demo", str(html)])
    report()
    assert "Approved labels: Particle" in html.read_text()
    assert "Review required" in html.read_text()
    assert BatchMemory(db).load("demo") == [case]
