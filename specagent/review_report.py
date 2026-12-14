"""Export a static, offline review queue from an existing batch database."""
import argparse
from contextlib import closing
from html import escape
import json
from pathlib import Path
import sqlite3



def render_review(batch, cases, histories=None):
    histories = histories or {}
    reviews = [case for case in cases if case["route"] == "review"]
    sections = []
    for case in reviews:
        classes = ", ".join(case["predicted_classes"]) or "No candidate"
        reasons = "".join(f"<li>{escape(reason)}</li>" for reason in case.get("review_reasons", []))
        evidence = {key: case.get(key) for key in
                    ("measurement_source", "review_id", "numeric_checks", "visual_checks", "novelty")}
        events = histories.get(case["image"], [])
        approved = next((event["proposed_classes"] for event in reversed(events)
                         if event["status"] == "approved"), None)
        correction = ("".join(["<p>Approved labels: ", escape(", ".join(approved)), "</p>"])
                      if approved is not None else "")
        history = escape(json.dumps(events, indent=2))
        sections.append(f"""<article>
<h2>{escape(case['image'])}</h2>
<p>Candidate: {escape(classes)} · Review required</p>
<ul>{reasons}</ul>
{correction}
<details><summary>Correction history</summary><pre>{history}</pre></details>
<details><summary>Evidence</summary><pre>{escape(json.dumps(evidence, indent=2))}</pre></details>
</article>""")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpecAgent review queue</title><style>
body{{font:16px/1.5 system-ui;max-width:56rem;margin:3rem auto;padding:0 1rem;color:#132131;background:#f4f6f9}}
article{{background:white;border:1px solid #d1dbe5;padding:1rem 1.25rem;margin:1rem 0;border-radius:.5rem}}
h2{{font-size:1.05rem;overflow-wrap:anywhere}} pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
</style></head><body><main><h1>Review queue</h1>
<p>{escape(batch)} · {len(reviews)} of {len(cases)} cases require review</p>
{''.join(sections) or '<p>No cases require review.</p>'}
</main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.database.resolve() == args.output.resolve():
        parser.error("output must differ from the batch database")
    try:
        with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            cases = [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM cases WHERE batch=? ORDER BY image", (args.batch,))]
            histories = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='correction_events'").fetchone():
                for image, payload in db.execute(
                        "SELECT image, payload FROM correction_events WHERE batch=? ORDER BY image, version",
                        (args.batch,)):
                    histories.setdefault(image, []).append(json.loads(payload))
    except sqlite3.Error as exc:
        parser.error(str(exc))
    if not cases:
        parser.error("no cases found for this batch")
    args.output.write_text(render_review(args.batch, cases, histories), encoding="utf-8")


if __name__ == "__main__":
    main()
