"""Propose, approve, reject, or inspect a correction in a local batch database."""
import argparse
import json
from pathlib import Path
import sqlite3

from .corrections import CorrectionLedger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("batch")
    parser.add_argument("image")
    commands = parser.add_subparsers(dest="action", required=True)
    proposal = commands.add_parser("propose")
    proposal.add_argument("--pack", required=True, type=Path)
    proposal.add_argument("--reviewer", required=True)
    proposal.add_argument("--reason", required=True)
    proposal.add_argument("--label", action="append", default=[])
    for action in ("approve", "reject"):
        decision = commands.add_parser(action)
        decision.add_argument("version", type=int)
        decision.add_argument("--approver", required=True)
        decision.add_argument("--reason", required=True)
    commands.add_parser("history")
    args = parser.parse_args(argv)
    if not args.database.is_file():
        parser.error("batch database does not exist")
    try:
        ledger = CorrectionLedger(args.database)
        if args.action == "propose":
            pack = json.loads(args.pack.read_text(encoding="utf-8"))
            if not args.label:
                parser.error("at least one --label is required")
            result = ledger.propose(args.batch, args.image, args.label, reviewer=args.reviewer,
                                    reason=args.reason, allowed_labels=[card["class"] for card in pack["cards"]])
        elif args.action == "history":
            result = ledger.history(args.batch, args.image)
        else:
            result = ledger.decide(args.batch, args.image, args.version, approver=args.approver,
                                   reason=args.reason, approve=args.action == "approve")
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
