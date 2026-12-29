"""Read-only compatibility check for archived paired motor demonstrations."""

import argparse
import json
from pathlib import Path

from .bank import WIDTH, verify


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Use yanling train for all new experiments."
    )
    parser.add_argument("mode", choices=["check"])
    parser.add_argument("task", choices=WIDTH)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    _, records, _, digest = verify(args.folder, args.task)
    print(
        json.dumps(
            {
                "task": args.task,
                "bank_sha256": digest,
                "episodes": len(records),
                "transitions": sum(len(r["native_action"]) for r in records),
                "hardware_approved": False,
                "status": "motor_bank_verified",
            }
        )
    )


if __name__ == "__main__":
    main()
