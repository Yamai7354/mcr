"""The `mcr` command."""

import argparse
import json
import sys
from collections.abc import Sequence

from mcr.errors import ProfileError
from mcr.modules import BUILT_IN
from mcr.profile import load_profile
from mcr.resolver import resolve


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mcr")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="show exactly what each profile would run, without starting anything"
    )
    check.add_argument("profiles", nargs="+", metavar="PROFILE")
    args = parser.parse_args(argv)

    failed = False
    records = []
    for path in args.profiles:
        try:
            records.append(resolve(load_profile(path), BUILT_IN).record())
        except (ProfileError, OSError) as error:
            failed = True
            print(error, file=sys.stderr)
    if records:
        print(json.dumps(records, indent=2))
    return 1 if failed else 0
