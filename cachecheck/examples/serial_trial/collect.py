"""Keep 0.6-style jobs and output rows working. New trials use llm-cachecheck-serial."""

import json
import sys

from llm_cachecheck import __version__

SUPPORTED = "0.8.0.dev2"
if __version__ == SUPPORTED:
    from llm_cachecheck import serial_trial
    from llm_cachecheck.serial_collect import collect, parse, prepare


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if __version__ != SUPPORTED:
        print(json.dumps({"status": "inconclusive", "tool_version": __version__,
                          "schema_version": 1, "exit_code": 2, "reasons": ["wrong_version"]}))
        return 2
    return serial_trial.main(argv, _legacy=True)


if __name__ == "__main__":
    sys.exit(main())
