"""Print a request trace and mark the first step recorded as failed."""

import json
import sys
from app.main import TRACE_DIR
from app.observability.tracing import Trace


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python -m app.observability.show_trace <trace_id>")
        return 2
    trace_id = sys.argv[1]
    steps = Trace.read(trace_id, TRACE_DIR)
    if steps is None:
        print(f"Trace not found: {trace_id}")
        return 1
    for item in steps:
        prefix = "FAILED  " if item.get("failed") else "        "
        print(prefix + json.dumps(item, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
