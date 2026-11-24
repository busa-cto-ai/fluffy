"""Give each run its own directory under the repository runs directory."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def new_run_path(entry):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(entry).resolve().parents[1] / "runs" / f"{stamp}-{uuid4().hex[:8]}"
