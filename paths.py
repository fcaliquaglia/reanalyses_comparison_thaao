"""Shared filesystem paths for local and Google Drive data."""

import os
import sys
from pathlib import Path


def get_shared_drive() -> Path:
    """Return the local path to the shared drive containing reanalysis and THAAO data.

    Resolution order:
    1. THAAO_SHARED_DRIVE environment variable (any platform)
    2. Windows H: drive mount (H:\\Shared drives)
    3. Raises RuntimeError on other platforms — set THAAO_SHARED_DRIVE explicitly.

    Example (macOS/Linux):
        export THAAO_SHARED_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<account>/Shared drives"
    """
    override = os.environ.get("THAAO_SHARED_DRIVE")
    if override:
        return Path(override).expanduser()

    if sys.platform == "win32":
        return Path(r"H:\Shared drives")

    raise RuntimeError(
        "THAAO_SHARED_DRIVE environment variable is not set.\n"
        "Set it to the root of your shared drive, e.g.:\n"
        "  export THAAO_SHARED_DRIVE="
        '"$HOME/Library/CloudStorage/GoogleDrive-<account>/Shared drives"'
    )


shared_drive = get_shared_drive()
