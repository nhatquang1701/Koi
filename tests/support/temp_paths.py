"""Shared temporary-directory helper compatible with repo-output guards."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPOSITORY_ROOT / "artifacts"
_TEST_TMP_ROOT = ARTIFACT_ROOT / ".tmp-tests"


def _is_inside(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


@contextlib.contextmanager
def external_temp_directory(prefix: str = "koi-test-") -> Iterator[Path]:
    """Yield a temporary directory accepted by repo-output-guarded tools.

    When the ambient system temp root is outside the repository or already
    under ``artifacts/``, delegates directly to ``tempfile.TemporaryDirectory``.
    When ``TEMP``/``TMP`` resolves inside the repository outside ``artifacts/``
    (for example ``build/tmp`` during sandboxed local runs), allocates a
    self-cleaning directory under ``artifacts/.tmp-tests`` so repo-output guards
    remain strict without failing local tests.
    """
    temp_root = Path(tempfile.gettempdir()).resolve()
    if _is_inside(temp_root, REPOSITORY_ROOT) and not _is_inside(
        temp_root, ARTIFACT_ROOT
    ):
        _TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_TEST_TMP_ROOT, prefix=prefix) as path:
            yield Path(path)
        return
    with tempfile.TemporaryDirectory(prefix=prefix) as path:
        yield Path(path)
