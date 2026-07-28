"""tumorseg: YOLO-based tumor detection with SAM2 mask refinement."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tumorseg")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0+dev"

__all__ = ["__version__"]
