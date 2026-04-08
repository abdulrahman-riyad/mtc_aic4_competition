"""Shared data utilities.

Keep this package import-light so evaluation code can import
``lib.train.data.image_loader`` without pulling in training-only torch
dependencies from ``loader.py``.
"""

from .image_loader import jpeg4py_loader, opencv_loader, jpeg4py_loader_w_failsafe, default_image_loader
