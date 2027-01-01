"""Process-wide test setup: import-order and threading guards that must run first."""

from __future__ import annotations

import os

# Set before torch initialises: cdist's backward (the energy distance) has no MPS
# kernel.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# scipy and torch bundle their own libomp; one OpenMP thread keeps them from
# segfaulting together on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
