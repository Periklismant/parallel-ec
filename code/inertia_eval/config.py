# Any single configuration whose runtime exceeds this many seconds is skipped,
# and all larger N (at the same C) are skipped too.

TIME_BUDGET_S = 10.0

import jax.numpy as jnp
import numpy as np
import re as _re
from scipy import sparse as sp

# Floating dtype for the probabilistic kernels. For very long windows, switch to
# float64 (and call jax.config.update("jax_enable_x64", True) before any array op).
PROB_DTYPE = jnp.float32
NP_PROB = np.float32   # host dtype mirroring _PROB_DTYPE (jnp.float32) for the scans


REAL_KEY_RE = _re.compile(
    r"^(?P<fluent>.+)_(?P<kind>initiation|termination|matrix_B|matrix_C)_chunk_(?P<chunk>\d+)$")

REAL_KINDS = ("boolean", "prob_nolog", "prob")

# Width of each timing column; wide enough for the "mean +- std" cells below.
COL_W = 24


