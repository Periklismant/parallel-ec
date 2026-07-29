# Any single configuration whose runtime exceeds this many seconds is skipped,
# and all larger N (at the same C) are skipped too.

TIME_BUDGET_S = 10.0

import jax.numpy as jnp

# Floating dtype for the probabilistic kernels. For very long windows, switch to
# float64 (and call jax.config.update("jax_enable_x64", True) before any array op).
PROB_DTYPE = jnp.float32


