"""Log-base conversion and chunk geometry shared by delta-rule implementations."""

import math

LN2 = math.log(2.0)
LOG2_E = math.log2(math.e)
DEFAULT_CHUNK_SIZE = 64
# Matches the default eps of attn_gym.linear.l2norm.
L2_NORM_EPS = 1e-6
