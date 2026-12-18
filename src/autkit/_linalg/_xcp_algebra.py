"""CP operator algebra used by CSS depth-one search.

Adapted from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
licenses this code to autkit under the MIT License.
"""

import numpy as np

from ._integer_matrix import bin2Set

#####################################
## Helper functions for CP and RP Operators
#####################################


def uLEV(u, V):
    """Return binary vector b[v] = 1 iff u <= v"""
    ix = bin2Set(u)
    return np.prod(V.T[ix], axis=0)
