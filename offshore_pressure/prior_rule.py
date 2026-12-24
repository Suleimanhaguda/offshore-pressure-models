"""Calculate field-weighted contributions within tree leaves for Model 5."""

import numpy as np
from scipy.sparse import csr_matrix


def weights(t, q, w):
    n, k = t.shape
    off = np.r_[0, np.cumsum(t.max(axis=0) + 1)[:-1]]
    ids = (t + off).ravel()
    dims = ids.max() + 1
    v = np.repeat(w, k)
    v /= np.bincount(ids, weights=v)[ids]
    bank = csr_matrix((v, (ids, np.repeat(np.arange(n), k))), shape=(dims, n))
    node = csr_matrix(
        (np.full(q.size, 1.0 / k), (np.repeat(np.arange(len(q)), k), (q + off).ravel())),
        shape=(len(q), dims),
    )
    answer = (node @ bank).toarray()
    assert np.allclose(answer.sum(axis=1), 1.0)
    return answer
