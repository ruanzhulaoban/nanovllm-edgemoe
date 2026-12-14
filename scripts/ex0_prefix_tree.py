"""Fit nested 2/4/6/8-bit scalar quantizers, preserving the ex0 wire format."""
import numpy as np


def encode_tree(weights, block_size=131072, iterations=24, **_):
    flat = np.asarray(weights, dtype=np.float32).ravel()
    if not flat.size or not np.isfinite(flat).all():
        raise ValueError("expected finite weights")
    codes = np.empty(flat.size, dtype=np.uint8)
    tables = [[] for _ in range(8)]
    for start in range(0, flat.size, block_size):
        x, inv, freq = np.unique(flat[start:start+block_size], return_inverse=True, return_counts=True)
        x = x.astype(np.float64)
        wx = freq * x
        ids = np.zeros(len(x), dtype=np.int32)

        def means(idx, n, values):
            return np.bincount(idx, weights=values, minlength=n) / np.maximum(
                1, np.bincount(idx, weights=freq, minlength=n))

        for depth in (2, 4, 6, 8):
            parents = 1 << (depth-2)
            mu = means(ids, parents, wx)
            sigma = np.sqrt(means(ids, parents, freq * (x-mu[ids])**2))
            centers = mu[:, None] + sigma[:, None] * np.array([-1.5, -.45, .45, 1.5])
            previous = None
            for _ in range(iterations):
                cuts = (centers[:, :-1] + centers[:, 1:]) * .5
                child = ids * 4 + (x[:, None] > cuts[ids]).sum(axis=1)
                if np.array_equal(previous, child):
                    break
                previous = child
                counts = np.bincount(child, weights=freq, minlength=parents*4)
                np.divide(np.bincount(child, weights=wx, minlength=parents*4), counts,
                          out=centers.reshape(-1), where=counts > 0)
                centers.sort(axis=1)
            ids = child
            tables[depth-2].append(means(ids >> 1, parents*2, wx))
            tables[depth-1].append(means(ids, parents*4, wx))
        codes[start:start+len(inv)] = ids[inv]
    planes = tuple(np.packbits((codes >> shift) & 1, bitorder="big") for shift in range(7,-1,-1))
    return planes, tuple(np.asarray(t, dtype=np.float32) for t in tables)
