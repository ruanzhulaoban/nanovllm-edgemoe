"""Reference codec for PagedMoE section 5, with one uniform depth per tensor."""

import numpy as np


def density_centers(values, leaves):
    hist, edges = np.histogram(values, bins=512)
    cumulative = np.cumsum(hist ** (1 / 3))
    return np.interp((np.arange(leaves) + 0.5) / leaves * cumulative[-1],
                     np.r_[0, cumulative], edges)


def encode_tree(weights, max_bits=8, block_size=131072, iterations=24, *, density=False):
    """Return MSB-first packed planes and per-depth block codebooks."""
    weights = np.asarray(weights, dtype=np.float32).ravel()
    if (not weights.size or not np.isfinite(weights).all()
            or not 1 <= max_bits <= 8 or block_size < 1 or iterations < 1):
        raise ValueError("invalid weights or tree geometry")
    leaves = 1 << max_bits
    indices = np.empty(weights.size, dtype=np.uint8)
    tables = [[] for _ in range(max_bits)]
    for start in range(0, weights.size, block_size):
        values = weights[start:start + block_size]
        # Quantile initialization keeps leaves near the observed distribution.
        centers = density_centers(values, leaves) if density else np.quantile(values, (np.arange(leaves) + 0.5) / leaves)
        for _ in range(iterations):
            ids = np.searchsorted((centers[:-1] + centers[1:]) / 2, values)
            counts = np.bincount(ids, minlength=leaves)
            sums = np.bincount(ids, weights=values, minlength=leaves)
            updated = np.divide(sums, counts, out=centers.copy(), where=counts > 0)
            updated.sort()
            if np.array_equal(centers, updated):
                break
            centers = updated
        ids = np.searchsorted((centers[:-1] + centers[1:]) / 2, values)
        indices[start:start + values.size] = ids
        counts = np.bincount(ids, minlength=leaves)
        sums = np.bincount(ids, weights=values, minlength=leaves)
        for depth, table in enumerate(tables, 1):
            groups = 1 << depth
            frequency = counts.reshape(groups, -1).sum(axis=1)
            total = sums.reshape(groups, -1).sum(axis=1)
            fallback = centers.reshape(groups, -1).mean(axis=1)
            table.append(np.divide(total, frequency, out=fallback, where=frequency > 0))
    planes = tuple(np.packbits((indices >> shift) & 1, bitorder="big")
                   for shift in reversed(range(max_bits)))
    return planes, tuple(np.asarray(table, dtype=np.float32) for table in tables)


def extend_prefix(indices, plane):
    """Append a single plane to already unpacked prefix indices."""
    bits = np.unpackbits(plane, count=indices.size, bitorder="big")
    if bits.size != indices.size:
        raise ValueError("plane size does not match the prefix")
    return (indices << 1) | bits


def decode_tree(planes, tables, count, block_size, depth):
    """Reconstruct using only the requested prefix and its table."""
    if not 1 <= depth <= min(len(planes), len(tables)) or count < 1 or block_size < 1:
        raise ValueError("invalid prefix geometry")
    indices = np.zeros(count, dtype=np.uint8)
    for plane in planes[:depth]:
        indices = extend_prefix(indices, plane)
    table = tables[depth - 1]
    return table[np.arange(count) // block_size, indices]
