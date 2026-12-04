"""Monitor samples gathered over several controller edges into one core block.

mrm hands the controller 2-3 monitor samples per ring at each 10 us edge (``tx.monitor.samples`` (B, N, M), with
``tx.monitor.count`` (B, N) of them new). The core consumes one 100 us block at a time, so the adapter pushes
every edge and drains once per core step.
"""
from __future__ import annotations

import numpy as np


class SampleBuffer:
    """Fixed-capacity (B, N, capacity) buffer; raises rather than drop a sample."""

    # allocate an empty block of capacity samples for every ring of every world.
    # axes - B = worlds, N = rings per world.
    def __init__(
        self: SampleBuffer,  # self = buffer (PD level) - monitor samples of the current core block - type SampleBuffer
        n_batch: int,  # n_batch = B (1) - number of simulated worlds - type int
        n_rings: int,  # n_rings = N (1) - rings per world - type int
        capacity: int,  # capacity = K_max (samples) - most samples one ring may gather in one core block - type int
    ) -> None:  # return = None - store a zero data block of shape (B, N, capacity) and zero fill counts of shape (B, N) - type None
        self._data = np.zeros((n_batch, n_rings, capacity))
        self._fill = np.zeros((n_batch, n_rings), dtype=np.int64)

    # most samples one ring may gather in one core block.
    @property
    def helper_capacity(
        self: SampleBuffer,  # self = buffer (PD level) - monitor samples of the current core block - type SampleBuffer
    ) -> int:  # return = K_max (samples) - length of the sample axis of the data block - type int
        # the last data axis holds one ring's samples.
        return self._data.shape[-1]

    # append the first count[b, n] of samples[b, n, :] to each ring's block, in arrival order.
    # axes - B = worlds, N = rings per world, M = sample slots per edge.
    def helper_push_samples(
        self: SampleBuffer,  # self = buffer (PD level) - monitor samples of the current core block - type SampleBuffer
        samples: np.ndarray,  # samples = y (PD level) - one edge's monitor samples, shape (B, N, M) - type float ndarray
        count: np.ndarray,  # count = m (samples) - number of new leading samples of each ring, shape (B, N) - type int ndarray
    ) -> None:  # return = None - raises OverflowError instead of dropping a sample beyond capacity - type None
        samples = np.asarray(samples, dtype=np.float64)
        count = np.asarray(count, dtype=np.int64)
        # the check runs before any write, so an overflow leaves the block unchanged.
        if np.any(self._fill + count > self.helper_capacity):
            raise OverflowError(f"SampleBuffer: more than {self.helper_capacity} samples in one core block; raise "
                                f"buffer_capacity or run the core more often")
        b_idx, n_idx = np.indices(count.shape)
        # slot m is new for a ring when m < count, so slots are copied in order behind its fill.
        for m in range(samples.shape[-1]):
            new = m < count
            self._data[b_idx[new], n_idx[new], self._fill[new]] = samples[..., m][new]
            self._fill += new

    # hand out the block gathered so far and start the next one empty.
    # axes - B = worlds, N = rings per world.
    def helper_drain_block(
        self: SampleBuffer,  # self = buffer (PD level) - monitor samples of the current core block - type SampleBuffer
    ) -> tuple[
        np.ndarray,  # return[0] = data (PD level) - copy of the block, valid in the first fill[b, n] slots, shape (B, N, capacity) - type float64 ndarray
        np.ndarray,  # return[1] = fill (samples) - number of valid samples of each ring, shape (B, N) - type int64 ndarray
    ]:
        out = self._data.copy(), self._fill.copy()
        # resetting the fill counts empties the block - stale data beyond fill is never read.
        self._fill[:] = 0
        return out
