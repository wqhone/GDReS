import math
import numpy as np
from numba import njit


class BehaviorState:
    def __init__(self, num_nodes, prior_mean, alpha):
        self.prior = np.asarray(prior_mean, dtype=np.float32)
        self.alpha = float(alpha)
        shape = (num_nodes, len(self.prior))
        self.in_sum = np.zeros(shape, dtype=np.float32)
        self.out_sum = np.zeros(shape, dtype=np.float32)
        self.in_count = np.zeros(num_nodes, dtype=np.float64)
        self.out_count = np.zeros(num_nodes, dtype=np.float64)

    def scan(self, flow, src, dst, timestamps):
        """The caller supplies complete timestamp groups, including at batch boundaries."""
        values = _query_then_commit(
            np.ascontiguousarray(flow, dtype=np.float32),
            np.ascontiguousarray(src, dtype=np.int64),
            np.ascontiguousarray(dst, dtype=np.int64),
            np.ascontiguousarray(timestamps, dtype=np.int64),
            self.in_sum, self.in_count, self.out_sum, self.out_count,
            self.prior, self.alpha,
        )
        return dict(zip(("src_out_prior", "src_out_count", "dst_in_prior", "dst_in_count"), values))

@njit(cache=True)
def _query_then_commit(flow, src, dst, timestamps, incoming_sum, incoming_count, outgoing_sum, outgoing_count, prior_mean, alpha):
    rows, features = flow.shape
    src_out = np.empty((rows, features), dtype=np.float32)
    dst_in = np.empty((rows, features), dtype=np.float32)
    src_count = np.empty(rows, dtype=np.float32)
    dst_count = np.empty(rows, dtype=np.float32)
    start = 0
    while start < rows:
        current_time = timestamps[start]
        end = start + 1
        while end < rows and timestamps[end] == current_time:
            end += 1
        for row in range(start, end):
            u = src[row]
            v = dst[row]
            no = outgoing_count[u]
            ni = incoming_count[v]
            src_count[row] = no
            dst_count[row] = math.expm1(np.float32(math.log1p(ni)))
            for feature in range(features):
                src_out[row, feature] = (outgoing_sum[u, feature] + alpha * prior_mean[feature]) / (no + alpha)
                dst_in[row, feature] = (incoming_sum[v, feature] + alpha * prior_mean[feature]) / (ni + alpha)
        for row in range(start, end):
            u = src[row]
            v = dst[row]
            for feature in range(features):
                outgoing_sum[u, feature] += flow[row, feature]
                incoming_sum[v, feature] += flow[row, feature]
            outgoing_count[u] += 1.0
            incoming_count[v] += 1.0
        start = end
    return (src_out, src_count, dst_in, dst_count)
