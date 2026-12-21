"""语音深度解码器共用的稳定候选排序和逆累积分布采样。"""

import mlx.core as mx


def sample(logits, uniform, top_k, top_p, temperature, penalty=1.0, seen=None):
    """与 UnifiedSampler 共享降序候选和均匀采样序列，避免逐个码本回读。"""
    scores = logits.reshape(-1).astype(mx.float32)
    if seen is not None and penalty != 1.0:
        scores = mx.where(seen, mx.where(scores < 0, scores * penalty, scores / penalty), scores)
    if temperature <= 0:
        return mx.argmax(scores).astype(mx.int32)
    scores = scores / temperature
    # MLX argsort is stable, including the case of ties at the top-k boundary.
    indices = mx.argsort(-scores)
    if 0 < top_k < scores.size:
        indices = indices[:top_k]
    probs = mx.softmax(scores[indices], precise=True)
    cdf = mx.cumsum(probs)
    end = cdf.size - 1
    if 0 < top_p < 1.0:
        end = mx.minimum(mx.sum(cdf <= top_p), end)
    choice = mx.minimum(mx.sum(cdf <= uniform * cdf[end]), end)
    return indices[choice].astype(mx.int32)
