"""Measured, developer-only multi-code proposals on a *fixed* full verification model.

The draft uses the verified prefix and is discarded after each proposal block. It
cannot determine a code without either target acceptance or a corrected target
draw. See Leviathan et al. (ICML 2023). Restrict the experiment to registered
sampling defaults. No changes to either SDK or user settings.
"""

from __future__ import annotations

from copy import copy
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from streamvox.backends.apple.breeze_depth import depth_probabilities
from streamvox.backends.apple.checkpoint import load_component
from streamvox.backends.apple.voice_transformer import _linear


def draws(rng, n):
    """Take one primary draw per prediction, reserving disjoint PCG64 substreams for rejection."""
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise ValueError("Expected PCG64")
    extra = [np.random.Generator(rng.bit_generator.jumped(i)) for i in (1, 2)]
    values = np.column_stack([g.random(n) for g in (rng, *extra)]).astype("f")
    return np.minimum(values, np.nextafter(np.float32(1), np.float32(0)))


@lru_cache(maxsize=1)
def _projection():
    # MLX v0.33 affine_qmv_fast uses eight consecutive values per lane and
    # separate bias/scale terms for one row. Keep that reduction order while
    # applying each weight to all verified positions at once.
    return mx.fast.metal_kernel(
        name="svx_replay_rows",
        input_names=["a", "quant", "scale", "bias"],
        output_names=["b"],
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint first = (thread_position_in_grid.x >> 5)*2;
        float accum[2][M] = {};
        for (uint pos=lane*8; pos<K; pos+=256) {
            float activations[M][8];
            float offset[M] = {};
            for(uint v=0; v<M; ++v){
                for(uint j=0; j<8; ++j){
                  float x = float(a[v*K+pos+j]);
                  activations[v][j] = x;
                  offset[v] += x;
                }
            }
            for(uint i=0; i<2; ++i){
                const uint at = (first+i)*K+pos;
                const float s = scale[at>>5], z = bias[at>>5];
                const device uchar* w = reinterpret_cast<const device uchar*>(quant)+at;
                float sums[M] = {};
                for(uint j=0; j<8; ++j){
                    float value = w[j];
                    for(uint v=0; v<M; ++v) sums[v] += value*activations[v][j];
                }
                for(uint v=0; v<M; ++v) accum[i][v] += s*sums[v]+offset[v]*z;
            }
        }
        for(uint i=0; i<2; ++i){
            for(uint v=0; v<M; ++v){
                float sum = simd_sum(accum[i][v]);
                if(lane==0) b[v*N+first+i]=half(sum);
            }
        }
        """,
    )


def project(x, w):
    if len(w) == 4:
        from .planes import apply

        return apply(x, w)
    if x.ndim != 3 or x.shape[0] != 1 or x.dtype != mx.float16:
        raise ValueError("Expected FP16 verification rows")
    _, m, k = x.shape
    n = w[0].shape[0]
    if len(w) == 1:
        return mx.concatenate([_linear(x[:, i : i + 1], w) for i in range(m)], axis=1)
    if (
        len(w) != 3
        or n % 4
        or k % 256
        or not 1 <= m <= 4
        or w[0].dtype != mx.uint32
        or w[0].shape != (n, k // 4)
        or any(z.dtype != mx.float16 or z.shape != (n, k // 32) for z in w[1:])
    ):
        raise ValueError("Expected group-32 affine Q8 target")
    return _projection()(
        inputs=[x, *w],
        template=[("N", n), ("K", k), ("M", m)],
        grid=(16 * n, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.float16],
    )[0]


def choose(probs, u):
    cdf = mx.cumsum(probs)
    last = mx.argmax(mx.where(probs > 0, mx.arange(probs.size), -1))
    return mx.minimum(mx.sum(cdf <= u * cdf[-1]), last).astype(mx.int32)


def distribution(scores, u, s2):
    """S2 samples in sorted order, Breeze in vocabulary order."""
    if s2:
        order = mx.argsort(-scores)[:30]
        top = scores[order]
        initial = mx.softmax(top, precise=True)
        keep = mx.concatenate([mx.array([True]), mx.cumsum(initial[:-1]) <= 0.8])
        p = mx.softmax(mx.where(keep, top / 0.9, -mx.inf), precise=True)
        return mx.zeros_like(scores).at[order].add(p), order[choose(p, u)].astype(mx.int32)
    probs = depth_probabilities(scores, 0.9, 50, 1.0, False)
    return probs, choose(probs, u)


def correct(p, q, proposal, accept_u, replace_u):
    keep = accept_u * q[proposal] < p[proposal]
    residual = mx.maximum(p - q, 0.0)
    # choose multiplies by the actual residual sum. Equal distributions
    # accept all proposals and need no normalization of zero mass.
    value = choose(mx.where(mx.sum(residual) > 0, residual, p), replace_u)
    return mx.where(keep, proposal, value), keep


def retained(cache, j, pos):
    length = j + pos + 2
    return [c[:, :, :length] for c in cache]


class Verification:
    """Share the original embedding, RoPE, output projection and KV prefix."""

    def __init__(self, net, embedding, path: Path, *, s2, width, mode):
        if width not in (2, 3, 4) or mode not in ("residual", "coupled"):
            raise ValueError("Invalid verification parameters")
        self.net = net
        self.embedding = embedding
        self.s2 = s2
        self.width = width
        self.mode = mode
        self.depth = 9 if s2 else 15
        stage = "s2_fast" if s2 else "breeze_depth"
        self.draft = copy(net)
        self.draft.layers = load_component(path, stage + "_draft", {"layers"})["layers"]
        if len(net.layers) != len(self.draft.layers) or net.dtype != mx.float16:
            raise ValueError("Incorrect draft layout")
        if any(len(layer[1]) == 4 for layer in self.draft.layers):
            from .planes import PlaneNetwork, ProposalNetwork

            layers = self.draft.layers
            self.net = PlaneNetwork.share(net, layers)
            self.draft = ProposalNetwork.share(net, layers)
        self.start = mx.compile(self._first)
        self.sequential = {}
        self.blocks = {}
        self.proposed = self.accepted = self.steps = 0

    def close(self):
        self.sequential.clear()
        self.blocks.clear()
        self.start = self.net = self.draft = self.embedding = None

    def embed(self, token, j):
        return self.embedding[token + (0 if self.s2 else 2051 * j)].reshape(1, 1, -1)

    def sample(self, h, j, u):
        scores = self.net.logits(h, 0 if self.s2 else j * 2051, 0 if self.s2 else 2048)[0]
        return distribution(scores, u, self.s2)

    def _first(self, hidden, first, r):
        x = mx.concatenate([hidden.reshape(1, 1, -1), self.embed(first, 0)], axis=1)
        h, cache = self.net.forward(x, 0)
        return self.sample(h, 0, r[0, 0])[1], cache

    def _serial(self, a, b):
        def step(z, cache, r):
            out = []
            for j in range(a, b):
                h, cache = self.net.forward(self.embed(z, j), j + 1, cache)
                _, z = self.sample(h, j, r[j, 0])
                out.append(z)
            return mx.stack(out), cache

        return mx.compile(step)

    def _block(self, j, length):
        def check(z, cache, r):
            x = [self.embed(z, j)]
            kv = cache
            proposals = []
            for i in range(length - 1):
                h, kv = self.draft.forward(x[-1], j + i + 1, kv)
                q, proposal = self.sample(h, j + i, r[j + i, 0])
                proposals.append((q, proposal))
                x.append(self.embed(proposal, j + i + 1))
            states = mx.concatenate(x, axis=1)
            new = []
            for layer_index, layer in enumerate(self.net.layers):
                old = cache[2 * layer_index : 2 * layer_index + 2]
                states, k, v = self.net._block(states, layer, j + 1, old, project=project)
                new.extend([k, v])
            states = mx.fast.rms_norm(states, self.net.norm, self.net.eps)
            codes = []
            stops = []
            for i, (q, proposal) in enumerate(proposals):
                p, token = self.sample(states[:, i : i + 1], j + i, r[j + i, 0])
                if self.mode == "coupled":
                    keep = token == proposal
                else:
                    token, keep = correct(p, q, proposal, r[j + i, 1], r[j + i, 2])
                codes.append(token)
                stops.append(mx.where(keep, length, i))
            _, token = self.sample(states[:, -1:], j + length - 1, r[j + length - 1, 0])
            codes.append(token)
            return mx.stack(codes), mx.min(mx.stack(stops)), new

        return mx.compile(check)

    def _redo(self, a, b, z, cache, r):
        if (a, b) not in self.sequential:
            self.sequential[a, b] = self._serial(a, b)
        return self.sequential[a, b](z, cache, r)

    def frame(self, hidden, first, rng):
        self.steps += 1
        first = mx.array(first, dtype=mx.int32).reshape(())
        r = mx.array(draws(rng, self.depth))
        z, cache = self.start(hidden.astype(self.net.dtype), first, r)
        codes = [first[None], z[None]]
        for j in range(1, self.depth, self.width):
            size = min(self.width, self.depth - j)
            if size == 1:
                y, cache = self._redo(j, self.depth, z, cache, r)
            else:
                if j not in self.blocks:
                    self.blocks[j] = self._block(j, size)
                y, first_reject, cache = self.blocks[j](z, cache, r)
                mx.eval(y, first_reject, cache)
                pos = int(first_reject.item())
                self.proposed += min(pos + 1, size - 1)
                self.accepted += min(pos, size - 1)
                if pos < size:
                    valid = y[: pos + 1]
                    cache = retained(cache, j, pos)
                    more, cache = self._redo(j + pos + 1, j + size, valid[-1], cache, r)
                    y = mx.concatenate([valid, more])
            z = y[-1]
            codes.append(y)
        values = np.asarray(mx.concatenate(codes), dtype=np.int64)
        if values.shape != (self.depth + 1,) or values.min() < 0 or values.max() >= (4096 if self.s2 else 2048):
            raise ValueError("Invalid verified code")
        return values
