"""NumPy FP64 reference for one short LFM3 continuation, including MLX affine weights."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ids", help="comma-separated input IDs, including generated prefix")
    parser.add_argument("--trace", type=Path, help="raw float32 post-layer rows to compare")
    parser.add_argument("--continuation", help="check every comma-separated greedy output ID")
    parser.add_argument("--logits", default="288,1858")
    args = parser.parse_args()
    cfg = json.loads((args.model / "config.json").read_text())
    path = args.model / "model.safetensors"
    with path.open("rb") as src:
        length = int.from_bytes(src.read(8), "little")
        header = json.loads(src.read(length))
    data = np.memmap(path, dtype="u1", mode="r", offset=8 + length)

    def tensor(key):
        desc = header[key]
        start, end = desc["data_offsets"]
        dtype = desc["dtype"]
        raw = data[start:end].view({"BF16": "<u2", "F16": "<f2", "F32": "<f4",
                                    "U32": "<u4"}[dtype]).reshape(desc["shape"])
        if dtype == "BF16":
            raw = (raw.astype("<u4") << 16).view("<f4")
        return raw if dtype == "U32" else raw.astype(np.float64)

    def weight(key):
        w = tensor(key + ".weight")
        if w.dtype != np.uint32:
            return w
        scale, bias = tensor(key + ".scales"), tensor(key + ".biases")
        quant = cfg["quantization"]
        group = quant.get(key, quant)["group_size"]
        bits = 32 * w.shape[1] // (scale.shape[1] * group)
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        codes = ((w[..., None] >> shifts) & ((1 << bits) - 1)).reshape(*scale.shape, group)
        return (codes * scale[..., None] + bias[..., None]).reshape(len(w), -1)

    def norm(x, key):
        return x * weight(key) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg["norm_eps"])

    ids = list(map(int, args.ids.split(",")))
    expected = list(map(int, args.continuation.split(","))) if args.continuation else []
    ids.extend(expected[:-1])
    emb = weight("model.embed_tokens")
    x = emb[ids]
    n, width = x.shape
    trace = np.fromfile(args.trace, "<f4").reshape(-1, width) if args.trace else None
    h = cfg["head_dim"]
    pos = np.arange(n)
    delta = pos[:, None] - pos
    for i, kind in enumerate(cfg["layer_types"]):
        base = f"model.layers.{i}."
        z = norm(x, base + "operator_norm")
        if kind == "conv":
            b, c, v = np.split(z @ weight(base + "conv.in_proj").T, 3, axis=1)
            hist = np.pad(b * v, ((6, 0), (0, 0)))
            filt = weight(base + "conv.conv").reshape(width, 7)
            mix = sum(hist[j:j+n] * filt[:, j] for j in range(7))
            out = (mix * c) @ weight(base + "conv.out_proj").T
        else:
            att = base + "self_attn."
            rope = cfg["rope_parameters"][kind]
            pairs = int(h * rope.get("partial_rotary_factor", 1) / 2)
            freq = np.zeros(h // 2)
            freq[:pairs] = rope["rope_theta"] ** (-2.0 * np.arange(pairs) / h)
            angles = pos[:, None] * freq
            cos, sin = np.cos(angles), np.sin(angles)

            def project(name):
                y = (z @ weight(att + name + "_proj").T).reshape(n, -1, h).transpose(1, 0, 2)
                if name == "v":
                    return y
                a, b = np.split(norm(y, att + name + "_norm"), 2, axis=-1)
                return np.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)

            q, k, v = map(project, "qkv")
            groups = len(q) // len(k)
            scores = q @ k.repeat(groups, axis=0).transpose(0, 2, 1) / np.sqrt(h)
            window = cfg["sliding_window"] if kind == "sliding_attention" else n
            scores[:, (delta < 0) | (delta >= window)] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            mix = (prob / prob.sum(axis=-1, keepdims=True)) @ v.repeat(groups, axis=0)
            gate = z @ weight(att + "gate_proj").T
            mix = mix.transpose(1, 0, 2) / (1 + np.exp(-gate[..., None]))
            out = mix.reshape(n, width) @ weight(att + "o_proj").T
        x += norm(out, base + "post_operator_norm")
        z = norm(x, base + "ffn_norm")
        ff = base + "feed_forward."
        gate = z @ weight(ff + "w1").T
        out = (gate / (1 + np.exp(-gate)) * (z @ weight(ff + "w3").T)) @ weight(ff + "w2").T
        x += norm(out, base + "post_ffn_norm")
        if trace is not None:
            err = x[-1] - trace[i]
            print(i, "rms", np.sqrt(np.mean(err ** 2)), "max", abs(err).max())
    if expected:
        # The causal mask makes each of these logits independent of later IDs.
        hidden = norm(x[-len(expected):], "model.embedding_norm")
        actual = np.argmax(hidden @ emb.T, axis=1)
        mismatches = np.flatnonzero(actual != expected)
        if mismatches.size:
            i = mismatches[0]
            raise SystemExit(f"position {i + 1} expected {expected[i]} got {actual[i]}")
        print(f"matched {len(expected)} greedy IDs")
        return
    logits = emb @ norm(x[-1], "model.embedding_norm")
    print("argmax", logits.argmax())
    for token in map(int, args.logits.split(",")):
        print(token, format(logits[token], ".15g"))


if __name__ == "__main__":
    main()
