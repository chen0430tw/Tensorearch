"""PyTorch checkpoint (.pt / .pth) → architecture trace, without importing torch.

A torch.save file (zip format, torch >= 1.6) is a zip archive holding
``<name>/data.pkl`` (a pickle whose tensors are persistent references to storages)
and ``<name>/data/<key>`` (each storage's raw little-endian bytes). This module:

  * unpickles data.pkl with a restricted Unpickler: tensor/storage rebuild hooks
    become lightweight ``TensorRef`` records, a short allow-list of containers is
    honoured, and every other global becomes an inert ``_Opaque`` placeholder
    (no code from the file is ever executed — unlike ``torch.load(weights_only=False)``);
  * finds the state dict (``model_state_dict`` / ``state_dict`` / ``model`` / the
    top-level dict itself) and the model config (``model_config`` / ``config`` / ...);
  * reads each storage's bytes with numpy to compute real per-tensor statistics
    (element count, bytes, L2 norm, max |w|, non-finite count);
  * groups parameters into per-layer attention / FFN slices plus embedding and
    output-head slices, and builds an ArchitectureGraph whose numbers come from
    the weights (weight_bytes = actual parameter bytes; flops = 2 × matmul params ×
    tokens; per-slice weight norms in metadata).

Measured latency / throughput are not in a checkpoint; pass them as overrides
(CLI: ``--latency-ms`` / ``--tokens-per-sec`` / ``--batch-size`` / ``--seq-len``).

Units in the produced trace: flops in GFLOP for one forward over batch×seq tokens
(1 token if batch/seq unknown), memory_bytes / weight_bytes in MB.
"""
from __future__ import annotations

import math
import pickle
import re
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .features import enrich_graph
from .graph import ArchitectureGraph
from .schema import SliceEdge, SliceState, SystemTrace

# storage class name → (numpy dtype string, element size, display name)
_STORAGE_DTYPES = {
    "FloatStorage": ("<f4", 4, "float32"),
    "DoubleStorage": ("<f8", 8, "float64"),
    "HalfStorage": ("<f2", 2, "float16"),
    "BFloat16Storage": ("<u2", 2, "bfloat16"),   # read as uint16, widened to float32
    "LongStorage": ("<i8", 8, "int64"),
    "IntStorage": ("<i4", 4, "int32"),
    "ShortStorage": ("<i2", 2, "int16"),
    "CharStorage": ("<i1", 1, "int8"),
    "ByteStorage": ("<u1", 1, "uint8"),
    "BoolStorage": ("<u1", 1, "bool"),
}
_FLOAT_KINDS = {"float32", "float64", "float16", "bfloat16"}


@dataclass
class StorageRef:
    key: str
    dtype: str          # display name
    np_dtype: str
    itemsize: int
    numel: int


@dataclass
class TensorRef:
    storage: StorageRef
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * self.storage.itemsize


class _Opaque:
    """Inert stand-in for any global the checkpoint references that we do not allow."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs, self.state = args, kwargs, None

    def __setstate__(self, state):
        self.state = state

    def __setitem__(self, key, value):       # dict subclasses: SETITEMS
        if not isinstance(self.state, dict):
            self.state = {}
        self.state[key] = value

    def append(self, value):                 # list subclasses: APPENDS
        self.items = getattr(self, "items", [])
        self.items.append(value)

    def extend(self, values):
        for v in values:
            self.append(v)

    def __call__(self, *args, **kwargs):     # some reducers call the class's result
        return _Opaque(*args, **kwargs)


def _opaque_class(module: str, name: str):
    return type(f"Opaque[{module}.{name}]", (_Opaque,), {})


def _storage_class(name: str):
    return ("storage_type", name)


def _rebuild_tensor(storage, storage_offset, size, stride, *args, **kwargs):
    return TensorRef(storage=storage, offset=int(storage_offset), shape=tuple(int(s) for s in size),
                     stride=tuple(int(s) for s in stride))


def _rebuild_parameter(data, *args, **kwargs):
    return data


class _SafeUnpickler(pickle.Unpickler):
    def __init__(self, fh, archive: str):
        super().__init__(fh)
        self.archive = archive

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "builtins" and name in {"set", "frozenset", "slice", "complex"}:
            return {"set": set, "frozenset": frozenset, "slice": slice, "complex": complex}[name]
        if module == "torch._utils" and name in {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"}:
            return _rebuild_tensor
        if module == "torch._utils" and name in {"_rebuild_parameter", "_rebuild_parameter_with_state"}:
            return _rebuild_parameter
        if module == "torch" and name in _STORAGE_DTYPES:
            return _storage_class(name)
        return _opaque_class(module, name)

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"unsupported persistent id: {pid!r}")
        _, storage_type, key, _location, numel = pid[:5]
        name = storage_type[1] if isinstance(storage_type, tuple) else "FloatStorage"
        if name not in _STORAGE_DTYPES:
            raise pickle.UnpicklingError(f"unsupported storage type: {storage_type!r}")
        np_dtype, itemsize, disp = _STORAGE_DTYPES[name]
        return StorageRef(key=str(key), dtype=disp, np_dtype=np_dtype, itemsize=itemsize, numel=int(numel))


def _archive_prefix(zf: zipfile.ZipFile) -> str:
    for n in zf.namelist():
        if n.endswith("/data.pkl"):
            return n[: -len("data.pkl")]
        if n == "data.pkl":
            return ""
    raise ValueError("not a torch zip checkpoint: no data.pkl inside")


def load_checkpoint_refs(path: str | Path) -> tuple[Any, zipfile.ZipFile, str]:
    """Unpickle a torch zip checkpoint into plain Python objects with TensorRef leaves."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        raise ValueError(
            f"{path} is not a zip-format torch checkpoint (legacy torch<1.6 format is not supported; "
            "re-save it with torch.save in a recent torch)"
        )
    zf = zipfile.ZipFile(path)
    prefix = _archive_prefix(zf)
    with zf.open(prefix + "data.pkl") as fh:
        obj = _SafeUnpickler(fh, prefix).load()
    return obj, zf, prefix


# ---------------------------------------------------------------------------
# tensor statistics
# ---------------------------------------------------------------------------

_CHUNK = 1 << 24   # elements per chunk when reducing


def tensor_stats(zf: zipfile.ZipFile, prefix: str, ref: TensorRef, cache: dict) -> dict[str, float]:
    """L2 norm, max |w|, non-finite count of one tensor, computed from the raw storage bytes."""
    import numpy as np

    st = ref.storage
    out = {"numel": ref.numel, "bytes": ref.nbytes, "dtype": st.dtype}
    if st.dtype not in _FLOAT_KINDS or ref.numel == 0:
        return out
    buf = cache.get(st.key)
    if buf is None:
        raw = zf.read(f"{prefix}data/{st.key}")
        buf = np.frombuffer(raw, dtype=np.dtype(st.np_dtype))
        cache.clear()           # keep at most one storage in memory (tied weights are usually adjacent)
        cache[st.key] = buf
    contiguous = True
    expect = 1
    for size, stride in zip(reversed(ref.shape), reversed(ref.stride)):
        if size != 1 and stride != expect:
            contiguous = False
            break
        expect *= size
    if contiguous:
        flat = buf[ref.offset: ref.offset + ref.numel]
    else:
        flat = np.lib.stride_tricks.as_strided(
            buf[ref.offset:], shape=ref.shape, strides=[s * buf.itemsize for s in ref.stride]).reshape(-1)
    sumsq, amax, nonfinite = 0.0, 0.0, 0
    for i in range(0, flat.size, _CHUNK):
        x = flat[i: i + _CHUNK]
        if st.dtype == "bfloat16":
            x = (x.astype(np.uint32) << 16).view(np.float32)
        x = x.astype(np.float64)
        finite = np.isfinite(x)
        nonfinite += int(x.size - finite.sum())
        x = np.where(finite, x, 0.0)
        sumsq += float(np.dot(x, x))
        amax = max(amax, float(np.abs(x).max()) if x.size else 0.0)
    out.update(norm=math.sqrt(sumsq), max_abs=amax, nonfinite=nonfinite,
               rms=math.sqrt(sumsq / max(ref.numel, 1)))
    return out


# ---------------------------------------------------------------------------
# structure inference
# ---------------------------------------------------------------------------

_STATE_DICT_KEYS = ("model_state_dict", "state_dict", "model", "module", "weights")
_CONFIG_KEYS = ("model_config", "config", "model_args", "args", "hyper_parameters", "hparams")
_LAYER_RE = re.compile(r"^(?:.*?\.)?(layers|decoder_layers|encoder_layers|blocks|h|layer|block)\.(\d+)\.(.+)$")
_ATTN_RE = re.compile(r"attn|attention|q_proj|k_proj|v_proj|o_proj|qkv|out_proj|query|key|value|wq|wk|wv|wo\b")
_FFN_RE = re.compile(r"mlp|ffn|feed_forward|feedforward|fc\d|\bw[123]\b|w12|up_proj|down_proj|gate|expert|intermediate")
_EMBED_RE = re.compile(r"(tok|token|word|wte|embed)[a-z_]*\.weight$|embed_tokens\.weight$")
_HEAD_RE = re.compile(r"(lm_head|output_projection|output\.weight$|head\.weight$|classifier)")
_SYNONYMS = {
    "hidden_size": ("d_model", "hidden_size", "n_embd", "dim", "embed_dim"),
    "num_heads": ("num_heads", "n_head", "num_attention_heads", "n_heads", "nhead"),
    "kv_heads": ("num_key_value_heads", "n_kv_heads", "kv_heads"),
    "num_layers": ("num_layers", "n_layer", "num_hidden_layers", "n_layers", "depth"),
    "intermediate_size": ("intermediate_size", "d_ff", "dim_feedforward", "ffn_dim", "n_inner"),
    "seq_len": ("max_seq_len", "seq_len", "n_positions", "max_position_embeddings", "block_size"),
    "vocab_size": ("vocab_size", "n_vocab"),
    "model_arch": ("arch", "model_arch", "model_type", "architecture"),
}


def _as_dict(obj) -> dict | None:
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, _Opaque):          # e.g. argparse.Namespace pickled via __dict__
        if isinstance(obj.state, dict):
            return obj.state
    return None


def find_state_dict(obj) -> tuple[dict[str, TensorRef], str]:
    top = _as_dict(obj)
    if top is None:
        raise ValueError("checkpoint does not contain a dict")
    for k in _STATE_DICT_KEYS:
        sd = _as_dict(top.get(k))
        if sd and any(isinstance(v, TensorRef) for v in sd.values()):
            return {n: v for n, v in sd.items() if isinstance(v, TensorRef)}, k
    if any(isinstance(v, TensorRef) for v in top.values()):
        return {n: v for n, v in top.items() if isinstance(v, TensorRef)}, "<top-level>"
    raise ValueError(f"no state dict found (looked for {', '.join(_STATE_DICT_KEYS)} and top-level tensors)")


def find_config(obj) -> tuple[dict[str, Any], str]:
    top = _as_dict(obj) or {}
    for k in _CONFIG_KEYS:
        cfg = _as_dict(top.get(k))
        if cfg:
            return cfg, k
    return {}, ""


def _cfg_value(cfg: dict, field_name: str):
    for k in _SYNONYMS[field_name]:
        if k in cfg and isinstance(cfg[k], (int, float, str)) and not isinstance(cfg[k], bool):
            return cfg[k]
    return None


def _strip_prefix(name: str) -> str:
    for p in ("_orig_mod.", "module.", "model."):
        while name.startswith(p):
            name = name[len(p):]
    return name


@dataclass
class _Bucket:
    names: list[str] = field(default_factory=list)
    numel: int = 0
    matmul_numel: int = 0
    nbytes: int = 0
    sumsq: float = 0.0
    max_abs: float = 0.0
    nonfinite: int = 0
    shapes: list[tuple[int, ...]] = field(default_factory=list)

    def add(self, name: str, ref: TensorRef, stats: dict):
        self.names.append(name)
        self.numel += ref.numel
        if len(ref.shape) >= 2:
            self.matmul_numel += ref.numel
            self.shapes.append(ref.shape)
        self.nbytes += ref.nbytes
        self.sumsq += stats.get("norm", 0.0) ** 2
        self.max_abs = max(self.max_abs, stats.get("max_abs", 0.0))
        self.nonfinite += stats.get("nonfinite", 0)

    def summary(self) -> dict[str, Any]:
        return {"params": self.numel, "matmul_params": self.matmul_numel, "weight_mb": self.nbytes / 2**20,
                "weight_norm": math.sqrt(self.sumsq), "weight_rms": math.sqrt(self.sumsq / max(self.numel, 1)),
                "max_abs": self.max_abs, "nonfinite": self.nonfinite, "tensors": len(self.names)}


def inspect_checkpoint(path: str | Path, with_stats: bool = True) -> dict[str, Any]:
    """Everything the adapter needs: config, per-bucket weight statistics, tying info."""
    obj, zf, prefix = load_checkpoint_refs(path)
    try:
        sd, sd_key = find_state_dict(obj)
        cfg, cfg_key = find_config(obj)
        top = _as_dict(obj) or {}
        cache: dict = {}
        seen: dict[tuple, str] = {}
        tied: list[tuple[str, str]] = []
        buckets: dict[str, _Bucket] = {}
        layer_ids: set[int] = set()
        per_tensor: dict[str, dict] = {}
        for raw_name, ref in sd.items():
            name = _strip_prefix(raw_name)
            ident = (ref.storage.key, ref.offset, ref.shape, ref.stride)
            if ident in seen:                      # tied / shared weight: count once
                tied.append((name, seen[ident]))
                continue
            seen[ident] = name
            stats = tensor_stats(zf, prefix, ref, cache) if with_stats else {"numel": ref.numel, "bytes": ref.nbytes}
            per_tensor[name] = stats
            m = _LAYER_RE.match(name)
            if m:
                layer = int(m.group(2))
                layer_ids.add(layer)
                rest = m.group(3).lower()
                part = "attn" if _ATTN_RE.search(rest) else "ffn" if _FFN_RE.search(rest) else "other"
                key = f"blk{layer}.{part}"
            elif _EMBED_RE.search(name.lower()):
                key = "embed"
            elif _HEAD_RE.search(name.lower()):
                key = "lm_head"
            else:
                key = "other"
            buckets.setdefault(key, _Bucket()).add(name, ref, stats)
        total = sum(b.numel for b in buckets.values())
        return {
            "path": str(path), "state_dict_key": sd_key, "config_key": cfg_key,
            "config": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool)) or v is None},
            "global_step": top.get("global_step") if isinstance(top.get("global_step"), int) else None,
            "num_tensors": len(sd), "total_params": total, "tied": tied,
            "layers": sorted(layer_ids), "buckets": {k: b for k, b in buckets.items()},
            "tensors": per_tensor,
        }
    finally:
        zf.close()


def graph_from_checkpoint(path: str | Path, overrides: dict | None = None) -> ArchitectureGraph:
    """Build an ArchitectureGraph from a checkpoint's real weights (see module docstring)."""
    overrides = dict(overrides or {})
    info = inspect_checkpoint(path)
    cfg = info["config"]
    buckets: dict[str, _Bucket] = info["buckets"]
    layers = info["layers"]
    if not layers:
        raise ValueError("no transformer-style layers found (expected parameter names like layers.<i>.… / blocks.<i>.…)")

    def pick(field_name, default=0):
        if overrides.get(field_name) not in (None, 0, ""):
            return overrides[field_name]
        v = _cfg_value(cfg, field_name)
        return v if v is not None else default

    emb = buckets.get("embed")
    hidden = int(pick("hidden_size", emb.shapes[0][1] if emb and emb.shapes else 0))
    if not hidden:
        attn0 = buckets.get(f"blk{layers[0]}.attn")
        hidden = int(min(attn0.shapes[0])) if attn0 and attn0.shapes else 0
    inter = int(pick("intermediate_size", 0))
    if not inter:
        # the down projection is (hidden, inter): its input dim is the true FFN width even when
        # the up / gate projections are fused (e.g. a (2·inter, hidden) w12)
        ffn0 = buckets.get(f"blk{layers[0]}.ffn")
        shapes = ffn0.shapes if ffn0 else []
        down = [s[1] for s in shapes if len(s) == 2 and s[0] == hidden and s[1] != hidden]
        dims = [d for s in shapes for d in s if d != hidden]
        inter = int(max(down)) if down else int(max(dims)) if dims else 4 * hidden
    num_heads = int(pick("num_heads", 0))
    batch = int(overrides.get("batch_size") or 0)
    seq = int(overrides.get("seq_len") or 0) or int(_cfg_value(cfg, "seq_len") or 0)
    tokens = batch * seq if batch and seq else 1
    name = overrides.get("name") or Path(path).name
    arch = str(pick("model_arch", "transformer"))

    system = SystemTrace(
        name=name, model_arch=arch, num_layers=len(layers), hidden_size=hidden, intermediate_size=inter,
        num_heads=num_heads, kv_heads=int(pick("kv_heads", num_heads)), batch_size=batch, seq_len=seq,
        dtype=overrides.get("dtype") or next(iter(info["tensors"].values()), {}).get("dtype", "unknown"),
        measured_latency_ms=float(overrides.get("measured_latency_ms") or 0.0),
        measured_tokens_per_sec=float(overrides.get("measured_tokens_per_sec") or 0.0),
        device=overrides.get("device") or "unknown",
        metadata={
            "source": "checkpoint", "checkpoint": info["path"], "global_step": info["global_step"],
            "state_dict_key": info["state_dict_key"], "config_key": info["config_key"], "config": info["config"],
            "total_params": info["total_params"], "num_tensors": info["num_tensors"],
            "tied_weights": [list(t) for t in info["tied"]],
            "units": {"flops": f"GFLOP per forward over {tokens} token(s)", "memory_bytes": "MB", "weight_bytes": "MB"},
            "buckets": {k: b.summary() for k, b in buckets.items()},
        },
    )
    graph = ArchitectureGraph(system=system)

    def add(slice_id, kind, op, layer, b: _Bucket, matmul: bool = True, extra: dict | None = None):
        s = b.summary()
        graph.add_slice(SliceState(
            slice_id=slice_id, kind=kind, op_type=op, layer_index=layer, hidden_size=hidden,
            intermediate_size=inter, num_heads=num_heads if kind == "attention" else 0,
            kv_heads=system.kv_heads if kind == "attention" else 0, tokens_in=tokens, tokens_out=tokens,
            flops=2.0 * b.matmul_numel * tokens / 1e9 if matmul else 0.0,
            memory_bytes=s["weight_mb"], weight_bytes=s["weight_mb"],
            metadata={**{k: s[k] for k in ("params", "weight_norm", "weight_rms", "max_abs", "nonfinite", "tensors")},
                      **(extra or {})},
        ))

    order: list[str] = []
    if emb:
        add("embed", "embedding", "embedding", -1, emb, matmul=False)   # a lookup: no matmul FLOPs
        order.append("embed")
    for layer in layers:
        for part, kind, op in (("attn", "attention", "attn"), ("ffn", "ffn", "ffn")):
            b = buckets.get(f"blk{layer}.{part}")
            if b:
                add(f"blk{layer}.{part}", kind, op, layer, b)
                order.append(f"blk{layer}.{part}")
    head = buckets.get("lm_head")
    if head:
        add("lm_head", "head", "lm_head", len(layers), head)
        order.append("lm_head")
    elif emb and any(_HEAD_RE.search(a.lower()) for a, _ in info["tied"]):
        # output projection shares the embedding matrix: same weights (counted once in
        # total_params), but it is a real (vocab × hidden) matmul per token
        add("lm_head", "head", "lm_head", len(layers), emb, extra={"tied_to": "embed"})
        order.append("lm_head")
        graph.system.metadata["lm_head"] = "tied to embedding"
    for src, dst in zip(order, order[1:]):
        graph.add_edge(SliceEdge(src=src, dst=dst, weight=0.9, edge_type="residual"))
    return enrich_graph(graph)
