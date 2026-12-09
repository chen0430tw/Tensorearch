"""PyTorch checkpoint adapter: reads .pt without torch, stats must match torch, nothing in the file is executed."""
import json
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tensorearch.checkpoint import graph_from_checkpoint, inspect_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=50, d=16, ff=24, n=3):
        super().__init__()
        self.token_embedding = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList()
        for _ in range(n):
            blk = torch.nn.Module()
            blk.self_attn = torch.nn.Module()
            blk.self_attn.qkv_proj = torch.nn.Linear(d, 3 * d)
            blk.self_attn.out_proj = torch.nn.Linear(d, d)
            blk.ffn = torch.nn.Module()
            blk.ffn.w12 = torch.nn.Linear(d, 2 * ff)     # fused up/gate, like APT's SwiGLU
            blk.ffn.w3 = torch.nn.Linear(ff, d)          # down projection: (d, ff)
            blk.norm1 = torch.nn.LayerNorm(d)
            self.layers.append(blk)
        self.output_projection = torch.nn.Linear(d, vocab, bias=False)
        self.output_projection.weight = self.token_embedding.weight     # tied


def _save(tmp_path, model, name="ck.pt", **extra):
    path = tmp_path / name
    sd = {"_orig_mod." + k: v for k, v in model.state_dict().items()}
    torch.save({"model_state_dict": sd, "model_config": {"arch": "apt", "d_model": 16, "num_heads": 4,
                                                          "num_layers": 3, "max_seq_len": 32}, "global_step": 7,
                **extra}, path)
    return path


def test_stats_match_torch_and_structure_is_inferred(tmp_path):
    torch.manual_seed(0)
    m = TinyLM()
    path = _save(tmp_path, m)
    info = inspect_checkpoint(path)
    sd = m.state_dict()
    for name, st in info["tensors"].items():
        t = sd[name]
        assert st["numel"] == t.numel()
        assert st["norm"] == pytest.approx(t.double().norm().item(), rel=1e-9)
        assert st["max_abs"] == pytest.approx(t.abs().max().item(), rel=1e-6)
    # tied output projection counted once
    assert info["tied"] == [("output_projection.weight", "token_embedding.weight")]
    assert info["total_params"] == sum(p.numel() for p in m.parameters())
    assert info["global_step"] == 7 and info["config"]["d_model"] == 16

    g = graph_from_checkpoint(path, {"batch_size": 2})
    sys_ = g.system
    assert (sys_.num_layers, sys_.hidden_size, sys_.intermediate_size, sys_.num_heads, sys_.seq_len) == (3, 16, 24, 4, 32)
    ids = [s.slice_id for s in g.slices]
    assert ids == ["embed"] + [f"blk{i}.{p}" for i in range(3) for p in ("attn", "ffn")] + ["lm_head"]
    by = {s.slice_id: s for s in g.slices}
    tokens = 2 * 32
    attn_matmul = 3 * 16 * 16 + 16 * 16
    assert by["blk0.attn"].flops == pytest.approx(2 * attn_matmul * tokens / 1e9)
    assert by["embed"].flops == 0.0                                   # lookup
    assert by["lm_head"].flops == pytest.approx(2 * 50 * 16 * tokens / 1e9)
    assert by["lm_head"].metadata["tied_to"] == "embed"
    emb_norm = m.token_embedding.weight.double().norm().item()
    assert by["embed"].metadata["weight_norm"] == pytest.approx(emb_norm, rel=1e-9)
    assert len(g.edges) == len(ids) - 1


def test_bf16_and_non_contiguous_tensors(tmp_path):
    torch.manual_seed(1)
    a = torch.randn(6, 4)
    path = tmp_path / "bf.pt"
    torch.save({"state_dict": {"layers.0.attn.q.weight": a.to(torch.bfloat16),
                               "layers.0.mlp.fc1.weight": a.t(),             # transposed view, shares storage
                               "layers.0.mlp.fc2.weight": a[::2]}}, path)    # strided slice
    info = inspect_checkpoint(path)
    t = info["tensors"]
    assert t["layers.0.attn.q.weight"]["dtype"] == "bfloat16"
    assert t["layers.0.attn.q.weight"]["norm"] == pytest.approx(a.to(torch.bfloat16).double().norm().item(), rel=1e-9)
    assert t["layers.0.mlp.fc1.weight"]["norm"] == pytest.approx(a.double().norm().item(), rel=1e-9)
    assert t["layers.0.mlp.fc2.weight"]["norm"] == pytest.approx(a[::2].double().norm().item(), rel=1e-9)
    assert t["layers.0.mlp.fc2.weight"]["max_abs"] == pytest.approx(a[::2].abs().max().item(), rel=1e-6)


class _Boom:
    def __reduce__(self):
        return (os.system, ("echo PWNED > pwned.txt",))


def test_untrusted_globals_are_not_executed(tmp_path):
    m = TinyLM(n=1)
    path = _save(tmp_path, m, evil=_Boom())
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        info = inspect_checkpoint(path)
    finally:
        os.chdir(cwd)
    assert not (tmp_path / "pwned.txt").exists()
    assert info["total_params"] == sum(p.numel() for p in m.parameters())


def test_rejects_legacy_and_non_checkpoint(tmp_path):
    bad = tmp_path / "legacy.pt"
    bad.write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(ValueError, match="zip-format"):
        inspect_checkpoint(bad)
    z = tmp_path / "plain.pt"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("x.txt", "hi")
    with pytest.raises(ValueError, match="data.pkl"):
        inspect_checkpoint(z)


def _cli(args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "tensorearch", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8")


def test_cli_inspect_compare_and_adapt_accept_pt(tmp_path):
    torch.manual_seed(0)
    a = _save(tmp_path, TinyLM(), "a.pt")
    m = TinyLM()
    with torch.no_grad():
        m.layers[2].ffn.w3.weight.mul_(10)          # one layer blown up
    b = _save(tmp_path, m, "b.pt")

    r = _cli(["inspect", str(a), "--json"])
    r.check_returncode()
    rep = json.loads(r.stdout)
    assert rep["system"]["name"] == "a.pt" and len(rep["slices"]) == 8

    r = _cli(["compare", str(a), str(b), "--json"])
    r.check_returncode()

    out = tmp_path / "a_trace.json"
    r = _cli(["adapt", "--adapter", "checkpoint", "--input", str(a), "--output", str(out),
              "--batch-size", "2", "--latency-ms", "5", "--tokens-per-sec", "1000", "--device", "cpu"])
    r.check_returncode()
    trace = json.loads(out.read_text(encoding="utf-8"))
    assert trace["system"]["measured_latency_ms"] == 5 and trace["system"]["device"] == "cpu"
    r = _cli(["inspect", str(out), "--json"])               # adapt output reloads
    r.check_returncode()
    assert json.loads(r.stdout)["summary"] == trace["summary"]

    bb = inspect_checkpoint(b)["buckets"]
    aa = inspect_checkpoint(a)["buckets"]
    assert bb["blk2.ffn"].summary()["weight_norm"] > 3 * aa["blk2.ffn"].summary()["weight_norm"]


def test_compare_reports_per_slice_weight_norms(tmp_path):
    torch.manual_seed(0)
    a = _save(tmp_path, TinyLM(), "a.pt")
    torch.manual_seed(0)
    m = TinyLM()
    with torch.no_grad():
        m.layers[2].ffn.w3.weight.mul_(10)
    b = _save(tmp_path, m, "b.pt")
    ga, gb = graph_from_checkpoint(a), graph_from_checkpoint(b)

    r = _cli(["compare", str(a), str(b), "--json"])
    r.check_returncode()
    w = json.loads(r.stdout)["weights"]
    rows = {row["slice_id"]: row for row in w["slices"]}
    assert w["matched_slices"] == 8 and not w["only_left"] and not w["only_right"]
    ffn_a = next(s for s in ga.slices if s.slice_id == "blk2.ffn").metadata["weight_norm"]
    ffn_b = next(s for s in gb.slices if s.slice_id == "blk2.ffn").metadata["weight_norm"]
    assert rows["blk2.ffn"]["left_weight_norm"] == pytest.approx(ffn_a)
    assert rows["blk2.ffn"]["norm_delta_pct"] == pytest.approx((ffn_b - ffn_a) / ffn_a * 100)
    assert rows["blk2.ffn"]["norm_delta_pct"] > 100
    for sid in ("embed", "blk0.attn", "blk1.ffn", "lm_head"):      # same seed: untouched
        assert rows[sid]["norm_delta_pct"] == pytest.approx(0.0, abs=1e-9)
    assert rows["lm_head"]["tied_to"] == "embed"
    assert w["max_abs_delta_pct"] == pytest.approx(rows["blk2.ffn"]["norm_delta_pct"])
    assert w["left_total_params"] == w["right_total_params"] == sum(p.numel() for p in m.parameters())
    assert w["global_norm_delta_pct"] > 0

    r = _cli(["compare", str(a), str(b)])
    r.check_returncode()
    text = r.stdout.splitlines()
    i = text.index("top 8 slices by |norm change|:")
    assert text[i + 1].split()[0] == "blk2.ffn"
    assert any(line.startswith("global_norm=") for line in text)


def test_compare_without_weights_has_no_weight_section():
    ex = ROOT / "examples"
    traces = sorted(p for p in ex.glob("*.json") if "trace" in p.name)[:2]
    if len(traces) < 2:
        pytest.skip("need two example traces")
    r = _cli(["compare", str(traces[0]), str(traces[1]), "--json"])
    r.check_returncode()
    assert "weights" not in json.loads(r.stdout)
