"""palingenesis.merge on small synthetic checkpoints (no model downloads)."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from palingenesis import merge as M

NAMES = ["model.embed.weight", "model.layers.0.w", "model.layers.1.w", "lm_head.weight"]
SHAPES = {
    "model.embed.weight": (6, 4),
    "model.layers.0.w": (4, 4),
    "model.layers.1.w": (4, 4),
    "lm_head.weight": (6, 4),
}


def make(path, seed, *, shards=1, dtype=torch.bfloat16, names=NAMES, extra=None, files=True):
    """A checkpoint dir: tensors (seeded), sharded into `shards` files with an index when > 1, plus config files."""
    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    tensors = {n: torch.randn(SHAPES[n], generator=g).to(dtype) for n in names}
    tensors.update(extra or {})
    keys = list(tensors)
    if shards == 1:
        save_file(tensors, str(path / "model.safetensors"))
    else:
        weight_map = {}
        for i in range(shards):
            part = {k: tensors[k] for k in keys[i::shards]}
            fname = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
            save_file(part, str(path / fname))
            weight_map.update({k: fname for k in part})
        (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    if files:
        (path / "config.json").write_text(json.dumps({"model_type": "toy", "seed": seed}))
        (path / "chat_template.jinja").write_text("{{ messages }}")
        (path / "training_meta.json").write_text("{}")
    return path


def weights(path):
    out = {}
    for f in sorted(path.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def test_interpolate_math_dtype_layout_and_files(tmp_path):
    a, b = make(tmp_path / "a", 0, shards=2), make(tmp_path / "b", 1, shards=1)  # different sharding: matched by name
    r = M.interpolate(a, b, 0.3, tmp_path / "out")
    wa, wb, wo = weights(a), weights(b), weights(tmp_path / "out")
    for n in NAMES:
        expect = (0.7 * wa[n].float() + 0.3 * wb[n].float()).to(torch.bfloat16)
        assert wo[n].dtype == torch.bfloat16 and torch.equal(wo[n], expect)
    # the output mirrors the template (the start): its two shards and index, its config; training files are not copied
    assert sorted(p.name for p in (tmp_path / "out").glob("*.safetensors")) == sorted(
        p.name for p in a.glob("*.safetensors")
    )
    index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(NAMES) and index["metadata"]["total_size"] > 0
    assert json.loads((tmp_path / "out" / "config.json").read_text())["seed"] == 0
    assert (tmp_path / "out" / "chat_template.jinja").exists() and not (
        tmp_path / "out" / "training_meta.json"
    ).exists()
    cfg = json.loads((tmp_path / "out" / "merge_config.json").read_text())
    assert cfg["method"] == "interpolate" and cfg["lam"] == 0.3 and [s["coef"] for s in cfg["sources"]] == [0.7, 0.3]
    assert r.tensors == len(NAMES) and r.from_template == 0


def test_soup_linear_and_weight_check(tmp_path):
    ms = [make(tmp_path / f"m{i}", i) for i in range(3)]
    M.soup(ms, tmp_path / "soup")
    ws = [weights(m) for m in ms]
    wo = weights(tmp_path / "soup")
    for n in NAMES:
        assert torch.equal(wo[n], (sum(w[n].float() for w in ws) / 3).to(torch.bfloat16))
    with pytest.raises(M.MergeError, match="sum to"):
        M.linear(ms[:2], [0.5, 0.6], tmp_path / "bad")
    M.linear(ms[:2], [1.3, -0.3], tmp_path / "extrapolated")  # affine: sums to 1
    M.linear(ms[:2], [0.5, 0.6], tmp_path / "unnorm", unnormalized=True)


def test_task_arithmetic_adds_each_delta_to_the_base(tmp_path):
    base, a, b = make(tmp_path / "base", 0), make(tmp_path / "a", 1), make(tmp_path / "b", 2)
    M.task_arithmetic(base, [a, b], [1.0, 0.4], tmp_path / "out", dtype="fp32")
    wbase, wa, wb, wo = weights(base), weights(a), weights(b), weights(tmp_path / "out")
    for n in NAMES:
        expect = wa[n].float() + 0.4 * (wb[n].float() - wbase[n].float())  # = A + lam (B - base)
        assert wo[n].dtype == torch.float32 and torch.allclose(wo[n], expect, atol=1e-6)


def test_missing_tensors_error_or_template(tmp_path):
    full = make(tmp_path / "full", 0)
    partial = make(tmp_path / "partial", 1, names=NAMES[:2])
    with pytest.raises(M.MergeError, match="missing"):
        M.interpolate(full, partial, 0.5, tmp_path / "out")
    r = M.interpolate(full, partial, 0.5, tmp_path / "out", missing="template")
    assert r.from_template == 2
    wf, wo = weights(full), weights(tmp_path / "out")
    assert torch.equal(wo["lm_head.weight"], wf["lm_head.weight"])


def test_materialize_completes_a_partial_fp32_checkpoint(tmp_path):
    export = make(
        tmp_path / "export", 0, extra={"visual.patch.weight": torch.ones(3, 3, dtype=torch.bfloat16)}, shards=2
    )
    ckpt = make(tmp_path / "ckpt", 5, dtype=torch.float32, files=False)  # text-only training save, fp32, no files
    r = M.materialize(ckpt, export, tmp_path / "out")
    wc, we, wo = weights(ckpt), weights(export), weights(tmp_path / "out")
    assert set(wo) == set(we) and r.from_template == 1
    for n in NAMES:
        assert wo[n].dtype == torch.bfloat16 and torch.equal(wo[n], wc[n].to(torch.bfloat16))
    assert torch.equal(wo["visual.patch.weight"], we["visual.patch.weight"])
    assert (tmp_path / "out" / "config.json").exists()


def test_shape_mismatch_nonfinite_extra_and_existing_out(tmp_path):
    a = make(tmp_path / "a", 0)
    b = tmp_path / "b"
    b.mkdir()
    bad = {n: torch.zeros(SHAPES[n]).to(torch.bfloat16) for n in NAMES}
    bad["lm_head.weight"] = torch.zeros(7, 4, dtype=torch.bfloat16)
    save_file(bad, str(b / "model.safetensors"))
    with pytest.raises(M.MergeError, match="shape"):
        M.interpolate(a, b, 0.5, tmp_path / "o1")
    c = tmp_path / "c"
    c.mkdir()
    inf = {n: torch.full(SHAPES[n], float("inf"), dtype=torch.float32) for n in NAMES}
    save_file(inf, str(c / "model.safetensors"))
    with pytest.raises(M.MergeError, match="non-finite"):
        M.interpolate(a, c, 0.5, tmp_path / "o2")
    d = make(tmp_path / "d", 1, extra={"extra.w": torch.zeros(2, dtype=torch.bfloat16)})
    with pytest.raises(M.MergeError, match="not in the template"):
        M.interpolate(a, d, 0.5, tmp_path / "o3")
    M.interpolate(a, d, 0.5, tmp_path / "o3", extra="drop")
    with pytest.raises(M.MergeError, match="not empty"):
        M.interpolate(a, d, 0.5, tmp_path / "o3", extra="drop")
    M.interpolate(a, d, 0.5, tmp_path / "o3", extra="drop", overwrite=True)


def test_integer_buffers_are_copied_and_must_agree(tmp_path):
    ids = torch.arange(5)
    a = make(tmp_path / "a", 0, extra={"pos_ids": ids})
    b = make(tmp_path / "b", 1, extra={"pos_ids": ids})
    M.interpolate(a, b, 0.5, tmp_path / "out")
    assert torch.equal(weights(tmp_path / "out")["pos_ids"], ids)
    c = make(tmp_path / "c", 2, extra={"pos_ids": ids + 1})
    with pytest.raises(M.MergeError, match="non-float"):
        M.interpolate(a, c, 0.5, tmp_path / "out2")


def test_cli(tmp_path, capsys):
    a, b, base = make(tmp_path / "a", 0), make(tmp_path / "b", 1), make(tmp_path / "base", 2)
    assert M.main(["interpolate", str(a), str(b), "--lam", "0.3", "-o", str(tmp_path / "i")]) == 0
    assert M.main(["linear", f"{a}:0.25", f"{b}:0.75", "-o", str(tmp_path / "l")]) == 0
    assert M.main(["soup", str(a), str(b), "-o", str(tmp_path / "s")]) == 0
    assert M.main(["task-arithmetic", "--base", str(base), f"{a}:1", f"{b}:0.3", "-o", str(tmp_path / "t")]) == 0
    assert M.main(["materialize", str(a), "--template", str(b), "-o", str(tmp_path / "m")]) == 0
    assert M.main(["linear", f"{a}:0.5", f"{b}:0.6", "-o", str(tmp_path / "bad")]) == 1  # weights do not sum to 1
    assert "sum to" in capsys.readouterr().err
    wa, wb, wl = weights(a), weights(b), weights(tmp_path / "l")
    assert torch.equal(
        wl["model.embed.weight"],
        (0.25 * wa["model.embed.weight"].float() + 0.75 * wb["model.embed.weight"].float()).to(torch.bfloat16),
    )


def test_model_stock_ratio_math():
    base = torch.zeros(4, 4)
    d = torch.randn(4, 4)
    # identical task vectors: c = 1 -> t = 1 (the average); orthogonal: c = 0 -> t = 0 (the base)
    assert torch.isclose(M.stock_ratio(base, [base + d, base + d]), torch.tensor([1.0])).all()
    e = torch.zeros(4, 4)
    e[0, 0] = 1.0
    f = torch.zeros(4, 4)
    f[1, 1] = 1.0
    assert torch.isclose(M.stock_ratio(base, [e, f]), torch.tensor([0.0])).all()
    # opposite task vectors (c = -1) are clamped to the base, not extrapolated
    assert M.stock_ratio(base, [base + d, base - d]).item() == 0.0
    # k = 3, c = 0.5 -> t = 3 * .5 / (1 + 2 * .5) = .75 ; built from unit vectors with pairwise cosine .5
    v = [
        torch.tensor([1.0, 0, 0]),
        torch.tensor([0.5, 0.75**0.5, 0]),
        torch.tensor([0.5, 0.75**0.5 / 3, (2 / 3) ** 0.5]),
    ]
    t = M.stock_ratio(torch.zeros(3), v)
    assert torch.isclose(t, torch.tensor([0.75]), atol=1e-5).all()
    # filter_wise: one t per output row
    assert M.stock_ratio(base, [base + d, base + 2 * d], filter_wise=True).shape == (4,)
    with pytest.raises(M.MergeError):
        M.stock_ratio(base, [d])


def test_model_stock_merge_and_config(tmp_path):
    base = make(tmp_path / "base", 0, dtype=torch.float32)
    wb = weights(base)
    paths = []
    for i in range(3):  # fine-tunes = base + shared update + private noise
        g = torch.Generator().manual_seed(100 + i)
        shared = {n: torch.ones(SHAPES[n]) for n in NAMES}
        p = tmp_path / f"m{i}"
        p.mkdir()
        save_file(
            {n: wb[n] + shared[n] + 0.5 * torch.randn(SHAPES[n], generator=g) for n in NAMES},
            str(p / "model.safetensors"),
        )
        (p / "config.json").write_text("{}")
        paths.append(p)
    M.model_stock(base, paths, tmp_path / "out")
    wo, ws = weights(tmp_path / "out"), [weights(p) for p in paths]
    cfg = json.loads((tmp_path / "out" / "merge_config.json").read_text())
    assert cfg["method"] == "model_stock" and set(cfg["t"]) == set(NAMES)
    for n in NAMES:
        t = M.stock_ratio(wb[n], [w[n] for w in ws])
        expect = wb[n] + t * (torch.stack([w[n] for w in ws]).mean(0) - wb[n])
        assert torch.allclose(wo[n], expect, atol=1e-6)
        assert 0.0 < cfg["t"][n] < 1.0  # partial agreement: between the base and the average
    assert M.main(["model-stock", "--base", str(base), *map(str, paths), "-o", str(tmp_path / "cli")]) == 0


def test_ram_unique_kept_shared_averaged(tmp_path):
    base = make(tmp_path / "base", 0, dtype=torch.float32)
    wb = weights(base)
    deltas = []
    for i, p in enumerate((tmp_path / "a", tmp_path / "b")):
        p.mkdir()
        d = {n: torch.zeros(SHAPES[n]) for n in NAMES}
        for n in NAMES:
            d[n][0, 0] = 1.0 + i  # shared: both change element (0, 0)
            d[n][1 + i, 1] = 3.0  # unique: a changes (1, 1), b changes (2, 1)
        save_file({n: wb[n] + d[n] for n in NAMES}, str(p / "model.safetensors"))
        (p / "config.json").write_text("{}")
        deltas.append(d)
    M.ram(base, [tmp_path / "a", tmp_path / "b"], tmp_path / "out")
    wo = weights(tmp_path / "out")
    for n in NAMES:
        got = wo[n] - wb[n]
        assert torch.isclose(got[0, 0], torch.tensor(1.5))  # shared: mean of 1 and 2
        assert torch.isclose(got[1, 1], torch.tensor(3.0)) and torch.isclose(
            got[2, 1], torch.tensor(3.0)
        )  # unique: whole
        assert got.abs().sum() == got[0, 0].abs() + got[1, 1].abs() + got[2, 1].abs()  # inactive: base
    cfg = json.loads((tmp_path / "out" / "merge_config.json").read_text())
    assert cfg["method"] == "ram" and cfg["unique_share"] > 0 and cfg["shared_share"] > 0
    assert (
        M.main(["ram", "--base", str(base), str(tmp_path / "a"), str(tmp_path / "b"), "-o", str(tmp_path / "c")]) == 0
    )


def test_transplant_multi_parent_and_cli(tmp_path, capsys):
    # Branched tree: p -> s659, and p -> s660 -> s661
    p = make(tmp_path / "p", 0, dtype=torch.float32)
    s659 = make(tmp_path / "s659", 1, dtype=torch.float32)
    s660 = make(tmp_path / "s660", 2, dtype=torch.float32)
    s661 = make(tmp_path / "s661", 3, dtype=torch.float32)
    report = M.transplant(
        s660,
        [(s660, s661, 0.8), (p, s659, 0.35)],
        tmp_path / "out",
        dtype="fp32",
    )
    wp, w59, w60, w61, wo = weights(p), weights(s659), weights(s660), weights(s661), weights(tmp_path / "out")
    for n in NAMES:
        expect = w60[n] + 0.8 * (w61[n] - w60[n]) + 0.35 * (w59[n] - wp[n])
        assert wo[n].dtype == torch.float32 and torch.allclose(wo[n], expect, atol=1e-6)
    cfg = json.loads((tmp_path / "out" / "merge_config.json").read_text())
    assert cfg["method"] == "transplant" and cfg["anchor"] == str(s660) and len(cfg["deltas"]) == 2
    assert cfg["deltas"][1]["weight"] == 0.35 and report.tensors == len(NAMES)
    assert (
        M.main(
            [
                "transplant",
                "--anchor",
                str(s660),
                f"{s660}:{s661}:0.8",
                f"{p}:{s659}:0.35",
                "-o",
                str(tmp_path / "cli"),
                "--dtype",
                "fp32",
            ]
        )
        == 0
    )
    for n in NAMES:
        assert torch.allclose(weights(tmp_path / "cli")[n], wo[n], atol=1e-6)
    assert M.main(["transplant", "--anchor", str(s660), f"{s660}:{s661}", "-o", str(tmp_path / "bad")]) == 1
    assert "START:END:WEIGHT" in capsys.readouterr().err


def test_classify_module_across_architectures():
    assert M.classify_module("model.embed_tokens.weight") == "embed_head"
    assert M.classify_module("lm_head.weight") == "embed_head"
    assert M.classify_module("transformer.wte.weight") == "embed_head"
    assert M.classify_module("model.shared.weight") == "embed_head"
    assert M.classify_module("model.layers.0.linear_attn.in_proj_qkv.weight") == "linear_attn"
    assert M.classify_module("backbone.layers.3.mixer.mamba.dt_proj.weight") == "linear_attn"
    assert M.classify_module("model.layers.3.self_attn.q_proj.weight") == "self_attn"
    assert M.classify_module("transformer.h.0.attn.c_attn.weight") == "self_attn"
    assert M.classify_module("model.layers.0.mlp.gate_proj.weight") == "mlp"
    assert M.classify_module("model.layers.0.block_sparse_moe.experts.0.w1.weight") == "mlp"
    assert M.classify_module("model.layers.0.input_layernorm.weight") == "norm"
    assert M.classify_module("model.visual.patch_embed.proj.weight") == "vision"
    assert M.classify_module("custom.misc.tensor") == "other"


def test_selective_transplant_and_module_geometry(tmp_path, capsys):
    # Richer checkpoint mimicking embed_head + linear_attn + self_attn + mlp + norm
    arch_names = [
        "model.embed_tokens.weight",
        "model.layers.0.linear_attn.in_proj.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "lm_head.weight",
    ]
    base_dir = tmp_path / "base"
    rl_dir = tmp_path / "rl"
    base_dir.mkdir()
    rl_dir.mkdir()
    base_w = {n: torch.zeros((4, 4), dtype=torch.float32) for n in arch_names}
    rl_w = {n: base_w[n].clone() for n in arch_names}
    # Put 90%+ L2 energy in embed_head, modest drift in mlp and linear_attn
    rl_w["model.embed_tokens.weight"] += 3.0
    rl_w["lm_head.weight"] += 3.0
    rl_w["model.layers.0.mlp.down_proj.weight"] += 0.5
    rl_w["model.layers.0.linear_attn.in_proj.weight"] += 0.25
    save_file(base_w, str(base_dir / "model.safetensors"))
    save_file(rl_w, str(rl_dir / "model.safetensors"))
    (base_dir / "config.json").write_text("{}")
    (rl_dir / "config.json").write_text("{}")

    # Module-wise geometry exposes embed_head dominance
    geo = M.delta_geometry([(base_dir, rl_dir)], eps=1e-5, labels=["rl"], by_module=True)
    bm = geo["by_module"]
    assert set(bm) == {"embed_head", "linear_attn", "self_attn", "mlp", "norm"}
    assert bm["embed_head"]["deltas"][0]["energy_share"] > 0.95
    assert bm["mlp"]["deltas"][0]["l2_norm"] == pytest.approx(2.0, rel=1e-4)
    assert bm["self_attn"]["deltas"][0]["l2_norm"] == 0.0
    assert M.main(["geometry", f"rl={base_dir}:{rl_dir}", "--by-module", "--json"]) == 0
    cli_geo = json.loads(capsys.readouterr().out)
    assert cli_geo["by_module"]["embed_head"]["deltas"][0]["energy_share"] > 0.95
    assert M.main(["geometry", f"rl={base_dir}:{rl_dir}", "--by-module"]) == 0
    assert "  By module\n" in capsys.readouterr().out

    # Selective transplant excluding embed_head leaves embed_tokens & lm_head at base while grafting trunk
    M.transplant(base_dir, [(base_dir, rl_dir, 1.0)], tmp_path / "no_embed", exclude=["embed_head"], dtype="fp32")
    wo = weights(tmp_path / "no_embed")
    assert torch.equal(wo["model.embed_tokens.weight"], base_w["model.embed_tokens.weight"])
    assert torch.equal(wo["lm_head.weight"], base_w["lm_head.weight"])
    assert torch.allclose(wo["model.layers.0.mlp.down_proj.weight"], rl_w["model.layers.0.mlp.down_proj.weight"])
    assert torch.allclose(
        wo["model.layers.0.linear_attn.in_proj.weight"], rl_w["model.layers.0.linear_attn.in_proj.weight"]
    )
    cfg = json.loads((tmp_path / "no_embed" / "merge_config.json").read_text())
    assert cfg["exclude"] == ["embed_head"] and cfg["untouched_tensors"] == 2 and cfg["transplanted_tensors"] == 4

    # Selective transplant with --include via CLI (by bucket or substring)
    assert (
        M.main(
            [
                "transplant",
                "--anchor",
                str(base_dir),
                f"{base_dir}:{rl_dir}:0.5",
                "--include",
                "mlp",
                "-o",
                str(tmp_path / "only_mlp"),
                "--dtype",
                "fp32",
            ]
        )
        == 0
    )
    w_mlp = weights(tmp_path / "only_mlp")
    assert torch.allclose(w_mlp["model.layers.0.mlp.down_proj.weight"], torch.full((4, 4), 0.25))
    assert torch.equal(
        w_mlp["model.layers.0.linear_attn.in_proj.weight"], base_w["model.layers.0.linear_attn.in_proj.weight"]
    )
    assert torch.equal(w_mlp["model.embed_tokens.weight"], base_w["model.embed_tokens.weight"])


def test_delta_geometry_norms_cosines_signs_and_cli(tmp_path, capsys):
    base = make(tmp_path / "base", 0, dtype=torch.float32)
    wb = weights(base)

    def write_delta(name, fn):
        d = tmp_path / name
        d.mkdir()
        save_file({n: wb[n] + fn(n) for n in NAMES}, str(d / "model.safetensors"))
        (d / "config.json").write_text("{}")
        return d

    # d0: positive on row 0; d1: collinear 2*d0; d2: orthogonal on row 1; d3: opposite on row 0
    def row_mask(n, row, val):
        t = torch.zeros(SHAPES[n], dtype=torch.float32)
        t[row, :] = val
        return t

    m0 = write_delta("m0", lambda n: row_mask(n, 0, 1.0))
    m1 = write_delta("m1", lambda n: row_mask(n, 0, 2.0))
    m2 = write_delta("m2", lambda n: row_mask(n, 1, 1.0))
    m3 = write_delta("m3", lambda n: row_mask(n, 0, -1.0))

    res = M.delta_geometry(
        [(base, m0), (base, m1), (base, m2), (base, m3)],
        eps=0.5,
        labels=["d0", "d1", "d2", "d3"],
    )
    assert res["tensors"] == len(NAMES) and res["changed_tensors"] == len(NAMES)
    assert pytest.approx(res["deltas"][1]["l2_norm"], rel=1e-5) == 2.0 * res["deltas"][0]["l2_norm"]
    assert res["cosine"][0][1] == pytest.approx(1.0, abs=1e-4)
    assert res["cosine"][0][2] == pytest.approx(0.0, abs=1e-4)
    assert res["cosine"][0][3] == pytest.approx(-1.0, abs=1e-4)
    assert res["sign_agreement"][0][1] == pytest.approx(1.0, abs=1e-4)
    assert res["sign_agreement"][0][3] == pytest.approx(0.0, abs=1e-4)
    assert res["sign_agreement"][0][2] is None  # disjoint active supports

    assert M.main(["geometry", f"a={base}:{m0}", f"b={base}:{m2}", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert [d["label"] for d in parsed["deltas"]] == ["a", "b"] and parsed["cosine"][0][1] == 0.0
    assert M.main(["geometry", f"a={base}:{m0}", f"b={base}:{m1}"]) == 0
    assert "  Cosine\n" in capsys.readouterr().out
    assert M.main(["geometry", "badspec"]) == 1
    assert "START:END" in capsys.readouterr().err


def test_output_that_is_an_input_is_refused_before_anything_is_deleted(tmp_path):
    a, b = make(tmp_path / "runs" / "a", 0), make(tmp_path / "runs" / "b", 1)
    before = weights(a)
    for out in (a, b, tmp_path / "runs"):  # an input itself, or a directory that holds one
        with pytest.raises(M.MergeError, match="input"):
            M.interpolate(a, b, 0.3, out, overwrite=True)
    with pytest.raises(M.MergeError, match="input"):
        M.task_arithmetic(a, [b], [1.0], a, template=b, overwrite=True)  # the base counts as an input
    assert M.main(["soup", str(a), str(b), "-o", str(a), "--overwrite"]) == 1
    after = weights(a)
    assert (b / "model.safetensors").exists() and all(torch.equal(before[n], after[n]) for n in NAMES)
    M.interpolate(a, b, 0.3, a / "merged")  # a new directory inside an input deletes nothing


def test_model_stock_with_one_model_fails_before_the_output_is_replaced(tmp_path):
    base, a = make(tmp_path / "base", 0), make(tmp_path / "a", 1)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("previous result")
    with pytest.raises(M.MergeError, match="at least two"):
        M.model_stock(base, [a], out, overwrite=True)
    assert (out / "keep.txt").exists()


# ------------------------------------------------------------------ what the commands print


def test_merge_report_names_the_sources_the_edit_and_the_next_command(tmp_path, capsys):
    a, b = make(tmp_path / "a", 0, shards=2), make(tmp_path / "b", 1)
    out = tmp_path / "out"
    assert M.main(["interpolate", str(a), str(b), "--lam", "0.3", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert f"interpolate: 4 tensors -> {out}\n" in text  # the line of MergeReport, whole
    assert f"0.7  {a}" in text and f"0.3  {b}" in text
    assert "running: merging  4 tensors" in text and "2 weight files" in text
    assert "projection" in text and f"against {a}" in text
    assert f"pgs eval --model {out} " in text and "\x1b" not in text


@pytest.mark.parametrize(
    "command, expected",
    [
        (["ram", "--base", "{base}", "{a}", "{b}"], "by several"),
        (["model-stock", "--base", "{base}", "{a}", "{b}"], "Step t"),
        (["consensus", "{base}", "{a}", "{b}"], "denoised"),
        (["transplant", "--anchor", "{base}", "{a}:{b}:0.5", "--exclude", "embed_head"], "left at the anchor"),
    ],
)
def test_merge_report_shows_what_the_method_recorded(command, expected, tmp_path, capsys):
    paths = {n: make(tmp_path / n, i) for i, n in enumerate(("base", "a", "b"))}
    assert M.main([c.format(**paths) for c in command] + ["-o", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert expected in text
    if command[0] == "transplant":  # its sources' coefficients in merge_config.json are not the weights
        assert f"0.5 x ({paths['b']} - {paths['a']})" in text


def test_cli_errors_name_the_options_of_the_subcommand(tmp_path, capsys):
    a, b = make(tmp_path / "a", 0), make(tmp_path / "b", 1, names=NAMES[:-1])
    out = tmp_path / "out"
    assert M.main(["soup", str(a), str(b), "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "--missing template" in err and "missing='template'" not in err
    assert f"stopped while writing {out}" in err
    (out / "x").write_text("")
    assert M.main(["soup", str(a), str(a), "-o", str(out)]) == 1  # refused: nothing was touched
    err = capsys.readouterr().err
    assert "--overwrite" in err and "incomplete" not in err
    with pytest.raises(M.MergeError, match="overwrite=True"):  # the Python API keeps its own names
        M.soup([a, a], out)


def test_a_materialized_tied_head_is_not_counted_as_the_template_s(tmp_path, capsys):
    embed = {"model.embed_tokens.weight": torch.ones(6, 4)}
    ckpt = make(tmp_path / "ckpt", 0, names=NAMES[1:3], extra=embed)
    template = make(tmp_path / "template", 1, names=NAMES[1:], extra=embed)
    (template / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))
    out = tmp_path / "out"
    assert M.main(["materialize", str(ckpt), "--template", str(template), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "copied from the template" not in text and "lm_head.weight: the checkpoint's embedding" in text
    assert json.loads((out / "merge_config.json").read_text())["from_template"] == 0


def test_geometry_of_an_unchanged_model_and_of_differing_tensor_sets(tmp_path, capsys, caplog):
    base, a = make(tmp_path / "base", 0), make(tmp_path / "a", 1)
    part = make(tmp_path / "part", 0, names=NAMES[:-1])
    pairs = [f"same={base}:{base}", f"a={base}:{a}"]
    assert M.main(["geometry", *pairs, "--by-module"]) == 0
    text = capsys.readouterr().out
    assert "4 of 4 tensors changed" in text and "Sign agreement" in text and "Cosine by module" in text
    cosine = text.split("  Cosine\n")[1].splitlines()
    assert cosine[1].split() == ["same", "-", "-"] and cosine[2].split() == ["a", "-", "1.0000"]
    assert M.main(["geometry", f"{base}:{part}"]) == 1
    assert "--missing intersect" in capsys.readouterr().err
    assert M.main(["geometry", f"{base}:{part}", "--missing", "intersect", "--json"]) == 0
    json.loads(capsys.readouterr().out)  # progress and titles go to stderr
    assert "1 of 4 tensors are not in every checkpoint" in caplog.text


def _search(monkeypatch, tmp_path, scores, *options):
    """`pgs merge search` over two models, with an evaluator that returns `scores` one after the other."""
    a, b = make(tmp_path / "a", 0), make(tmp_path / "b", 1)
    values = iter(scores)

    def evaluate(path):
        value = next(values)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(M, "_eval_cmd_runner", lambda command: evaluate)
    args = ["search", str(a), str(b), "--eval-cmd", "x", "--lambdas", "0.25", "--exclude-blocks", ""]
    return M.main([*args, *options])


def test_search_prints_scores_as_they_come(monkeypatch, tmp_path, capsys):
    error = M.MergeError("eval-cmd failed (exit 1): boom")
    assert _search(monkeypatch, tmp_path, [0.25, 0.5, error]) == 1
    captured = capsys.readouterr()
    assert "0.2500" in captured.out and "model_1:b" in captured.out and "running: evaluating soup_equal" in captured.out
    assert "boom" in captured.err


def test_search_report(monkeypatch, tmp_path, capsys):
    scores = [{"scores": [0, 0, 1, 0], "tokens": 300}, {"scores": [1, 1, 1, 1], "tokens": 200}, 0.5, 0.5]
    out = tmp_path / "best"
    assert _search(monkeypatch, tmp_path, scores, "-o", str(out)) == 0
    text = capsys.readouterr().out
    assert "winner: model_1:b, score 1.0000" in text and "no merge scored higher" in text
    assert f"Written to {out}" in text and "+0.7500 [" in text and "tokens" in text
    assert "Pareto" not in text  # one metric: its front is the best score


def test_search_pareto_front_and_no_output(monkeypatch, tmp_path, capsys):
    scores = [{"score": s, "short": 1 - s} for s in (0.1, 0.2, 0.9, 0.3)]
    assert _search(monkeypatch, tmp_path, scores, "--pareto", "score,short") == 0
    text = capsys.readouterr().out
    assert "on the Pareto front" in text and "-o OUT writes the winner" in text and "no merge scored" not in text


def test_search_without_a_valid_score(monkeypatch, tmp_path, capsys):
    out = tmp_path / "best"
    assert _search(monkeypatch, tmp_path, [float("nan")] * 4, "-o", str(out)) == 0
    assert "Nothing was written" in capsys.readouterr().out and not out.exists()


def _save_ckpt(path, tensors):
    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.clone() for k, v in tensors.items()}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    return path


def test_delta_geometry_ulp1_share(tmp_path, capsys):
    u = 2.0**-7  # exact bf16 1-ULP in [1.0, 2.0)
    base_t = (1.0 + torch.arange(16, dtype=torch.float32).reshape(4, 4) * u).to(torch.bfloat16)
    attn_k = "model.layers.0.self_attn.q_proj.weight"
    mlp_k = "model.layers.0.mlp.down_proj.weight"
    base = _save_ckpt(tmp_path / "base", {attn_k: base_t, mlp_k: base_t})

    # m1: self_attn moves by +1 ULP (100% 1-ULP), mlp moves half by +1 ULP and half by +3 ULP (50% 1-ULP)
    mlp_m1 = base_t.float().clone()
    mlp_m1[:2] += u
    mlp_m1[2:] += 3 * u
    m1 = _save_ckpt(
        tmp_path / "m1", {attn_k: (base_t.float() + u).to(torch.bfloat16), mlp_k: mlp_m1.to(torch.bfloat16)}
    )

    # m2: all elements move by +3 ULP (0% 1-ULP)
    m2 = _save_ckpt(
        tmp_path / "m2",
        {attn_k: (base_t.float() + 3 * u).to(torch.bfloat16), mlp_k: (base_t.float() + 3 * u).to(torch.bfloat16)},
    )

    geo = M.delta_geometry([(base, m1), (base, m2), (base, base)], labels=["one", "three", "same"], by_module=True)
    assert geo["deltas"][0]["ulp1_share"] == pytest.approx(0.75, abs=1e-4)
    assert geo["deltas"][1]["ulp1_share"] == 0.0
    assert geo["deltas"][2]["ulp1_share"] is None
    assert geo["by_module"]["self_attn"]["deltas"][0]["ulp1_share"] == 1.0
    assert geo["by_module"]["mlp"]["deltas"][0]["ulp1_share"] == 0.5
    assert geo["by_module"]["self_attn"]["deltas"][1]["ulp1_share"] == 0.0

    # fp32 pairs report ulp1_share=None
    f0 = _save_ckpt(tmp_path / "f0", {attn_k: base_t.float()})
    f1 = _save_ckpt(tmp_path / "f1", {attn_k: base_t.float() + u})
    assert M.delta_geometry([(f0, f1)])["deltas"][0]["ulp1_share"] is None

    # CLI table displays ulp1 column cleanly
    assert M.main(["geometry", f"one={base}:{m1}", f"three={base}:{m2}", f"same={base}:{base}", "--by-module"]) == 0
    out = capsys.readouterr().out
    assert "ulp1" in out and "75.0%" in out and "0.0%" in out


def test_consensus_five_regimes_bf16_fp32_even_k_and_cli(tmp_path, capsys):
    u = 2.0**-7  # exact bf16 1-ULP at 1.5
    w = 1.5

    def build_three(prefix, dtype):
        t0 = torch.full((6, 4), w, dtype=torch.float32)
        t1 = t0.clone()
        t2 = t0.clone()
        # Row 0: (0, 0, 0)         unchanged
        # Row 1: (0, 0, +1u)       single 1-ULP jitter -> exact 0 (erased)
        t2[1] += u
        # Row 2: (0, 0, +2u)       single 2-ULP signal -> +2/3 u (fp32) / +1u (bf16)
        t2[2] += 2 * u
        # Row 3: (0, +1u, +1u)     2-of-3 consensus -> exact +1u (preserved, zero dilution)
        t1[3] += u
        t2[3] += u
        # Row 4: (0, +2u, +2u)     outlier damping -> +4/3 u (fp32) / +1u (bf16)
        t1[4] += 2 * u
        t2[4] += 2 * u
        # Row 5: (0, +1u, 0)       transient middle spike -> exact 0 (erased)
        t1[5] += u
        return [_save_ckpt(tmp_path / f"{prefix}_{i}", {"w": t.to(dtype)}) for i, t in enumerate((t0, t1, t2))]

    # 1. BF16 sources -> BF16 output (auto ULP threshold)
    bf_models = build_three("bf", torch.bfloat16)
    M.consensus(bf_models, tmp_path / "out_bf16")
    wo_bf = weights(tmp_path / "out_bf16")["w"]
    assert wo_bf.dtype == torch.bfloat16
    d_bf = wo_bf.float() - w
    assert torch.equal(d_bf[0], torch.zeros(4))
    assert torch.equal(d_bf[1], torch.zeros(4))
    assert torch.allclose(d_bf[2], torch.full((4,), u), atol=0, rtol=0)
    assert torch.allclose(d_bf[3], torch.full((4,), u), atol=0, rtol=0)
    assert torch.allclose(d_bf[4], torch.full((4,), u), atol=0, rtol=0)
    assert torch.equal(d_bf[5], torch.zeros(4))
    cfg = json.loads((tmp_path / "out_bf16" / "merge_config.json").read_text())
    assert cfg["method"] == "consensus" and cfg["threshold"] is None and cfg["ulp_scale"] == 1.0
    assert cfg["unchanged_share"] == pytest.approx(4 / 24, abs=1e-4)
    assert cfg["denoised_share"] == pytest.approx(12 / 24, abs=1e-4)
    assert cfg["preserved_share"] == pytest.approx(8 / 24, abs=1e-4)

    # 2. BF16 sources -> FP32 output (still uses source BF16 ULP, exact fractional results)
    M.consensus(bf_models, tmp_path / "out_bf_to_fp32", dtype="fp32")
    wo_bf32 = weights(tmp_path / "out_bf_to_fp32")["w"]
    assert wo_bf32.dtype == torch.float32
    d_bf32 = wo_bf32 - w
    assert torch.equal(d_bf32[0], torch.zeros(4))
    assert torch.equal(d_bf32[1], torch.zeros(4))
    assert torch.allclose(d_bf32[2], torch.full((4,), 2 * u / 3), atol=1e-6)
    assert torch.allclose(d_bf32[3], torch.full((4,), u), atol=1e-6)
    assert torch.allclose(d_bf32[4], torch.full((4,), 4 * u / 3), atol=1e-6)
    assert torch.equal(d_bf32[5], torch.zeros(4))

    # 3. Pure FP32 sources -> FP32 output with explicit threshold=u
    fp_models = build_three("fp", torch.float32)
    M.consensus(fp_models, tmp_path / "out_fp32", threshold=u)
    d_fp = weights(tmp_path / "out_fp32")["w"] - w
    assert torch.equal(d_fp[0], torch.zeros(4))
    assert torch.equal(d_fp[1], torch.zeros(4))
    assert torch.allclose(d_fp[2], torch.full((4,), 2 * u / 3), atol=1e-6)
    assert torch.allclose(d_fp[3], torch.full((4,), u), atol=1e-6)
    assert torch.allclose(d_fp[4], torch.full((4,), 4 * u / 3), atol=1e-6)
    assert torch.equal(d_fp[5], torch.zeros(4))

    # 4. Pure FP32 default threshold fallback (1e-5 * ulp_scale)
    p0 = _save_ckpt(tmp_path / "p0", {"w": torch.tensor([1.0, 1.0], dtype=torch.float32)})
    p1 = _save_ckpt(tmp_path / "p1", {"w": torch.tensor([1.0, 1.0], dtype=torch.float32)})
    p2 = _save_ckpt(tmp_path / "p2", {"w": torch.tensor([1.0 + 5e-6, 1.0 + 6e-5], dtype=torch.float32)})
    M.consensus([p0, p1, p2], tmp_path / "out_fp_default")
    wp = weights(tmp_path / "out_fp_default")["w"]
    assert wp[0].item() == 1.0  # 5e-6 <= 1e-5: snapped
    assert wp[1].item() == pytest.approx(1.0 + 2e-5, abs=1e-6)  # 6e-5 > 1e-5: kept at 1/3

    # 5. Even K=4 symmetric median
    e0 = _save_ckpt(tmp_path / "e0", {"w": torch.tensor([w, w, w], dtype=torch.float32)})
    e1 = _save_ckpt(tmp_path / "e1", {"w": torch.tensor([w, w + u, w], dtype=torch.float32)})
    e2 = _save_ckpt(tmp_path / "e2", {"w": torch.tensor([w, w + u, w + u], dtype=torch.float32)})
    e3 = _save_ckpt(tmp_path / "e3", {"w": torch.tensor([w + u, w + u, w + u], dtype=torch.float32)})
    M.consensus([e0, e1, e2, e3], tmp_path / "out_k4", threshold=u)
    de = weights(tmp_path / "out_k4")["w"] - w
    assert de[0].item() == 0.0  # (0,0,0,+u) -> 0
    assert de[1].item() == pytest.approx(u, abs=1e-6)  # (0,+u,+u,+u) -> +u
    assert de[2].item() == pytest.approx(0.5 * u, abs=1e-6)  # (0,0,+u,+u) -> exact midpoint +0.5u

    # 6. Error when < 3 models (without touching existing output) and negative threshold
    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    (keep_dir / "keep.txt").write_text("intact")
    with pytest.raises(M.MergeError, match="at least three"):
        M.consensus(bf_models[:2], keep_dir, overwrite=True)
    assert (keep_dir / "keep.txt").exists()
    with pytest.raises(M.MergeError, match="threshold"):
        M.consensus(bf_models, tmp_path / "bad_thresh", threshold=-1.0)

    # 7. CLI end-to-end
    cli_out = tmp_path / "cli_consensus"
    assert M.main(["consensus", *map(str, bf_models), "--ulp-scale", "1.0", "-o", str(cli_out)]) == 0
    cli_text = capsys.readouterr().out
    assert "Consensus" in cli_text and "denoised" in cli_text and "0.3333" not in cli_text
    assert torch.equal(weights(cli_out)["w"], wo_bf)


def test_delta_geometry_mixed_dtypes_warning_and_common_grid(tmp_path, capsys, caplog):
    u = 2.0**-7  # exact bf16 1-ULP at 1.5
    # FP32 base carries sub-bf16 rounding residuals (-0.4u) that vanish once cast to bf16
    base_fp32 = torch.full((4, 4), 1.5 - 0.4 * u, dtype=torch.float32)
    attn_k = "model.layers.0.self_attn.q_proj.weight"
    emb_k = "model.embed_tokens.weight"
    base = _save_ckpt(tmp_path / "base_fp32", {attn_k: base_fp32, emb_k: base_fp32})

    # RL checkpoint saved in bf16: embed_tokens unchanged in bf16, self_attn moves by +1 ULP on half the elements
    attn_rl = base_fp32.to(torch.bfloat16).float()
    attn_rl[:2] += u
    rl = _save_ckpt(
        tmp_path / "rl_bf16",
        {attn_k: attn_rl.to(torch.bfloat16), emb_k: base_fp32.to(torch.bfloat16)},
    )

    # 1. Default raw comparison warns about mixed dtypes and shows raw cast-rounding L2
    with caplog.at_level("WARNING", logger="palingenesis.merge"):
        raw = M.delta_geometry([(base, rl)], labels=["rl"], by_module=True)
    d_raw = raw["deltas"][0]
    assert d_raw["dtype_mismatches"] == 2
    assert d_raw["mixed_dtypes"] == ["fp32->bf16"]
    assert d_raw["ulp1_share"] is None
    assert d_raw["l2_norm"] > 0.01  # dominated by 0.4u cast residual across all 32 elements
    assert "mixed dtypes" in caplog.text

    assert M.main(["geometry", f"rl={base}:{rl}", "--by-module"]) == 0
    raw_out = capsys.readouterr().out
    assert "--dtype common" in raw_out and "fp32->bf16" in raw_out

    # 2. dtype="common" aligns mixed pair to bf16: exact 0 on embed_head, exact 1-ULP on 8 attn elements
    common = M.delta_geometry([(base, rl)], labels=["rl"], by_module=True, dtype="common")
    assert common["dtype"] == "common"
    d_com = common["deltas"][0]
    assert d_com["l2_norm"] == pytest.approx((8 * u * u) ** 0.5, abs=1e-6)
    assert d_com["active_share"] == pytest.approx(8 / 32, abs=1e-6)
    assert d_com["ulp1_share"] == 1.0
    assert common["by_module"]["embed_head"]["deltas"][0]["l2_norm"] == 0.0
    assert common["by_module"]["self_attn"]["deltas"][0]["ulp1_share"] == 1.0

    # 3. CLI --dtype bf16 matches and emits no mixed-dtype warning
    assert M.main(["geometry", f"rl={base}:{rl}", "--by-module", "--dtype", "bf16"]) == 0
    bf_out = capsys.readouterr().out
    assert "dtype bf16" in bf_out and "100.0%" in bf_out and "--dtype common" not in bf_out

    # 4. Unknown dtype fails cleanly
    with pytest.raises(M.MergeError, match="common"):
        M.delta_geometry([(base, rl)], dtype="int8")


def test_consensus_mixed_fp32_and_bf16_aligns_to_coarse_grid(tmp_path, capsys, caplog):
    u = 2.0**-7  # exact bf16 1-ULP at 1.5
    w = 1.5
    # M0 is fp32 with a -0.4u sub-bf16 residual (still rounds to exact w in bf16); M1 and M2 are bf16.
    # Without coarse-grid alignment, Row 1 (M0=-0.4u, M1=+u, M2=+u) has |M0 - anchor| = 1.4u > tau,
    # falsely treating M0 as a large signal and diluting the 2-of-3 consensus move!
    t0 = torch.full((4, 4), w - 0.4 * u, dtype=torch.float32)
    t1 = torch.full((4, 4), w, dtype=torch.float32)
    t2 = torch.full((4, 4), w, dtype=torch.float32)
    # Row 0: unchanged in bf16 (w, w, w)
    # Row 1: 2-of-3 consensus +1u -> exact w + u (zero dilution!)
    t1[1] += u
    t2[1] += u
    # Row 2: 1-of-3 jitter +1u -> exact w (denoised!)
    t2[2] += u
    # Row 3: 1-of-3 large +2u signal -> preserved (w + 2/3 u)
    t2[3] += 2 * u

    # Shared pure-fp32 tensor across all 3 models (like frozen fp32 embed_tokens) must remain bit-exact fp32!
    emb_val = torch.full((2, 2), w - 0.4 * u, dtype=torch.float32)

    m0 = _save_ckpt(tmp_path / "m0_fp32", {"trunk": t0, "embed": emb_val})
    m1 = _save_ckpt(tmp_path / "m1_bf16", {"trunk": t1.to(torch.bfloat16), "embed": emb_val})
    m2 = _save_ckpt(tmp_path / "m2_bf16", {"trunk": t2.to(torch.bfloat16), "embed": emb_val})

    out_dir = tmp_path / "out_mixed"
    with caplog.at_level("WARNING", logger="palingenesis.merge"):
        M.consensus([m0, m1, m2], out_dir)
    assert "aligned 1 mixed-precision" in caplog.text

    out_w = weights(out_dir)
    # Mixed trunk tensor aligned cleanly before ULP consensus:
    trunk = out_w["trunk"]
    assert torch.allclose(trunk[0], torch.full((4,), w), atol=0, rtol=0)
    assert torch.allclose(trunk[1], torch.full((4,), w + u), atol=1e-6)  # exact 2-of-3 consensus, NOT w + 0.533u!
    assert torch.allclose(trunk[2], torch.full((4,), w), atol=0, rtol=0)
    assert torch.allclose(trunk[3], torch.full((4,), w + 2 * u / 3), atol=1e-6)
    # Pure-fp32 shared tensor stayed bit-exact fp32 (not quantized to bf16!):
    assert torch.equal(out_w["embed"], emb_val)

    cfg = json.loads((out_dir / "merge_config.json").read_text())
    assert cfg["aligned_tensors"] == 1
    # 4 unchanged trunk + 4 unchanged embed = 8/20; 8 denoised trunk (rows 1 & 2) = 8/20; 4 preserved (row 3) = 4/20
    assert cfg["unchanged_share"] == pytest.approx(8 / 20, abs=1e-4)
    assert cfg["denoised_share"] == pytest.approx(8 / 20, abs=1e-4)
    assert cfg["preserved_share"] == pytest.approx(4 / 20, abs=1e-4)

    # CLI reports the mixed-dtype alignment count
    cli_out = tmp_path / "out_mixed_cli"
    assert M.main(["consensus", str(m0), str(m1), str(m2), "-o", str(cli_out)]) == 0
    assert "1 mixed-dtype tensors aligned" in capsys.readouterr().out
