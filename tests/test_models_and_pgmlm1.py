"""CPU-only unit tests for universal/target enhancers, collapse parity, and PGMLM1 v1 export."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pangloss_transformer.export.pgmlm1 import (  # noqa: E402
    DTYPE_F32,
    DTYPE_I8_PER_ROW,
    FLAG_TIE_ROOT_OUT,
    dequantize_per_row_i8,
    parse_pgmlm1,
    quantize_per_row_i8,
    resolve_grammar_hash,
    resolve_vocab_hash,
    validate_pgmlm1,
)
from pangloss_transformer.models.backbone import TargetMorphEnhancer  # noqa: E402
from pangloss_transformer.models.universal_enhancer import (  # noqa: E402
    UniversalEnhancerConfig,
    UniversalMorphEnhancer,
    collapse_to_target_enhancer,
    export_universal_to_pgmlm1,
    map_target_readings_to_uv2,
)
from pangloss_transformer.models.vocab import (  # noqa: E402
    ID_PAD,
    ID_UNK,
    TOK_UNK,
    MorphVocab,
    pack_readings,
)
from pangloss_transformer.schema.pangloss_u_v2 import (  # noqa: E402
    UFEAT_V2_DIM,
    UFEAT_V2_INDEX,
    UPOS_TO_ID,
    USLOT_TO_ID,
)
from pangloss_transformer.train.finetune import SampledRootSoftmax  # noqa: E402


@dataclass
class _Root:
    id: str
    pos: str


@dataclass
class _Layer:
    id: str
    slot: str
    side: str


@dataclass
class _Analysis:
    root: _Root
    pos: str
    layers: tuple[_Layer, ...] = ()


@dataclass
class _Event:
    kind: str
    readings: tuple[_Analysis, ...] = ()
    analysis: _Analysis | None = None
    form: str = field(default="w")


def _tiny_corpus_and_vocab() -> tuple[list[list[_Event]], MorphVocab, dict]:
    sents = [
        [
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:go", "VERB"),
                        "VERB",
                        (
                            _Layer("m:1sg", "SUBJ", "pre"),
                            _Layer("m:pst", "TAM", "pre"),
                        ),
                    ),
                ),
            ),
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:house", "NOUN"),
                        "NOUN",
                        (_Layer("m:pl", "NUM", "suf"),),
                    ),
                ),
            ),
        ],
        [
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:walk", "VERB"),
                        "VERB",
                        (
                            _Layer("m:3pl", "SUBJ", "pre"),
                            _Layer("m:unmapped", "CL", "pre"),
                            _Layer("m:rep", "", "suf"),
                        ),
                    ),
                    _Analysis(
                        _Root("r:house", "NOUN"),
                        "NOUN",
                        (_Layer("m:sg", "NUM", "suf"),),
                    ),
                ),
            ),
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:dog", "NOUN"),
                        "NOUN",
                        (_Layer("m:pl", "NUM", "suf"),),
                    ),
                ),
            ),
        ],
    ]
    vocab = MorphVocab.fit(sents)
    uv2_map = {
        "pos_map": {"VERB": "VERB", "NOUN": "NOUN"},
        "morph_map": {
            "m:1sg": ("PERS_1", "NUM_SG"),
            "m:3pl": ("PERS_3", "NUM_PL"),
            "m:pst": ("TENSE_PST",),
            "m:pl": ("NUM_PL",),
            "m:sg": ("NUM_SG",),
            "m:rep": ("DERIV_NOM",),
            # m:unmapped intentionally omitted to test unmapped initialization
        },
        "slot_map": {
            "SUBJ|pre": "SUBJ_AGR",
            "TAM|pre": "TENSE_ASP_MOOD",
            "NUM|suf": "NUM_GEN",
            "CL|pre": "NUM_GEN",
        },
    }
    return sents, vocab, uv2_map


def _tiny_universal_model(n_roots: int, sem_dim: int = 16) -> UniversalMorphEnhancer:
    torch.manual_seed(7)
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=sem_dim,
        sem_bottleneck=8,
        delta_dropout=0.3,
        bundle_flatten_p=0.3,
        dropout=0.0,
        max_seq_len=16,
        n_roots=n_roots,
    )
    return UniversalMorphEnhancer(cfg)


def test_universal_forward_and_masked_root_loss_excludes_reserved_ids() -> None:
    sem_dim = 16
    n_roots = 20
    model = _tiny_universal_model(n_roots=n_roots, sem_dim=sem_dim)
    model.train()

    gen = torch.Generator().manual_seed(11)
    labse = torch.randn((n_roots, sem_dim), generator=gen)
    labse[ID_PAD].zero_()

    # Context token at (0, 0), masked target token at (0, 1)
    readings = {
        "root_id": torch.tensor([6], dtype=torch.long),
        "upos_id": torch.tensor([UPOS_TO_ID["NOUN"]], dtype=torch.long),
        "root_upos_id": torch.tensor([UPOS_TO_ID["NOUN"]], dtype=torch.long),
        "aff_feat_ids": torch.tensor([[[UFEAT_V2_INDEX["NUM_PL"], -1]]], dtype=torch.long),
        "aff_slot": torch.tensor([[USLOT_TO_ID["NUM_GEN"]]], dtype=torch.long),
        "aff_ord": torch.tensor([[5]], dtype=torch.long),
        "aff_mask": torch.tensor([[True]], dtype=torch.bool),
    }
    tok_pos = torch.tensor([0], dtype=torch.long)
    tok_w = torch.tensor([1.0], dtype=torch.float32)
    valid_mask = torch.tensor([[True, True]], dtype=torch.bool)
    masked_pos = torch.tensor([[False, True]], dtype=torch.bool)

    h = model(
        1,
        2,
        tok_pos,
        tok_w,
        readings,
        labse,
        valid_mask=valid_mask,
        masked_pos=masked_pos,
        generator=gen,
    )
    assert h.shape == (1, 2, 32)
    assert torch.isfinite(h).all()

    exclude_ids = [0, 1, 2, 3, 4, 5, 18, 19]
    sampler = SampledRootSoftmax(
        n_roots, k_neg=8, exclude_ids=exclude_ids, include_in_batch_pos=False
    )
    tgt_root = torch.tensor([[0, 7]], dtype=torch.long)
    tgt_upos = torch.tensor([[0, UPOS_TO_ID["VERB"]]], dtype=torch.long)
    tgt_ufeat = torch.zeros((1, 2, UFEAT_V2_DIM), dtype=torch.float32)
    tgt_ufeat[0, 1, UFEAT_V2_INDEX["TENSE_PST"]] = 1.0

    losses = model.compute_pretrain_loss(
        h,
        masked_pos,
        tgt_root,
        tgt_upos,
        tgt_ufeat,
        labse,
        sampler,
        exclude_ids=exclude_ids,
        generator=gen,
    )
    assert torch.isfinite(losses["loss"])
    assert losses["loss"].item() > 0.0

    model.zero_grad()
    losses["loss"].backward()
    assert model.delta_root is not None and model.delta_root.grad is not None
    # Excluded held-out roots and reserved specials receive exact zero gradient.
    for eid in exclude_ids:
        assert float(model.delta_root.grad[eid].abs().max().item()) == 0.0


def test_algebraic_collapse_parity_between_universal_and_target() -> None:
    sents, vocab, uv2_map = _tiny_corpus_and_vocab()
    sem_dim = 16
    umodel = _tiny_universal_model(n_roots=vocab.n_roots, sem_dim=sem_dim)
    umodel.eval()

    gen = torch.Generator().manual_seed(3)
    target_labse = torch.randn((vocab.n_roots, sem_dim), generator=gen)
    target_labse[ID_PAD].zero_()

    # Default legacy sum mode preserves exact embedding & hidden parity with UniversalMorphEnhancer
    target = collapse_to_target_enhancer(
        umodel,
        vocab,
        target_labse,
        uv2_map,
        leipzig_seed=False,
        ufeat_counts=None,
    )
    assert isinstance(target, TargetMorphEnhancer)
    target.eval()

    encoded = [vocab.encode_analysis(ev.readings[0]) for s in sents for ev in s]
    packed_t = pack_readings(encoded, vocab)
    packed_u = map_target_readings_to_uv2(packed_t, vocab, uv2_map)

    with torch.no_grad():
        e_u = umodel.embed_readings(
            packed_u["root_id"],
            packed_u["upos_id"],
            packed_u["root_upos_id"],
            packed_u["aff_feat_ids"],
            packed_u["aff_slot"],
            packed_u["aff_ord"],
            target_labse,
            aff_mask=packed_u["aff_mask"],
            zero_delta=True,
        )
        e_t = target.embed_readings(
            packed_t["root_id"],
            packed_t["pos_id"],
            packed_t["root_pos_id"],
            packed_t["aff_morph"],
            packed_t["aff_slot"],
            packed_t["aff_ord"],
        )
        assert torch.allclose(e_u, e_t, atol=1e-6)

        h_u = umodel.encode(e_u.unsqueeze(0))
        h_t = target.encode(e_t.unsqueeze(0))
        assert torch.allclose(h_u, h_t, atol=1e-6)

        # Zero-init cond_pos[2] preserves exact root-head logits at step 0.
        pos_ids = packed_t["pos_id"]
        _, lp_root_t, _, _ = target.factor_log_probs(h_t.squeeze(0), cond_pos_id=pos_ids)
        root_logits_u = torch.nn.functional.linear(
            umodel.root_proj(h_u.squeeze(0)), umodel.project_sem(target_labse)
        )
        lp_root_u = torch.nn.functional.log_softmax(root_logits_u, dim=-1)
        assert torch.allclose(lp_root_u, lp_root_t, atol=1e-5)


def test_collapse_active_ufeat_mask_and_leipzig_seed() -> None:
    _, vocab, uv2_map = _tiny_corpus_and_vocab()
    sem_dim = 16
    umodel = _tiny_universal_model(n_roots=vocab.n_roots, sem_dim=sem_dim)
    umodel.eval()

    target_labse = torch.randn((vocab.n_roots, sem_dim), generator=torch.Generator().manual_seed(5))
    target_labse[ID_PAD].zero_()

    # Activate only NUM_SG and NUM_PL; leave PERS_1, PERS_3, TENSE_PST, DERIV_NOM below threshold
    ufeat_counts = np.zeros((UFEAT_V2_DIM,), dtype=np.int64)
    ufeat_counts[UFEAT_V2_INDEX["NUM_SG"]] = 250
    ufeat_counts[UFEAT_V2_INDEX["NUM_PL"]] = 150
    ufeat_counts[UFEAT_V2_INDEX["PERS_1"]] = 10
    ufeat_counts[UFEAT_V2_INDEX["TENSE_PST"]] = 0

    target = collapse_to_target_enhancer(
        umodel,
        vocab,
        target_labse,
        uv2_map,
        seed=123,
        ufeat_counts=ufeat_counts,
        min_ufeat_count=100,
        leipzig_seed=True,
        unmapped_std=0.02,
    )

    # Unmapped / all-filtered morphs receive non-zero N(0, 0.02^2) vectors instead of exact zero
    unmapped_mid = vocab.morph_to_id["m:unmapped"]
    assert float(target.E_morph.weight[unmapped_mid].abs().max().item()) > 0.0
    assert float(target.E_morph.weight[ID_PAD].abs().max().item()) == 0.0
    assert float(target.E_morph.weight[vocab.morph_to_id[TOK_UNK]].abs().max().item()) == 0.0

    # m:3pl collapses to (NUM_PL,) after PERS_3 is masked out, colliding with m:pl.
    # Default tie_jitter_std > 0 breaks the tie deterministically near E_ufeat[NUM_PL].
    pl_mid = vocab.morph_to_id["m:pl"]
    pl3_mid = vocab.morph_to_id["m:3pl"]
    expected_pl = umodel.E_ufeat.weight[UFEAT_V2_INDEX["NUM_PL"]]
    assert not torch.allclose(target.E_morph.weight[pl_mid], target.E_morph.weight[pl3_mid])
    assert torch.allclose(target.E_morph.weight[pl_mid], expected_pl, atol=0.05)

    # With tie_jitter_std=0.0, active single-feature morphs match E_ufeat[NUM_PL] exactly.
    target_no_jitter = collapse_to_target_enhancer(
        umodel,
        vocab,
        target_labse,
        uv2_map,
        seed=123,
        ufeat_counts=ufeat_counts,
        min_ufeat_count=100,
        leipzig_seed=True,
        unmapped_std=0.02,
        tie_jitter_std=0.0,
    )
    assert torch.allclose(target_no_jitter.E_morph.weight[pl_mid], expected_pl, atol=1e-6)
    assert torch.allclose(target_no_jitter.E_morph.weight[pl3_mid], expected_pl, atol=1e-6)

    # Mapped excl_head rows have zero bias when leipzig_seed=True
    assert target.excl_head is not None
    assert float(target.excl_head.bias.abs().max().item()) == 0.0


def test_collapse_sem_init_only_copies_only_roots() -> None:
    _, vocab, uv2_map = _tiny_corpus_and_vocab()
    sem_dim = 16
    umodel = _tiny_universal_model(n_roots=vocab.n_roots, sem_dim=sem_dim)
    target_labse = torch.randn((vocab.n_roots, sem_dim), generator=torch.Generator().manual_seed(9))
    target_labse[ID_PAD].zero_()

    ctrl = collapse_to_target_enhancer(
        umodel, vocab, target_labse, uv2_map, sem_init_only=True, seed=42
    )
    assert torch.allclose(ctrl.E_root.weight, umodel.project_sem(target_labse), atol=1e-6)
    assert not torch.allclose(ctrl.E_mask, umodel.E_mask)


def test_export_universal_to_pgmlm1_roundtrip_and_quantization(tmp_path: Path) -> None:
    _, vocab, uv2_map = _tiny_corpus_and_vocab()
    sem_dim = 16
    umodel = _tiny_universal_model(n_roots=vocab.n_roots, sem_dim=sem_dim)
    umodel.eval()

    target_labse = torch.randn(
        (vocab.n_roots, sem_dim), generator=torch.Generator().manual_seed(13)
    )
    target_labse[ID_PAD].zero_()
    g_hash = resolve_grammar_hash("test-grammar-stamp")
    v_hash = resolve_vocab_hash("a" * 64)

    for dtype in ("f32", "i8"):
        out_file = tmp_path / f"model.{dtype}.pgmlm1"
        summary = export_universal_to_pgmlm1(
            umodel,
            vocab,
            target_labse,
            uv2_map,
            out_file,
            dtype=dtype,
            grammar_hash=g_hash,
            vocab_hash=v_hash,
            validate=True,
        )
        assert out_file.is_file()
        assert summary["bytes"] == out_file.stat().st_size
        assert summary["flags"] & FLAG_TIE_ROOT_OUT

        arch = validate_pgmlm1(
            out_file,
            expected_grammar_hash=g_hash,
            expected_vocab_hash=v_hash,
        )
        assert arch.config.d_model == 32
        assert arch.config.n_layers == 2
        assert arch.config.n_roots == vocab.n_roots
        expected_dtype = DTYPE_I8_PER_ROW if dtype == "i8" else DTYPE_F32
        assert arch.tensors["layer.0.qkv"].dtype == expected_dtype
        if dtype == "i8":
            assert int(arch.tensors["layer.0.qkv"].data.min()) >= -127
            assert int(arch.tensors["layer.0.qkv"].data.max()) <= 127

    # Per-row quantization handles zero rows and clamps strictly to [-127, 127]
    arr = np.array([[0.0, 0.0, 0.0], [-1.0, 0.5, 1.0]], dtype=np.float32)
    scales, q = quantize_per_row_i8(arr)
    assert scales[0] == 0.0
    assert np.all(q[0] == 0)
    assert q[1].min() == -127
    assert q[1].max() == 127
    deq = dequantize_per_row_i8(scales, q)
    assert np.allclose(deq, arr, atol=1e-2)

    # Trailing byte corruption rejected cleanly
    raw = (tmp_path / "model.i8.pgmlm1").read_bytes()
    with pytest.raises(ValueError, match="trailing bytes"):
        parse_pgmlm1(raw + b"\x00")
    # Unseen-root ID guard check
    assert ID_UNK == 1
