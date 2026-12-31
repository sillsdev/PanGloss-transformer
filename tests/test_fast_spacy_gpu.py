"""Unit and parity tests for ``pangloss_transformer.fast_parse.spacy_exact_gpu``."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from pangloss_transformer.fast_parse import (  # noqa: E402
    DEFAULT_HASH_SEEDS,
    DEFAULT_TABLE_ROWS,
    FastSpacyExactGPU,
    SpacySmWeights,
    apply_edit_tree,
    extract_spacy_sm_weights,
    extract_token_features,
    hash_features_to_indices,
    murmur3_x64_128_u64,
    murmurhash64a,
    word_shape,
)
from pangloss_transformer.fast_parse.spacy_exact_gpu import (  # noqa: E402
    _TORCH_AVAILABLE,
    _apply_attr_rules,
    _extract_single_token_attr_rules,
    apply_english_rule_lemmatizer,
    hash_string,
)

# ---------------------------------------------------------------------------
# Always-on lightweight tests (no torch or spacy required)
# ---------------------------------------------------------------------------


def test_murmurhash64a_known_vectors() -> None:
    assert murmurhash64a(b"", 1) == 14313749767032693980
    assert hash_string("the") == 7425985699627899538
    assert hash_string("Hello") == 15777305708150031551
    assert hash_string("Häuser") == 12505944960515940682
    assert isinstance(hash_string("Ευρωπαϊκή"), int)


def test_word_shape_spacy_rules() -> None:
    assert word_shape("Die") == "Xxx"
    assert word_shape("beschloss") == "xxxx"
    assert word_shape("ABCDEFGHI") == "XXXX"
    assert word_shape("2025") == "dddd"
    assert word_shape("123456") == "dddd"
    assert word_shape("a-b.") == "x-x."
    assert word_shape("a" * 100) == "LONG"


def test_murmur3_x64_128_u64_zero_and_known_vectors() -> None:
    ids = np.array([0, 1, 2, 123456789], dtype=np.uint64)
    got = murmur3_x64_128_u64(ids, seed=8)
    assert got.shape == (4, 4)
    assert got.dtype == np.uint32
    assert tuple(int(v) for v in got[0]) == (0, 0, 0, 0)
    assert tuple(int(v) for v in got[1]) == (1161550108, 2247783286, 1742325162, 1224191281)
    assert tuple(int(v) for v in got[2]) == (180622166, 2914303317, 2418416897, 2223971327)
    assert tuple(int(v) for v in got[3]) == (847689176, 3235222800, 1271533764, 557866904)

    empty = murmur3_x64_128_u64(np.empty((0,), dtype=np.uint64), seed=8)
    assert empty.shape == (0, 4)
    assert empty.dtype == np.uint32

    # Key 0 with seed != 8 must NOT be special-cased to zeros (matches Thinc).
    z12 = murmur3_x64_128_u64(np.array([0], dtype=np.uint64), seed=12)
    assert tuple(int(v) for v in z12[0]) == (3628889788, 3483432925, 485828337, 1486234390)
    z13 = murmur3_x64_128_u64(np.array([0], dtype=np.uint64), seed=13)
    assert tuple(int(v) for v in z13[0]) == (1041741114, 1039425791, 1457952615, 394743738)


def test_hash_features_to_indices_bounds_offsets_and_errors() -> None:
    feats = extract_token_features(["The", "cat", "sat", "."])
    idx = hash_features_to_indices(feats, DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS)
    assert idx.shape == (4, 6, 4)
    assert idx.dtype == np.int32
    for col, n_rows in enumerate(DEFAULT_TABLE_ROWS):
        assert int(idx[:, col, :].min()) >= 0
        assert int(idx[:, col, :].max()) < n_rows

    idx_off = hash_features_to_indices(
        feats, DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, combined_offsets=True
    )
    offset = 0
    for col, n_rows in enumerate(DEFAULT_TABLE_ROWS):
        assert np.array_equal(idx_off[:, col, :], idx[:, col, :] + offset)
        offset += n_rows

    with pytest.raises(ValueError, match="expected features shape"):
        hash_features_to_indices(np.zeros((2, 3), dtype=np.uint64))
    with pytest.raises(ValueError, match="table_rows length"):
        hash_features_to_indices(feats, DEFAULT_HASH_SEEDS, (10, 20))
    with pytest.raises(ValueError, match="must be positive"):
        hash_features_to_indices(feats, DEFAULT_HASH_SEEDS, (0, 10, 10, 10, 10, 10))


def test_extract_token_features_pure_python_and_errors() -> None:
    norm_map = {hash_string("cant"): hash_string("cannot")}
    feats = extract_token_features(
        ["Cant", " ", "run"],
        lexeme_norm=norm_map,
        whitespace_after=[False, False, True],
    )
    assert feats.shape == (3, 6)
    assert feats.dtype == np.uint64
    assert int(feats[0, 0]) == hash_string("cannot")
    assert int(feats[0, 1]) == hash_string("C")
    assert int(feats[0, 2]) == hash_string("ant")
    assert int(feats[0, 3]) == hash_string("Xxxx")
    assert int(feats[0, 4]) == 0
    assert int(feats[0, 5]) == 0
    assert int(feats[1, 5]) == 1
    assert int(feats[2, 4]) == 1

    empty_tok_feats = extract_token_features([""])
    assert int(empty_tok_feats[0, 0]) == 0

    with pytest.raises(TypeError, match="sequence of token strings"):
        extract_token_features("not a list")
    with pytest.raises(ValueError, match="whitespace_after length"):
        extract_token_features(["a", "b"], whitespace_after=[True])
    with pytest.raises(ValueError, match="unsupported feature column"):
        extract_token_features(["a"], columns=("BAD_COL",))


def test_apply_edit_tree() -> None:
    # 0: ('s', 'er', ''), 1: ('m', 0, 2, -1, 0) -> strip 'er'
    # 2: ('s', '', 'en'), 3: ('m', 0, 0, -1, 2) -> append 'en'
    # 4: ('s', 'ä', 'a'), 5: ('s', 'er', ''), 6: ('m', 1, 2, 4, 5)
    # 7: ('s', '``', '--')
    trees = (
        ("s", "er", ""),
        ("m", 0, 2, -1, 0),
        ("s", "", "en"),
        ("m", 0, 0, -1, 2),
        ("s", "ä", "a"),
        ("s", "er", ""),
        ("m", 1, 2, 4, 5),
        ("s", "``", "--"),
    )
    assert apply_edit_tree(trees, 1, "Häuser") == "Häus"
    assert apply_edit_tree(trees, 1, "Haus") is None
    assert apply_edit_tree(trees, 3, "lauf") == "laufen"
    assert apply_edit_tree(trees, 6, "äer") == "a"
    assert apply_edit_tree(trees, 6, "x") is None
    assert apply_edit_tree(trees, 7, "``") == "--"
    assert apply_edit_tree(trees, 7, "''") is None
    assert apply_edit_tree(trees, 99, "word") is None
    assert apply_edit_tree(trees, -1, "word") is None


def test_apply_english_rule_lemmatizer() -> None:
    tables = {
        "lemma_index": {"noun": {"cat", "mouse"}, "verb": {"walk"}},
        "lemma_exc": {"noun": {"mice": ["mouse"]}},
        "lemma_rules": {"noun": [["s", ""]], "verb": [["ed", ""]]},
    }
    assert apply_english_rule_lemmatizer(tables, "cats", "NOUN", "Number=Plur") == "cat"
    assert apply_english_rule_lemmatizer(tables, "cat", "NOUN", "Number=Sing") == "cat"
    assert apply_english_rule_lemmatizer(tables, "mice", "NOUN", "Number=Plur") == "mouse"
    assert apply_english_rule_lemmatizer(tables, "walked", "VERB", "Tense=Past") == "walk"
    assert apply_english_rule_lemmatizer(tables, "Google", "PROPN", "") == "Google"
    assert apply_english_rule_lemmatizer(tables, " ", "SPACE", "") == " "


def test_stub_raises_without_torch() -> None:
    if _TORCH_AVAILABLE:
        pytest.skip("torch is installed; stub error path applies only without torch")
    with pytest.raises(ImportError, match="requires PyTorch"):
        FastSpacyExactGPU(None)


# ---------------------------------------------------------------------------
# PyTorch unit tests (skipped in lightweight CI without torch)
# ---------------------------------------------------------------------------


def _make_synthetic_weights(width: int = 8, pieces: int = 3, depth: int = 4) -> SpacySmWeights:
    rng = np.random.default_rng(123)
    table_rows = (16, 12, 12, 12, 4, 4)
    n_cols = len(table_rows)
    embed_tables = tuple(
        rng.normal(0.0, 0.2, size=(r, width)).astype(np.float32) for r in table_rows
    )
    embed_proj_w = rng.normal(0.0, 0.2, size=(width, pieces, n_cols * width)).astype(np.float32)
    embed_proj_b = rng.normal(0.0, 0.05, size=(width, pieces)).astype(np.float32)
    embed_ln_g = rng.uniform(0.8, 1.2, size=(width,)).astype(np.float32)
    embed_ln_b = rng.normal(0.0, 0.05, size=(width,)).astype(np.float32)

    conv_layers = []
    for _ in range(depth):
        cw = rng.normal(0.0, 0.2, size=(width, pieces, 3 * width)).astype(np.float32)
        cb = rng.normal(0.0, 0.05, size=(width, pieces)).astype(np.float32)
        lg = rng.uniform(0.8, 1.2, size=(width,)).astype(np.float32)
        lb = rng.normal(0.0, 0.05, size=(width,)).astype(np.float32)
        conv_layers.append((cw, cb, lg, lb))

    morph_w = rng.normal(0.0, 0.2, size=(5, width)).astype(np.float32)
    morph_b = rng.normal(0.0, 0.05, size=(5,)).astype(np.float32)
    lem_w = rng.normal(0.0, 0.2, size=(3, width)).astype(np.float32)
    lem_b = rng.normal(0.0, 0.05, size=(3,)).astype(np.float32)
    return SpacySmWeights(
        model_name="synthetic_sm",
        lang="xx",
        width=width,
        maxout_pieces=pieces,
        window_size=1,
        depth=depth,
        hash_columns=("NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"),
        hash_seeds=DEFAULT_HASH_SEEDS,
        table_rows=table_rows,
        embed_tables=embed_tables,
        embed_proj_w=embed_proj_w,
        embed_proj_b=embed_proj_b,
        embed_ln_g=embed_ln_g,
        embed_ln_b=embed_ln_b,
        conv_layers=tuple(conv_layers),
        morph_w=morph_w,
        morph_b=morph_b,
        morph_labels=("POS=NOUN", "POS=VERB", "POS=DET", "POS=ADJ", "POS=PUNCT"),
        morph_pos=("NOUN", "VERB", "DET", "ADJ", "PUNCT"),
        morph_feats=("Number=Sing", "VerbForm=Inf", "", "", ""),
        lem_w=lem_w,
        lem_b=lem_b,
        lem_labels=(0, 1, 2),
        edit_trees=(("m", 0, 0, -1, -1), ("s", "", "e"), ("m", 0, 0, -1, 1)),
        lem_backoff="orth",
    )


def test_fast_spacy_gpu_conv1d_matches_explicit_expand_window() -> None:
    torch = pytest.importorskip("torch")
    w = _make_synthetic_weights(width=8, pieces=3, depth=4)
    model = FastSpacyExactGPU(w, device="cpu", dtype=torch.float32)

    feats = extract_token_features(["Die", "Katze", "schläft", "."])
    idx = hash_features_to_indices(feats, w.hash_seeds, w.table_rows)
    idx_t = torch.from_numpy(idx).unsqueeze(0)
    out = model(idx_t, return_hidden=True)

    # Independent NumPy reference implementing Thinc's expand_window + maxout + layernorm.
    parts = []
    for col in range(len(w.table_rows)):
        e = w.embed_tables[col][idx[:, col, :]].sum(axis=1)
        parts.append(e)
    x = np.concatenate(parts, axis=1)
    y = x @ w.embed_proj_w.reshape(-1, x.shape[1]).T + w.embed_proj_b.reshape(-1)
    y = y.reshape(4, w.width, w.maxout_pieces).max(axis=2)
    mu = y.mean(axis=1, keepdims=True)
    var = y.var(axis=1, keepdims=True) + 1e-8
    h = (y - mu) / np.sqrt(var) * w.embed_ln_g + w.embed_ln_b

    for cw, cb, lg, lb in w.conv_layers:
        padded = np.pad(h, ((1, 1), (0, 0)), mode="constant")
        win = np.concatenate([padded[:-2], padded[1:-1], padded[2:]], axis=1)
        z = win @ cw.reshape(-1, win.shape[1]).T + cb.reshape(-1)
        z = z.reshape(4, w.width, w.maxout_pieces).max(axis=2)
        mu = z.mean(axis=1, keepdims=True)
        var = z.var(axis=1, keepdims=True) + 1e-8
        z = (z - mu) / np.sqrt(var) * lg + lb
        h = h + z

    assert np.allclose(out["hidden"][0].numpy(), h, atol=1e-5, rtol=1e-4)
    ref_morph = h @ w.morph_w.T + w.morph_b
    assert np.allclose(out["morph"][0].numpy(), ref_morph, atol=1e-5, rtol=1e-4)


def test_fast_spacy_gpu_padding_invariance_and_invalid_shapes() -> None:
    torch = pytest.importorskip("torch")
    w = _make_synthetic_weights()
    model = FastSpacyExactGPU(w, device="cpu", dtype=torch.float32)

    feats = extract_token_features(["a", "b", "c"])
    idx = hash_features_to_indices(feats, w.hash_seeds, w.table_rows)

    base = model(torch.from_numpy(idx).unsqueeze(0), return_hidden=True)["hidden"][0]

    padded = np.zeros((1, 8, 6, 4), dtype=np.int32)
    padded[0, :3] = idx
    # Fill garbage bucket indices in padded tail to verify strict zero masking.
    padded[0, 3:] = 1
    mask = torch.tensor([[True, True, True, False, False, False, False, False]])
    out_pad = model(torch.from_numpy(padded), mask=mask, return_hidden=True)["hidden"][0]

    assert torch.allclose(base, out_pad[:3], atol=1e-5)
    assert torch.all(out_pad[3:] == 0)

    preds = model.predict_ids(torch.from_numpy(padded), mask=mask)
    assert preds["morph"].shape == (1, 8)
    assert preds["morph"].dtype == torch.int32
    assert preds["lem"].shape == (1, 8)

    with pytest.raises(ValueError, match="expected bucket_indices shape"):
        model(torch.zeros((2, 3, 6), dtype=torch.int32))
    with pytest.raises(ValueError, match="expected 4 hashes"):
        model(torch.zeros((2, 3, 6, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match="batch_size must be positive"):
        model.annotate_tokens_batch([["a"]], batch_size=0)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        model.annotate_tokens_batch([["a"]], batch_size=-1)

    # Empty sequence length with seq_pad == 0 should return cleanly without Conv1d error.
    empty_out = model(torch.zeros((2, 0, 6, 4), dtype=torch.int32), return_hidden=True)
    assert empty_out["hidden"].shape == (2, 0, w.width)
    assert empty_out["morph"].shape == (2, 0, 5)


def test_fast_spacy_gpu_seq_pad_dtype_cast_and_validations() -> None:
    torch = pytest.importorskip("torch")
    w = _make_synthetic_weights(width=8, pieces=3, depth=4)
    w.seq_pad = 4
    model = FastSpacyExactGPU(w, device="cpu", dtype=torch.float32)

    feats = extract_token_features(["Die", "Katze", "schläft"])
    idx = hash_features_to_indices(feats, w.hash_seeds, w.table_rows)

    unpadded = model(torch.from_numpy(idx).unsqueeze(0), return_hidden=True)["hidden"][0]
    padded = np.ones((1, 10, 6, 4), dtype=np.int32)
    padded[0, :3] = idx
    mask = torch.tensor([[True, True, True, False, False, False, False, False, False, False]])
    out_pad = model(torch.from_numpy(padded), mask=mask, return_hidden=True)["hidden"][0]
    assert torch.allclose(unpadded, out_pad[:3], atol=1e-5)
    assert torch.all(out_pad[3:] == 0)

    # Calling .to(new_dtype) must not hit stale head_dtype mismatch.
    model.to(torch.float64)
    out64 = model(torch.from_numpy(idx).unsqueeze(0))
    assert out64["morph"].dtype == torch.float64
    ids64 = model.predict_ids(torch.from_numpy(idx).unsqueeze(0))
    assert ids64["morph"].dtype == torch.int32

    # Unsupported rule-based lemmatizer language must raise instead of silently lowercasing.
    w_bad_rule = _make_synthetic_weights()
    w_bad_rule.lang = "fr"
    w_bad_rule.edit_trees = None
    w_bad_rule.rule_lemmatizer_tables = {"lang": "fr", "lemma_rules": {}}
    model_bad = FastSpacyExactGPU(w_bad_rule, device="cpu", dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="not supported"):
        model_bad.annotate_tokens_batch([["Bonjour"]])

    # Label / table row validation errors.
    w_bad_rows = _make_synthetic_weights()
    w_bad_rows.table_rows = (15, 12, 12, 12, 4, 4)
    with pytest.raises(ValueError, match="embed_tables\\[0\\] rows"):
        FastSpacyExactGPU(w_bad_rows, device="cpu", dtype=torch.float32)

    w_bad_lbl = _make_synthetic_weights()
    w_bad_lbl.morph_pos = ("NOUN",)
    with pytest.raises(ValueError, match="morph label lengths"):
        FastSpacyExactGPU(w_bad_lbl, device="cpu", dtype=torch.float32)

    w_bad_lem = _make_synthetic_weights()
    w_bad_lem.lem_labels = (0,)
    with pytest.raises(ValueError, match="lem_labels length"):
        FastSpacyExactGPU(w_bad_lem, device="cpu", dtype=torch.float32)


def test_attribute_ruler_preserves_pattern_order() -> None:
    class _FakeAR:
        patterns = [
            {"patterns": [[{"TAG": "NN", "LOWER": "foo"}]], "attrs": {"POS": "NOUN"}},
            {"patterns": [[{"LOWER": "foo"}]], "attrs": {"POS": "X", "LEMMA": "bar"}},
        ]

    t_r, tl_r, l_r, entries = _extract_single_token_attr_rules(_FakeAR())
    w = _make_synthetic_weights()
    w.tag_attr_rules = t_r
    w.tag_lower_attr_rules = tl_r
    w.lower_attr_rules = l_r
    w.attr_rule_entries = entries
    pos, morph, lem = _apply_attr_rules(w, "NN", "foo", "VERB", "Mood=Ind")
    # Later LOWER rule overrides earlier (TAG, LOWER) rule in definition order.
    assert pos == "X"
    assert morph == "Mood=Ind"
    assert lem == "bar"

    # Reversed order: later (TAG, LOWER) rule overrides earlier LOWER rule.
    _FakeAR.patterns = list(reversed(_FakeAR.patterns))
    t_r, tl_r, l_r, entries = _extract_single_token_attr_rules(_FakeAR())
    w.tag_attr_rules = t_r
    w.tag_lower_attr_rules = tl_r
    w.lower_attr_rules = l_r
    w.attr_rule_entries = entries
    pos, morph, lem = _apply_attr_rules(w, "NN", "foo", "VERB", "Mood=Ind")
    assert pos == "NOUN"
    assert morph == "Mood=Ind"
    assert lem == "bar"


# ---------------------------------------------------------------------------
# Live spaCy parity tests (skipped when spacy or model packages absent)
# ---------------------------------------------------------------------------


def _load_spacy_or_skip(model_name: str):
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package(model_name):
        pytest.skip(f"spaCy model {model_name!r} is not installed")
    return spacy.load(model_name)


@pytest.mark.parametrize(
    ("model_name", "sentences"),
    [
        (
            "de_core_news_sm",
            [
                "Die Europäische Union beschloss gestern neue Regeln für den Handel.",
                "Wir müssen die gemeinsamen Ziele klar und deutlich formulieren.",
                "Der Bericht wurde von allen Abgeordneten einstimmig angenommen.",
            ],
        ),
        (
            "fi_core_news_sm",
            [
                "Euroopan unioni hyväksyi eilen uudet säännöt.",
                "Meidän on tuettava kestävää kehitystä kaikissa jäsenvaltioissa.",
            ],
        ),
        (
            "en_core_web_sm",
            [
                "The European Parliament adopted the new proposal yesterday.",
                "We cannot ignore the economic consequences of these decisions.",
                "She gets the report after the committee voted.",
            ],
        ),
    ],
)
def test_spacy_hash_and_prediction_parity_fp32(
    model_name: str, sentences: list[str]
) -> None:
    torch = pytest.importorskip("torch")
    nlp = _load_spacy_or_skip(model_name)
    nops = pytest.importorskip("thinc.backends.numpy_ops")
    weights = extract_spacy_sm_weights(nlp)
    model = FastSpacyExactGPU(weights, device="cpu", dtype=torch.float32)
    ops = nops.NumpyOps()

    docs = [nlp(s) for s in sentences]
    # 1. Verify 100% bit-exact feature and MurmurHash3 bucket index parity.
    for doc in docs:
        spacy_feats = extract_token_features(doc)
        toks = [t.text for t in doc]
        ws = [t.whitespace_ == " " for t in doc]
        py_feats = extract_token_features(
            toks,
            lexeme_norm=weights.lexeme_norm,
            symbol_ids=weights.symbol_ids,
            whitespace_after=ws,
        )
        assert np.array_equal(py_feats, spacy_feats)

        our_idx = hash_features_to_indices(py_feats, weights.hash_seeds, weights.table_rows)
        for col, (seed, n_rows) in enumerate(
            zip(weights.hash_seeds, weights.table_rows, strict=True)
        ):
            thinc_idx = (
                ops.hash(np.ascontiguousarray(spacy_feats[:, col]), seed) % n_rows
            ).astype(np.int32)
            assert np.array_equal(our_idx[:, col, :], thinc_idx)

    # 2. Verify numerical tok2vec match (< 1e-4 in fp32, including seq_pad=4 boundary bias).
    t2v = nlp.get_pipe("tok2vec").model
    for doc in docs:
        spacy_feats = extract_token_features(doc)
        idx = hash_features_to_indices(spacy_feats, weights.hash_seeds, weights.table_rows)
        ref_h = t2v.predict([doc])[0]
        got_h = model(torch.from_numpy(idx).unsqueeze(0), return_hidden=True)["hidden"][0].numpy()
        assert float(np.max(np.abs(ref_h - got_h))) < 1e-4

    # 3. Verify end-to-end annotation parity.
    token_lists = [[t.text for t in d] for d in docs]
    ws_lists = [[t.whitespace_ == " " for t in d] for d in docs]
    preds = model.annotate_tokens_batch(token_lists, whitespace_after=ws_lists)

    total = upos_ok = morph_ok = lemma_ok = tag_ok = 0
    for doc, pred in zip(docs, preds, strict=True):
        for i, tok in enumerate(doc):
            total += 1
            if pred["upos"][i] == tok.pos_:
                upos_ok += 1
            if pred["morph"][i] == str(tok.morph):
                morph_ok += 1
            if pred["lemma"][i] == tok.lemma_:
                lemma_ok += 1
            if "tag" in pred and pred["tag"][i] == tok.tag_:
                tag_ok += 1

    if model_name == "en_core_web_sm":
        # en_core_web_sm has no morphologizer; a few rules (e.g. 'after' IN->SCONJ) depend on
        # parser DEP=mark, so verify exact tagger parity plus high rule-based UPOS/morph/lemma.
        assert tag_ok == total, f"{model_name} tag {tag_ok}/{total}"
        assert upos_ok / total >= 0.95, f"{model_name} upos {upos_ok}/{total}"
    else:
        assert upos_ok / total >= 0.995, f"{model_name} upos {upos_ok}/{total}"
    assert morph_ok / total >= 0.995, f"{model_name} morph {morph_ok}/{total}"
    assert lemma_ok / total >= 0.995, f"{model_name} lemma {lemma_ok}/{total}"
