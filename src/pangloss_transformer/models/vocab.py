"""Target-language morphology vocabulary and slot-factorization tables.

Indexes readings using duck-typed analysis/layer/event objects (no dependency on
external grammar engines or private database formats). Special tokens occupy fixed
leading IDs so embeddings, masks, and unseen-row counters align consistently across
training, collapse, fine-tuning, and ``PGMLM1`` export.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

TOK_PAD = "<PAD>"
TOK_UNK = "<UNK>"
TOK_MASK = "<MASK>"
TOK_UNPARSED = "<UNPARSED>"
TOK_BOS = "<BOS>"
TOK_EOS = "<EOS>"
SPECIAL_TOKS: tuple[str, ...] = (
    TOK_PAD,
    TOK_UNK,
    TOK_MASK,
    TOK_UNPARSED,
    TOK_BOS,
    TOK_EOS,
)

ID_PAD = 0
ID_UNK = 1
ID_MASK = 2
ID_UNPARSED = 3
ID_BOS = 4
ID_EOS = 5

MAX_AFFIX_DEFAULT = 8


def _side_kind(side: str) -> str:
    s = (side or "").lower()
    if s in ("pre", "prefix"):
        return "prefix"
    if s in ("suf", "suffix"):
        return "suffix"
    if s in ("cli", "clitic"):
        return "clitic"
    return s or "suffix"


def slot_key_of(layer: Any) -> str:
    """Canonical opaque slot key for a layer (``<slot>|<side>`` or ``<unslotted:<side>>``)."""
    slot = getattr(layer, "slot", "")
    side = getattr(layer, "side", "")
    if slot:
        return f"{slot}|{side}"
    return f"<unslotted:{_side_kind(side)}>"


@dataclass(frozen=True)
class EncodedReading:
    """Integer-encoded single morphological reading under a frozen ``MorphVocab``."""

    root_id: int
    pos_id: int
    root_pos_id: int
    aff_morph: tuple[int, ...]  # length max_affix, padded with 0
    aff_slot: tuple[int, ...]  # length max_affix, padded with 0
    aff_ord: tuple[int, ...]  # length max_affix, 0=pad, 1..8=pre, 9..16=suf
    excl_vals: tuple[int, ...]  # length n_excl, 0=absent, 1..K=val, -1=unseen-morph skip
    rep_indices: tuple[int, ...]  # sorted indices into rep_morphs present in this reading


class MorphVocab:
    """Per-language vocabulary and slot factorization fit strictly on training data.

    Indexes every reading on training sentences (not only reading 0) so training arms
    share identical vocabulary sizes and parameter counts without evaluation leakage.
    """

    def __init__(
        self,
        root_to_id: dict[str, int],
        pos_to_id: dict[str, int],
        morph_to_id: dict[str, int],
        slot_to_id: dict[str, int],
        excl_slots: tuple[tuple[str, tuple[str, ...]], ...],
        rep_morphs: tuple[str, ...],
        unamb_root_counts: dict[str, int],
        unamb_pos_counts: dict[str, int],
        unamb_pat_counts: dict[tuple[Any, ...], int],
        *,
        max_affix: int = MAX_AFFIX_DEFAULT,
    ) -> None:
        self.root_to_id = root_to_id
        self.pos_to_id = pos_to_id
        self.morph_to_id = morph_to_id
        self.slot_to_id = slot_to_id
        self.excl_slots = excl_slots
        self.rep_morphs = rep_morphs
        self.max_affix = max_affix

        self.unamb_root_counts = unamb_root_counts
        self.unamb_pos_counts = unamb_pos_counts
        self.unamb_pat_counts = unamb_pat_counts

        self.excl_val_maps: tuple[dict[str, int], ...] = tuple(
            {mid: i + 1 for i, mid in enumerate(mids)} for _, mids in excl_slots
        )
        self.excl_slot_idx: dict[str, int] = {sk: i for i, (sk, _) in enumerate(excl_slots)}
        self.rep_idx: dict[str, int] = {mid: i for i, mid in enumerate(rep_morphs)}

        offsets: list[tuple[int, int]] = []
        cursor = 0
        for _, mids in excl_slots:
            size = len(mids) + 1  # 0 = absent, 1..K = morpheme values
            offsets.append((cursor, cursor + size))
            cursor += size
        self.excl_slices: tuple[tuple[int, int], ...] = tuple(offsets)
        self.n_excl_logits: int = cursor

    @property
    def n_roots(self) -> int:
        return len(self.root_to_id)

    @property
    def n_pos(self) -> int:
        return len(self.pos_to_id)

    @property
    def n_morphs(self) -> int:
        return len(self.morph_to_id)

    @property
    def n_slots(self) -> int:
        return len(self.slot_to_id)

    @property
    def n_excl(self) -> int:
        return len(self.excl_slots)

    @property
    def n_rep(self) -> int:
        return len(self.rep_morphs)

    @staticmethod
    def pattern_key(analysis: Any) -> tuple[Any, ...]:
        layers = analysis.layers
        pre = tuple(layer.id for layer in reversed(layers) if _side_kind(layer.side) == "prefix")
        suf = tuple(layer.id for layer in layers if _side_kind(layer.side) != "prefix")
        return (analysis.pos, pre, suf)

    @classmethod
    def fit(
        cls,
        train_sents: Sequence[Sequence[Any]],
        *,
        max_affix: int = MAX_AFFIX_DEFAULT,
    ) -> MorphVocab:
        root_set: set[str] = set()
        pos_set: set[str] = set()
        morph_set: set[str] = set()
        slot_set: set[str] = set()
        slot_morphs: dict[str, set[str]] = collections.defaultdict(set)
        slot_max_pw: dict[str, int] = collections.defaultdict(int)

        unamb_root: collections.Counter[str] = collections.Counter()
        unamb_pos: collections.Counter[str] = collections.Counter()
        unamb_pat: collections.Counter[tuple[Any, ...]] = collections.Counter()

        for sent in train_sents:
            for ev in sent:
                if ev.kind == "punct":
                    if ev.analysis is not None:
                        root_set.add(ev.analysis.root.id)
                        pos_set.add(ev.analysis.pos)
                        pos_set.add(ev.analysis.root.pos)
                    continue
                if ev.kind != "word" or not ev.readings:
                    continue
                if len(ev.readings) == 1:
                    a0 = ev.readings[0]
                    unamb_root[a0.root.id] += 1
                    unamb_pos[a0.pos] += 1
                    unamb_pat[cls.pattern_key(a0)] += 1
                for analysis in ev.readings:
                    root_set.add(analysis.root.id)
                    pos_set.add(analysis.pos)
                    pos_set.add(analysis.root.pos)
                    pw: collections.Counter[str] = collections.Counter()
                    for layer in analysis.layers:
                        sk = slot_key_of(layer)
                        morph_set.add(layer.id)
                        slot_set.add(sk)
                        slot_morphs[sk].add(layer.id)
                        pw[sk] += 1
                    for sk, cnt in pw.items():
                        if cnt > slot_max_pw[sk]:
                            slot_max_pw[sk] = cnt

        root_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKS)}
        for r in sorted(root_set):
            root_to_id[r] = len(root_to_id)

        pos_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKS)}
        for p in sorted(pos_set):
            pos_to_id[p] = len(pos_to_id)

        morph_to_id = {TOK_PAD: 0, TOK_UNK: 1}
        for m in sorted(morph_set):
            morph_to_id[m] = len(morph_to_id)

        slot_to_id = {TOK_PAD: 0, TOK_UNK: 1}
        for s in sorted(slot_set):
            slot_to_id[s] = len(slot_to_id)

        excl_list: list[tuple[str, tuple[str, ...]]] = []
        rep_set: set[str] = set()
        for sk in sorted(slot_morphs):
            mids = tuple(sorted(slot_morphs[sk]))
            if slot_max_pw[sk] == 1 and not sk.startswith("<unslotted:"):
                excl_list.append((sk, mids))
            else:
                rep_set.update(mids)

        return cls(
            root_to_id=root_to_id,
            pos_to_id=pos_to_id,
            morph_to_id=morph_to_id,
            slot_to_id=slot_to_id,
            excl_slots=tuple(excl_list),
            rep_morphs=tuple(sorted(rep_set)),
            unamb_root_counts=dict(unamb_root),
            unamb_pos_counts=dict(unamb_pos),
            unamb_pat_counts=dict(unamb_pat),
            max_affix=max_affix,
        )

    def q0_priors(self, readings: Sequence[Any]) -> list[float]:
        """Smoothed unambiguous-count prior with uniform tie-breaking (no order bias)."""
        k = len(readings)
        if k == 0:
            return []
        if k == 1:
            return [1.0]
        rc = [self.unamb_root_counts.get(a.root.id, 0) for a in readings]
        pc = [self.unamb_pat_counts.get(self.pattern_key(a), 0) for a in readings]
        if any(x > 0 for x in rc) and len(set(rc)) > 1:
            ws = [float(x) + 1.0 for x in rc]
        elif any(x > 0 for x in pc) and len(set(pc)) > 1:
            ws = [float(x) + 1.0 for x in pc]
        else:
            ws = [1.0] * k
        tot = sum(ws)
        return [w / tot for w in ws]

    def encode_special(self, token_id: int) -> EncodedReading:
        z = (0,) * self.max_affix
        return EncodedReading(
            root_id=token_id,
            pos_id=token_id,
            root_pos_id=token_id,
            aff_morph=z,
            aff_slot=z,
            aff_ord=z,
            excl_vals=(0,) * self.n_excl,
            rep_indices=(),
        )

    def encode_analysis(self, analysis: Any | None) -> EncodedReading:
        if analysis is None:
            return self.encode_special(ID_UNPARSED)
        rid = self.root_to_id.get(analysis.root.id, ID_UNK)
        pid = self.pos_to_id.get(analysis.pos, ID_UNK)
        rpid = self.pos_to_id.get(analysis.root.pos, ID_UNK)

        pre_layers = [layer for layer in analysis.layers if _side_kind(layer.side) == "prefix"]
        suf_layers = [layer for layer in analysis.layers if _side_kind(layer.side) != "prefix"]

        aff_m: list[int] = []
        aff_s: list[int] = []
        aff_o: list[int] = []
        for dist, layer in enumerate(pre_layers[: self.max_affix]):
            aff_m.append(self.morph_to_id.get(layer.id, ID_UNK))
            aff_s.append(self.slot_to_id.get(slot_key_of(layer), ID_UNK))
            aff_o.append(min(dist + 1, 8))
        rem = self.max_affix - len(aff_m)
        if rem > 0:
            for dist, layer in enumerate(suf_layers[:rem]):
                aff_m.append(self.morph_to_id.get(layer.id, ID_UNK))
                aff_s.append(self.slot_to_id.get(slot_key_of(layer), ID_UNK))
                aff_o.append(min(dist + 9, 16))
        while len(aff_m) < self.max_affix:
            aff_m.append(0)
            aff_s.append(0)
            aff_o.append(0)

        excl_vals = [0] * self.n_excl
        rep_set: set[int] = set()
        for layer in analysis.layers:
            sk = slot_key_of(layer)
            si = self.excl_slot_idx.get(sk)
            if si is not None:
                v = self.excl_val_maps[si].get(layer.id)
                excl_vals[si] = v if v is not None else -1
            else:
                ri = self.rep_idx.get(layer.id)
                if ri is not None:
                    rep_set.add(ri)

        return EncodedReading(
            root_id=rid,
            pos_id=pid,
            root_pos_id=rpid,
            aff_morph=tuple(aff_m),
            aff_slot=tuple(aff_s),
            aff_ord=tuple(aff_o),
            excl_vals=tuple(excl_vals),
            rep_indices=tuple(sorted(rep_set)),
        )


def pack_readings(
    readings: Sequence[EncodedReading],
    vocab: MorphVocab,
    device: Any = "cpu",
    *,
    compact: bool = False,
) -> dict[str, Any]:
    """Pack a list of ``EncodedReading`` items into batched PyTorch tensors."""
    import torch

    n = len(readings)
    id_dtype = torch.int32 if compact else torch.long
    rep_dtype = torch.uint8 if compact else torch.float32
    r_id = torch.tensor([r.root_id for r in readings], dtype=id_dtype, device=device)
    p_id = torch.tensor([r.pos_id for r in readings], dtype=id_dtype, device=device)
    rp_id = torch.tensor([r.root_pos_id for r in readings], dtype=id_dtype, device=device)
    aff_m = torch.tensor([r.aff_morph for r in readings], dtype=id_dtype, device=device)
    aff_s = torch.tensor([r.aff_slot for r in readings], dtype=id_dtype, device=device)
    aff_o = torch.tensor([r.aff_ord for r in readings], dtype=id_dtype, device=device)
    excl = (
        torch.tensor([r.excl_vals for r in readings], dtype=id_dtype, device=device)
        if vocab.n_excl > 0
        else torch.zeros((n, 0), dtype=id_dtype, device=device)
    )
    rep = torch.zeros((n, vocab.n_rep), dtype=rep_dtype, device=device)
    if vocab.n_rep > 0:
        rows: list[int] = []
        cols: list[int] = []
        for i, r in enumerate(readings):
            for c in r.rep_indices:
                rows.append(i)
                cols.append(c)
        if rows:
            rep[
                torch.tensor(rows, dtype=torch.long, device=device),
                torch.tensor(cols, dtype=torch.long, device=device),
            ] = 1
    return {
        "root_id": r_id,
        "pos_id": p_id,
        "root_pos_id": rp_id,
        "aff_morph": aff_m,
        "aff_slot": aff_s,
        "aff_ord": aff_o,
        "excl_vals": excl,
        "rep_bits": rep,
    }


def build_excl_pack_buffers(
    excl_slices: Sequence[tuple[int, int]],
) -> tuple[Any, Any, Any]:
    """Precompute static index buffers for fused 3D exclusive-slot ``log_softmax``."""
    import torch

    n_excl = len(excl_slices)
    if n_excl == 0:
        return (
            torch.zeros((0, 0), dtype=torch.long),
            torch.zeros((0, 0), dtype=torch.bool),
            torch.zeros((0,), dtype=torch.long),
        )
    max_k = max(b - a for a, b in excl_slices)
    n_total = sum(b - a for a, b in excl_slices)
    pad_src_idx = torch.zeros((n_excl, max_k), dtype=torch.long)
    pad_mask = torch.zeros((n_excl, max_k), dtype=torch.bool)
    gather_idx = torch.zeros((n_total,), dtype=torch.long)
    pos = 0
    for s, (a, b) in enumerate(excl_slices):
        w = b - a
        for k in range(w):
            pad_src_idx[s, k] = a + k
            pad_mask[s, k] = True
            gather_idx[pos] = s * max_k + k
            pos += 1
    return pad_src_idx, pad_mask, gather_idx


def fused_excl_log_softmax(
    raw: Any,
    pad_src_idx: Any,
    pad_mask: Any,
    gather_idx: Any,
) -> Any:
    """Compute per-slice ``F.log_softmax`` across packed exclusive-slot logits."""
    import torch.nn.functional as F

    n_excl, max_k = pad_src_idx.shape
    if n_excl == 0:
        return raw
    n = raw.size(0)
    padded = raw[:, pad_src_idx.view(-1)].view(n, n_excl, max_k)
    padded = padded.masked_fill(~pad_mask.unsqueeze(0), float("-inf"))
    lp_pad = F.log_softmax(padded, dim=-1)
    return lp_pad.view(n, n_excl * max_k)[:, gather_idx]
