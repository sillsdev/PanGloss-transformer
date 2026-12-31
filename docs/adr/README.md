# Architecture decision records

These records document design decisions inside `sillsdev/PanGloss-transformer`.
Cross-repository packaging, service-seam, and offline-privacy decisions live in
[`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss/tree/main/docs/adr) and
are linked here so both repositories stay consistent.

## Local records

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-pangloss-u-v2-universal-schema.md) | PanGloss-U v2 universal morphology schema | Accepted |
| [0002](0002-universal-c43-algebraic-pgmlm1-collapse.md) | Compact masked-morpheme transformer and algebraic `PGMLM1` collapse | Accepted |
| [0003](0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md) | Leipzig-to-feature bridge, active-feature masking, and unseen-root anchoring | Proposed |
| [0004](0004-three-repo-boundary-and-mit-hygiene.md) | Three-repository boundary and public MIT hygiene | Accepted |
| [0005](0005-long-term-goals-and-research-roadmap.md) | Long-term goals, execution order, and publication benchmarks | Accepted |

## Cross-linked records in `sillsdev/PanGloss`

- [PanGloss ADR 0038: Enhancer Morph-LM packaging (`MLM1`), `pg-morphlm`, and service seam](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)
  covers the unsigned `.pgpack` v2 `MLM1` section, pure-Rust `pg-morphlm` crate,
  `CandidateScorer` seam, and held-out deploy gate.
- [PanGloss ADR 0040: Offline-first, zero-backend, privacy-preserving new-stem preseeding and static gloss-vector pack](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md)
  covers the zero-telemetry rule and the optional `~1.2 MB` static English
  gloss-vector pack paired with `W_sem_out` for local new-stem seeding.
