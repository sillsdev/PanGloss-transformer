# Architecture Decision Records

Decisions governing `sillsdev/PanGloss-transformer`. Cross-repository packaging,
service-seam, and offline-privacy decisions live in
[`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss/tree/main/docs/adr) and
are linked below rather than duplicated.

## Local ADRs

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-pangloss-u-v2-universal-schema.md) | PanGloss-U v2 universal morphology schema | Accepted |
| [0002](0002-universal-c43-algebraic-pgmlm1-collapse.md) | UniversalC43 architecture and algebraic `PGMLM1` v1 collapse | Accepted |
| [0003](0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md) | Leipzig↔UFeat bridge, active-UFeat masking, and unseen-root anchoring | Proposed |
| [0004](0004-three-repo-boundary-and-mit-hygiene.md) | Three-repository boundary and public MIT hygiene | Accepted |

## Cross-Linked ADRs in `sillsdev/PanGloss`

- [PanGloss ADR 0038 — Enhancer Morph-LM packaging (`MLM1`), `pg-morphlm`, and service seam](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)
  Defines the unsigned `.pgpack` v2 `MLM1` section, pure-Rust zero-ML-dep
  `pg-morphlm` crate, `CandidateScorer` seam, and held-out deploy gate.
- [PanGloss ADR 0040 — Offline-first, zero-backend, privacy-preserving new-stem preseeding & optional static gloss-vector pack](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md)
  Defines the zero-telemetry invariant and optional `~1.2 MB` static English
  gloss-vector pack paired with `W_sem_out` for local zero-retraining stem seeding.
