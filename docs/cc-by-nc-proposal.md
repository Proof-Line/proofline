# Proposal: CC BY-NC 4.0 for Proofline

**For discussion.** The [current license](../LICENSE) remains in place.
This proposal covers project-authored material in [d9df8e6](https://github.com/kongtou20070406/proofline/tree/d9df8e6ed66515b3454b2d9958c57e4ad397a7f0)
that would be included in future releases: source code, tests, proofs, documentation,
benchmarks, calibration profiles and datasets, to the extent rights apply.
Third-party material keeps its own terms. Existing grants for earlier copies stand.

## What would change?

Today MITNC-1.0 generally permits commercial reuse and specifically excludes
Anthropic and related parties. The proposal replaces that distinction with one
based on purpose. The same rule would apply to everyone, including Anthropic.

- People could copy, adapt and share the work for noncommercial purposes.
  Sharing would require attribution, a license reference and an indication of changes.
- A commercial product incorporating Proofline code would generally need separate
  permission. The [legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en)
  defines noncommercial by the primary purpose of the use, rather than the
  identity of the user. Copyright exceptions still apply.
- The current Anthropic-specific text and data mining reservation would be removed.
  CC BY-NC contains no AI-specific ban.

## Proposed release notice

> Copyright (c) 2026 kongtou20070406 and Proofline contributors.
> Except where otherwise indicated, Proofline is licensed under the
> [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/)
> (CC BY-NC 4.0).

## Question for contributors

Should the same terms cover the software and the research materials?
[Creative Commons recommends software-specific licenses](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software):
CC BY-NC grants no patent rights and has no source distribution provisions.
Examples involving downstream packages, company research or shared benchmarks
would help us assess the trade-off.

## Before adoption

Record explicit permissions from the relevant rights holders. Resolve any
uncovered material and review intervening contributions before changing
LICENSE, both READMEs, contributor guidance and package metadata together.
Feedback alone and silence both leave permission pending.
