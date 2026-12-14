# Pilot provenance: two byte streams, one calculation

The response archive records the **generation-time** SHA-256 digests. The
public scripts use English comments and docstrings. Their byte hashes differ
from the originals; the archived hashes were not overwritten. Of the 17 inputs
in the generation manifest, the other 15 are byte-identical in the public tree.

Run `python -B pilot/verify_provenance.py` from the package root. It checks all
17 files, the response archive and its embedded manifest. It applies the patch
in memory in both directions, verifies both byte streams, then compares Python
syntax trees and tokens without executing either script. The patch is oriented
from generation to publication, with paths relative to the package root. Preserve
mixed line endings: use the included byte-level replay rather than a text editor.

**Scope of equivalence.** Raw ASTs differ because docstrings are string nodes;
introspection of documentation is not identical. Removing only leading module,
class and function docstrings gives exactly equal executable ASTs with
`ast.dump(include_attributes=False)`. Normalising CRLF for the lexical test,
omitting comments and masking just those docstrings also gives identical token
types and spellings. AST digests below use Python 3.13.12.

## pilot/mt2d_pair.py

- Generation SHA-256: `77fa8f09e48252ebd45253e96509ecdfca1904db3085041d6c0568e87858acfb` (9342 bytes).
- Distributed SHA-256: `908366c01c611fde5a24f4ca3126a9b7ba46268ae86519f4a55f603e0131b8c9` (9478 bytes).
- Common executable AST SHA-256: `57edcb9739392b1373d7cb8f3ae595c8cd3b12fb0235322794f7d1c88862c280`.
- 11 comments and 8 docstrings changed; CRLF lines: 3 to 0.

## pilot/tm_fv.py

- Generation SHA-256: `b55f8cb6518b63839287537f52466382547bec3894f05903f3fda3aaef830c94` (6499 bytes).
- Distributed SHA-256: `1a70ec4d1080e82d60451ae99de795bba10a0e7c1d1828770a7e23c2f7415a0c` (6553 bytes).
- Common executable AST SHA-256: `d78b6bb7ee6840f83cc9a296af8bea6f10f9ebbe386ab677a7b1feabb2d6506b`.
- 3 comments and 5 docstrings changed; CRLF lines: 0 to 0.

## Archived evidence

- [Reversible unified diff](pilot_comments_diff.patch), SHA-256 `f4abfd4f988aa29b86c919a2c53010b6a7597b5b3b49a9a96b9602b5e8685e5f`.
- [Unmodified reconciliation record](pilot_reconciliation_report.json), SHA-256 `3b35d2cbf225ef44ec03e0510a79f25273b6f0703488d9180b1b541d3188cbb0`.
  The record's staging paths describe the original comparison. In this edition
  both files are in `pilot/`; paths in the public summary start at the package root.
- [Response archive](../data/tipper_responses.npz), SHA-256 `93d79f4090aff3262c40651ec66a91f0900edf796599039e74c11a1ef014e106`.

The public [summary](../data/tipper_summary.json) distinguishes
`provenance.input_sha256` (generation) from `distributed_input_sha256`
(shipping). The numerical response file is unchanged. A strict generation-time
cache check requires the original pilot bytes, not the translated copies.
