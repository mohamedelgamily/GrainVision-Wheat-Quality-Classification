# WheatSeedBelt dataset audit

The 3,923 unique labeled manifest IDs join exactly to 3,923 corresponding NumPy members in the author release. The central directory had no repeated CRC-and-size signatures. The class label and image path agree for all three annotated subsets. The two camera representations are views of one observation.

## Eligibility and verification

- Exclude 246 alternative-belt images to avoid a device-only class cue and because the alternative belt has no matching benchmark coverage.
- Exclude 352 training records belonging to accession prefixes 40 and 117, which are already represented in the benchmark.
- The uncapped plan contains 3,325 records from 12 development and 20 benchmark groups. There is no per-group or per-class sample cap.
- The author archive responds with HTTP byte ranges and the original 28,685,195,665-byte identity. Downloaded members pass ZIP length and CRC validation before receipt SHA-256 checks.
- The frozen plan SHA-256 is `1f4e85acd3134759e64425f289d0db007acc03000f55bf836a36664e0098117c`. The central directory SHA-256 is `f6789fe44a179ebca240ac61b28bcc495641bba8b3d4ef950c45610e170995f9`.

## Image quality and selection

Adaptive masks were inspected on development captures only. The 48-image packet-stratified review panel improved fixed-crop acceptance from 36 to 48. A subset of dark tips remained partially unsegmented, and field boundary annotations are unavailable. The acquisition proceeds over every eligible image. Release-level counts cannot substitute for the observed final coverage ledger. The completed audit and prediction gates are recorded in the [technical review](nested_review.md).
