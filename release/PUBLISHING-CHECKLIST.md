# Before this repository goes public

Nothing has been pushed, tagged or linked from any DOI. This branch (`release-prep`) is local only.

## Decisions approved by the owner on 2026-12-11

1. **Licences** (see `LICENSING.md`): MIT for code ("Copyright (c) 2026 Cristian Andrade, Last Horizon"), CC BY 4.0 for our own derived data and figures (`LICENSE-DATA`).
   Third-party material keeps its own licence (`THIRD_PARTY_NOTICES.md`).
2. **Author credit**: "Cristian Andrade, Last Horizon" in `CITATION.cff`, the README and `LICENSE`.

## Still open

1. **GitHub owner / organisation is not decided.** Repository URLs are placeholders (`https://github.com/<org>/<repo>`) in `CITATION.cff`; fill them in once decided.
   Creating the repository, and linking it from DOI records or the website, each need the owner's approval.
2. **Publish from a clean export, not this history.** The git history and some tracked files carry internal working names, internal paths and a 12 MB internal
   labelling page. `scripts/export_public_tree.sh <dir>` builds a history-free copy that drops those files (list: `release/PUBLIC-EXCLUDE.txt`) and rewrites names in text documents.
   Internal working names remain as identifier values and column names in the frozen label/split files, in a few scripts, tests and run summaries; they are hashed in `labels/frozen_v1.sha256`
   and were deliberately not renamed. Decide whether to ship them as they are, or regenerate the frozen manifest (which would void the pre-declared hashes).
3. **AI-use disclosure**: the labels are AI-made; the README says so. Confirm the wording the lab uses elsewhere.

## Open items that block a clean public release

- Trusted-v2 is only 113 of 227 points rebuildable; the 114 "v2new" points depend on an archive that is not in this repository.
- Supplement tables of the DLR paper (`data/paper/`) have an unverified licence; they are excluded from the export.
- `labeling/manual_labeler_2026-11-29.html` is 12 MB (only file over 10 MB); excluded from the export.
- r3/r4 fine-tune weights are not tracked (git-ignored, regenerable by the scripts but only with hours of CPU).
- TTA and TerraMind arms were not re-run for this release check (DLR_released was).
- `make` is not installed on the build box, so the Makefile recipes were run as plain commands, not through `make`.
