# PC-PSSC experiments: private backup and release candidate

This repository remains **private**. No automatic publication or visibility change is configured.

## Prepared release candidate

Download [the candidate ZIP](release-candidate/pcpssc-release-candidate-20261012-v3.zip), verify [its SHA256](release-candidate/ARCHIVE_SHA256.txt), and extract it into an empty directory. The ZIP is self-contained with data, code, figures and documentation. [Browse the code and documentation](release-candidate/README.md) here; the data are bundled inside the ZIP.

The package includes 360 frozen instances, unchanged raw results, final tables, a portable reproduction entry point, pinned dependencies, updated PD/PD-Reset figure labels and provenance/checksum records. See [validation](release-candidate/VALIDATION.md).

Publication remains subject to [the publication checklist](release-candidate/PUBLICATION_CHECKLIST.md), including code/data licensing, benchmark-derived-data rights, final paper citation and the author's approval. No license has been chosen yet.

## Immutable private backup

[Original complete backup](archives/pcpssc-private-20261012.zip) and [checksum](archives/SHA256SUMS.txt) are preserved unchanged. This includes historical metadata and original benchmark inputs and is not the publication package.

**Do not simply make this entire repository public.** The old backup exists in Git history. The recommended future publication is a separate clean repository containing only the approved release candidate, while this complete backup stays private. No history rewrite or deletion has been performed.
