# Releasing NIOS

This document records the release sequence so version metadata stays consistent.

## Sequence (tag -> release -> DOI -> CITATION)

1. **Bump version.** Update `version` in `pyproject.toml`, `src/nios/__init__.py`,
   `README.md`, `README.pt-BR.md` and `CHANGELOG.md` (new section `## [X.Y.Z]`).
2. **Run the quality gate.** `python scripts/quality_gate.py` must pass with
   `new_skips=0` and synchronized versions.
3. **Tag.** Create the git tag `vX.Y.Z` on the release commit and push it.
4. **GitHub release.** Create the release from the tag; attach evidence artifacts.
5. **Zenodo deposit.** Zenodo mints the **version DOI** only after the release
   exists. Record it.
6. **Commit the CITATION.** Update `CITATION.cff` (`version`, `date-released`,
   `doi`, `preferred-citation.doi`) on `main` with the new version DOI. Commit
   and push. This is the only step that can happen after the tag, because the
   DOI did not exist before.

## Consistency rule

- `version` and `date-released` in `CITATION.cff` must match the `doi`.
- When `main` moves to the next version (e.g. `3.3.2`), the `doi` in
  `CITATION.cff` keeps pointing at the previous released version (`3.3.1`)
  until the new deposit mints its own DOI. Never reuse or guess a DOI.
- The concept DOI (`10.5281/zenodo.25667126`) never changes.

## Zenodo limitation (important)

The `CITATION.cff` archived inside a tag never contains that tag's own version
DOI, because the DOI is minted only after the release. Updating `CITATION.cff`
on `main` after the deposit is the correct path; do not try to amend the tag.

## Versions without a version DOI

Versions `v3.2.1` to `v3.2.3` were published without a version DOI (concept
DOI only). Do not backfill DOIs for them; record the gap here and in
`CHANGELOG.md`.
