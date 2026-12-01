# TODO

Open items collected from the README and the other docs pages.

## README

- Once the paper is accepted by A&A, add the journal DOI to the README's
  Related publications (currently cites arXiv:2611.41653).
- Choose a license. Until one is added, this code carries no grant of reuse
  rights. MIT or BSD-3-Clause are the usual choices for this kind of astronomy
  analysis code; check whether your institute mandates one.

## [data.md](data.md)

- Link the Gizon et al. (2021) paper.
- Data needed to be retained or copied by ZC.
- Amplitude correction (state what is good).
- Flowmaps --> power spec (to do: 4 quantities, lat vs freq @ m and freq vs m
  @ latitudes, both symmetries and full, total power and normalized) -- more
  depth in 5 deg and 15 deg and different time chunks --> eigenfunction
  extraction --> smoothing.
- Email to IT support: list the true path of flowmap data/output used for
  streamplots night of science / to be archived, inode quota reduction.

## [paper_figures.md](paper_figures.md)

- Confirm which of the five scripts can be run against a dataset other than
  `hmi_rda_05_new_300`.
- The page records *where* each figure is made, not *what it shows*. Add a
  one-line caption per figure, and confirm the appendix lettering
  (`a`/`b`/`c`) matches the submitted manuscript.

## [scripts.md](scripts.md)

- The entries marked ⚠️ have suffixes whose meaning is not recoverable from the
  code. Fill in what `_32`, `_GH`, `_filt`, `_2DFFT`, `_overlapm1` and `_carr`
  denote, and mark which member of each family is current. Until then a
  newcomer cannot tell these apart.
