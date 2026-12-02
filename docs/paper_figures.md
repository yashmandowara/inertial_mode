# Paper figures

The numbered paper figures are the files named `fig*.pdf`. This page shows how
to get from a bare checkout to them, and which script and line writes each one.

---

## Workflow: how to generate these figures

Figures are the last of five **workflow stages**, each reading the previous
stage's files. Start at the first workflow stage whose output you are missing.
(Workflow stage 1 runs the flow-map build script, which has six **flow-map build
stages** of its own; see [data.md](data.md#building-the-hmi-5-maps-from-scratch-recommended).)

```
 (0) configure paths          $INERTIAL_MODE_DATA / $INERTIAL_MODE_OUT
      |
 (1) flow maps                build_flowmaps_hmi_rda_05.py                    -->  MAIN_FOLDER_fd05
      |                       dataset ID: hmi_rda_05_new_300                       (hours; restartable)
      |
 (2) raw eigenfunctions       modes_extraction.py                             -->  SFF_DIR
      |                       16 modes: M = [1,1,2,2,3,3,4,...,13]                 (long)
      |
 (3) smoothed eigenfunctions  modes_smoothing_and_errors.py                   -->  EF_DIR/k_1..16.npz
      |                                                                            (minutes)
 (4) figures                  the five scripts below                          -->  FIG_DIR/fig*.pdf
```

### Workflow stage 0 — paths

Set `INERTIAL_MODE_DATA` and `INERTIAL_MODE_OUT` as in
[data.md → Paths](data.md#paths), and check that `FIG_DIR`
(`$INERTIAL_MODE_OUT/2025_07`) is where you want the figures.

### Workflow stage 1 — flow maps

All five figure scripts use `hmi_rda_05_new_300`. **If your machine mounts
`/scratch/seismo`, skip this workflow stage**: the maps are
[already built](#existing-flow-maps-on-scratchseismo). Otherwise build them as
described in
[data.md → Building](data.md#building-the-hmi-5-maps-from-scratch-recommended).

#### Existing flow maps on `/scratch/seismo`

`read_flowmaps('hmi_rda_05_new_300')` finds these at the default `DATA_ROOT`.
Each file is labelled with the flow-map build stage that writes it (see the
[build script](../scripts/flowmap/build_flowmaps_hmi_rda_05.py):

```
/scratch/seismo/mandowara/HMIRDA05/            # = MAIN_FOLDER_fd05  (59 GB)
├── BBux_carr_intp.fits, BBuy_carr_intp.fits     build stage 6, Carrington grid   <-- loaded
├── metadata.npz                                 build stage 2, grids             <-- loaded
├── BBux_stony_intp.fits, BBuy_stony_intp.fits   build stage 6, Stonyhurst grid
├── BBux_stony_sub_tint.fits, BBuy_...           build stage 5, short time gaps filled
├── BBux_stony_sub.fits, BBuy_stony_sub.fits     build stage 4, 1-year systematic removed
├── BBax_s.fits, BBay_s.fits                     build stage 4, fit parameters of that systematic
├── BBux_os.fits, BBuy_os.fits                   build stage 3, outliers removed
├── ux_stony_raw.fits, uy_stony_raw.fits, metadata.pickle   build stage 2
└── raw/                                         build stage 1: grid_queries.fits + CR 2096–2299
```

Only the files marked `<-- loaded` are read
([`pipeline_v2.py:123-134`](../src/inertial_mode/pipeline_v2.py#L123-L134)).
The paper figures were made from these maps.

| | |
|---|---|
| time | 2010-04-30 → 2025-07-15 (`t_mid_dec` 2010.329 → 2025.538), 14666 maps |
| cadence | one map per 5° Carrington longitude, `dt ≈ 32730 s` (≈ 9.09 h) |
| latitude | 69 points, −85° → +85° |
| longitude | 144 points, 2.5° → 360° (Carrington) |
| radius | 4 depths, r/R = 0.99 → 0.99725 |

To use a copy elsewhere, point `INERTIAL_MODE_DATA` at its parent:
`read_flowmaps` needs `$INERTIAL_MODE_DATA/HMIRDA05/` with this layout.

### Workflow stages 2–3 — eigenfunctions

Needed if `EF_DIR` does not already hold `k_1.npz` … `k_16.npz`. Before running:

- **Extract all 16 modes** (the `M` list in
  [`modes_extraction.py`](../scripts/paper/modes_extraction.py)).
  The `fig3`–`fig9` panel grids assume 16 files in `EF_DIR`.
- **Workflow stage 3 reads [`GLOBAL_HS_FITS`](data.md#external-inputs-owned-by-other-people)**
  ([`modes_smoothing_and_errors.py:10`](../scripts/paper/modes_smoothing_and_errors.py#L10)),
  which is in another user's directory. If workflow stage 3 fails on a fresh machine,
  check that path first. Do not substitute `GLOBAL_HS_FITS_2024`: it covers a
  different time span, and the published figures used `GLOBAL_HS_FITS`.

```bash
python scripts/paper/modes_extraction.py                     # -> SFF_DIR, one .npz per mode
python scripts/paper/modes_smoothing_and_errors.py           # -> EF_DIR/k_<n>.npz
```

> **Where the eigenfunction noise is computed:** in
> [`legendre_projection.py`](../src/inertial_mode/legendre_projection.py), not in
> `pipeline_v2.py`. `project_onto_legendre_rs` smooths an eigenfunction by
> keeping Legendre coefficients up to `l_cutoff` and treats the rest as noise.
> Random realisations of that discarded part give the error bars on u_φ, u_θ
> and the Reynolds stress (`num_samples` draws). Errors on the fitted mode
> frequency and linewidth come separately from `estimate_errors_mc` in
> [`pipeline_v2.py`](../src/inertial_mode/pipeline_v2.py). The same functions
> give the error bars in
> [`single_mode_extraction.py`](../scripts/general/single_mode_extraction.py).

### Workflow stage 4 — the figures

Run whichever scripts cover the figures you want, in any order. **Each one
overwrites its figures in `FIG_DIR` as soon as it runs.** Copy any figures you
want to keep first. `flowmap_snapshots_and_amp_correction.py` and
`modes_eigenfunction_and_reynolds_stress.py` have a `save_fig` flag near the
top (default `True`); the other three always save.

```bash
python scripts/paper/flowmap_snapshots_and_amp_correction.py     # fig1,  figb1
python scripts/paper/modes_frequency_and_linewidth.py            # fig2
python scripts/paper/modes_eigenfunction_and_reynolds_stress.py  # fig3-fig5, fig7-fig9, figa1
python scripts/paper/reynolds_stress_modes_vs_fluc.py            # fig10, fig11
python scripts/paper/reynolds_stress_direct_fourier.py           # fig12, figc1, figc2
```

Most of the runtime is loading data, so to tweak a single figure, re-run only
its `# %%` cell in an interactive session.

---

## Figure index

`fig<N>` are main-text figures; `figa*` / `figb*` / `figc*` are appendices A, B
and C. All are written to `FIG_DIR`, as `.pdf` plus a `.png` of the same name
(except `fig10`, `fig11` and `figb1`, which are PDF only).

| Figure | Script | Line |
|---|---|---|
| `fig1` | [`flowmap_snapshots_and_amp_correction.py`](../scripts/paper/flowmap_snapshots_and_amp_correction.py#L88) | 88 |
| `fig2` | [`modes_frequency_and_linewidth.py`](../scripts/paper/modes_frequency_and_linewidth.py#L188) | 188 |
| `fig3`–`fig5` | [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py#L197) | 197 |
| `fig7` | [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py#L277) | 277 |
| `fig8` | [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py#L491) | 491 |
| `fig9` | [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py#L351) | 351 |
| `fig10` | [`reynolds_stress_modes_vs_fluc.py`](../scripts/paper/reynolds_stress_modes_vs_fluc.py#L620) | 620 |
| `fig11` | [`reynolds_stress_modes_vs_fluc.py`](../scripts/paper/reynolds_stress_modes_vs_fluc.py#L739) | 739 |
| `fig12` | [`reynolds_stress_direct_fourier.py`](../scripts/paper/reynolds_stress_direct_fourier.py#L463) | 463 |
| `figa1` | [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py#L525) | 525 |
| `figb1` | [`flowmap_snapshots_and_amp_correction.py`](../scripts/paper/flowmap_snapshots_and_amp_correction.py#L112) | 112 |
| `figc1` | [`reynolds_stress_direct_fourier.py`](../scripts/paper/reynolds_stress_direct_fourier.py#L550) | 550 |
| `figc2` | [`reynolds_stress_direct_fourier.py`](../scripts/paper/reynolds_stress_direct_fourier.py#L412) | 412 |

`fig3`–`fig5` come from one loop (`for I, group in enumerate(groups)`), with 4, 6
and 6 modes. There is no `fig6`. The modes are taken from `EF_DIR` **in file-modification-time order**,
so re-running `modes_smoothing_and_errors.py` on a subset of modes can reshuffle
the panels.

What each script reads:

| Script | Writes | Reads |
|---|---|---|
| [`flowmap_snapshots_and_amp_correction.py`](../scripts/paper/flowmap_snapshots_and_amp_correction.py) | `fig1`, `figb1` | raw flow maps |
| [`modes_frequency_and_linewidth.py`](../scripts/paper/modes_frequency_and_linewidth.py) | `fig2` | `EF_DIR` (the fitted ν₀, γ stored in each `k_*.npz`) |
| [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py) | `fig3`–`fig5`, `fig7`–`fig9`, `figa1` | `EF_DIR` |
| [`reynolds_stress_modes_vs_fluc.py`](../scripts/paper/reynolds_stress_modes_vs_fluc.py) | `fig10`, `fig11` | `EF_DIR` and raw flow maps |
| [`reynolds_stress_direct_fourier.py`](../scripts/paper/reynolds_stress_direct_fourier.py) | `fig12`, `figc1`, `figc2` | raw flow maps |

These scripts also write other exploratory plots; [scripts.md](scripts.md)
lists them.
