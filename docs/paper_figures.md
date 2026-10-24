# Paper figure index

The figures that follow the `fig*.pdf` naming convention are the numbered
figures of the paper. This page maps each one back to the script and line that
writes it, so you can regenerate a single figure without reading every script.

---

## Workflow: how to generate these figures

**Where to start:** figures are the *last* stage of a four-stage pipeline. Each
stage writes files that the next one reads, so you cannot run a plotting script
against a bare checkout — nothing in this repository ships with data. Work out
how far down the chain you already are, then start at the first stage whose
output you are missing.

```
 (0) configure paths          src/inertial_mode/config.py  or  $INERTIAL_MODE_DATA / $INERTIAL_MODE_OUT
      |
 (1) flow maps                Build_flowmaps_and_post_processing_HMIRDA05.py  -->  MAIN_FOLDER_fd05
      |                       dataset ID: hmi_rda_05_new_300                       (hours; restartable)
      |
 (2) raw eigenfunctions       eigenfunction_extraction_v0.py                  -->  SFF_DIR
      |                       16 modes: M = [1,1,2,2,3,3,4,...,13]                 (long)
      |
 (3) smoothed eigenfunctions  Eigenfunction_smoothing.py                      -->  EF_DIR/k_1..16.npz
      |                                                                            (minutes)
 (4) figures                  the five scripts below                          -->  FIG_DIR/fig*.pdf
```

### Stage 0 — paths (always)

Every path lives in `src/inertial_mode/config.py`. Either edit `DATA_ROOT` and
`OUTPUT_ROOT` there, or set the two environment variables:

```bash
export INERTIAL_MODE_DATA=/path/to/your/inputs
export INERTIAL_MODE_OUT=/path/to/your/outputs
pip install -e .
```

Confirm `FIG_DIR` points where you want the PDFs before running anything —
three of the five scripts save unconditionally and will overwrite what is there.

### Stage 1 — flow maps

Needed only if you do not already have a flow-map dataset on disk. With JSOC
access you can build the recommended one from scratch; see
[data.md](data.md#building-the-hmi-5-maps-from-scratch-recommended). All five
figure scripts assume `hmi_rda_05_new_300`.

```bash
pip install -e '.[flowmaps]'
python scripts/Build_flowmaps_and_post_processing_HMIRDA05.py
```

#### Where the published figures' flow maps actually live

The maps behind the figures in the paper are already built and sitting on
institute storage. If you are on a machine that mounts `/scratch/seismo`, you do
**not** need to re-run stage 1 — `read_flowmaps('hmi_rda_05_new_300')` finds them
at the default `DATA_ROOT`:

```
/scratch/seismo/mandowara/HMIRDA05/            # = MAIN_FOLDER_fd05  (44 GB total)
├── BBux_carr_intp.fits    4.7 GB   prograde u_phi, Carrington grid   <-- loaded
├── BBuy_carr_intp.fits    4.7 GB   southward u_theta, Carrington grid <-- loaded
├── metadata.npz           678 KB   lat / lon / r / t_mid_dec grids    <-- loaded
├── BBux_stony_intp.fits, BBuy_stony_intp.fits   Stonyhurst-grid counterparts
├── BBux_os.fits, BBuy_os.fits                   fitted 1-year systematic
├── BBux_stony_sub.fits, BBuy_stony_sub.fits     systematic-subtracted, pre-interp
├── ux_stony_raw.fits, uy_stony_raw.fits         stage-2 raw assembly
└── raw/                   6.0 GB   grid_queries.fits + CR 2096–2299 (204 files)
```

Only the three files marked `<-- loaded` are read at run time
([`pipeline_v2.py:136-147`](../src/inertial_mode/pipeline_v2.py#L136-L147)); the
rest are stage-2/3/4 intermediates kept so the build is restartable. Written
2025-08-14.

What that dataset covers:

| | |
|---|---|
| time | 2010-04-30 → 2025-07-15 (`t_mid_dec` 2010.329 → 2025.538), 14666 maps |
| cadence | one map per 5° Carrington longitude, `dt ≈ 32730 s` (≈ 9.09 h) |
| latitude | 69 points, −85° → +85° |
| longitude | 144 points, 2.5° → 360° (Carrington) |
| radius | 4 depths, r/R = 0.99 → 0.99725 |

To point at a copy elsewhere, set `INERTIAL_MODE_DATA` (stage 0) so that
`$INERTIAL_MODE_DATA/HMIRDA05` is the directory above — the layout, not the
prefix, is what `read_flowmaps` depends on. The other seven `map_ID` values
resolve to sibling directories under the same root; see
[data.md](data.md#flow-map-datasets-map_id) for the full table.

### Stages 2–3 — eigenfunctions

Needed if `EF_DIR` does not already hold `k_1.npz` … `k_16.npz`. Four of the
five figure scripts read nothing else.

```bash
python scripts/eigenfunction_extraction_v0.py   # -> SFF_DIR, one .npz per mode
python scripts/Eigenfunction_smoothing.py       # -> EF_DIR/k_<n>.npz
```

The 16 modes come from the `M` list at the top of
[`eigenfunction_extraction_v0.py`](../scripts/eigenfunction_extraction_v0.py);
extract all of them, because the `fig3`–`fig9` panel grids are built from
whatever `EF_DIR` contains and assume 16 files.

### Stage 4 — the figures

With `EF_DIR` populated, run whichever of the five scripts covers the figure you
want (see the tables below). Order does not matter between them.

```bash
python scripts/Plots_data.py                                 # fig1,  figb1
python scripts/compare_mode_params.py                        # fig2
python scripts/Plot_from_stored_efs.py                       # fig3-fig9, figa1
python scripts/torsional_oscillations_streamlined_32.py      # fig10, fig11
python scripts/Direct_RS_calculation_and_plot_2DFFT.py       # fig12, figc1, figc2
```

These are jupytext "percent" files. Running them with `python` top to bottom
works, but for figure tweaking open them as notebooks (see the README section on
notebooks) and re-run only the cell you care about — most of the runtime is in
the data loading at the top.

**If you only want to reproduce the whole set and have the data:** run the five
commands above; that is the entire figure stage.

You do **not** need to populate `MC_DIR` / `MC_GAMMA_DIR` for any of this.
`Eigenfunction_smoothing.py` computes its own error bars in-process
(`project_onto_legendre_rs(..., num_samples=1000)` and `estimate_errors_mc`);
those directories hold older standalone Monte-Carlo runs that the figure
pipeline does not read.

It does, however, need one **external** input:
[`Eigenfunction_smoothing.py:8`](../scripts/Eigenfunction_smoothing.py#L8) opens
`GLOBAL_HS_FITS`, the global-helioseismology differential-rotation inversion,
which lives under `ZHICHAO_CODES` — another user's directory, outside
`DATA_ROOT`. If stage 3 fails on a fresh machine, check that path first. Note
also that `config.py` offers two vintages (`GLOBAL_HS_FITS` and
`GLOBAL_HS_FITS_2024`) covering different time spans; they are not
interchangeable, and the published figures used `GLOBAL_HS_FITS`.

> **TODO (needs the author):** confirm which of the five scripts can be run
> against a dataset other than `hmi_rda_05_new_300`.

---

All of them go to `FIG_DIR` (see `inertial_mode.config`, currently
`<OUTPUT_ROOT>/2025_07`). Every script listed here also writes a `.png`
alongside the `.pdf`, at the same stem.

Naming: `fig<N>` are the main-text figures, `figa*` / `figb*` / `figc*` the
appendix figures (appendix A, B, C).

## Main text

| Figure | Script | Line |
|---|---|---|
| `fig1` | [`Plots_data.py`](../scripts/Plots_data.py) | 82 |
| `fig2` | [`compare_mode_params.py`](../scripts/compare_mode_params.py) | 204 |
| `fig3`–`fig6` | [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | 184 |
| `fig7` | [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | 264 |
| `fig8` | [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | 479 |
| `fig9` | [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | 338 |
| `fig10` | [`torsional_oscillations_streamlined_32.py`](../scripts/torsional_oscillations_streamlined_32.py) | 614 |
| `fig11` | [`torsional_oscillations_streamlined_32.py`](../scripts/torsional_oscillations_streamlined_32.py) | 735 |
| `fig12` | [`Direct_RS_calculation_and_plot_2DFFT.py`](../scripts/Direct_RS_calculation_and_plot_2DFFT.py) | 459 |

`fig3`–`fig6` are one figure per set of four modes, written by the
`for I in np.arange(4)` loop as `fig{I+3}.pdf`. The modes come from the 16
`k_*.npz` files in `EF_DIR`, **ordered by file modification time**
(`sorted(ffiles, key=os.path.getmtime)`), so which mode lands in which panel
depends on when the files were written — re-running `Eigenfunction_smoothing.py`
on a subset can reshuffle them.

## Appendix

| Figure | Script | Line |
|---|---|---|
| `figa1` | [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | 513 |
| `figb1` | [`Plots_data.py`](../scripts/Plots_data.py) | 107 |
| `figc1` | [`Direct_RS_calculation_and_plot_2DFFT.py`](../scripts/Direct_RS_calculation_and_plot_2DFFT.py) | 546 |
| `figc2` | [`Direct_RS_calculation_and_plot_2DFFT.py`](../scripts/Direct_RS_calculation_and_plot_2DFFT.py) | 408 |

## By script

Five scripts cover the whole set. Three of them write several figures, so run
them top to bottom rather than hunting for one cell.

| Script | Writes | Reads |
|---|---|---|
| [`Plots_data.py`](../scripts/Plots_data.py) | `fig1`, `figb1` | raw flow maps via `read_flowmaps` |
| [`compare_mode_params.py`](../scripts/compare_mode_params.py) | `fig2` | fitted mode parameters |
| [`Plot_from_stored_efs.py`](../scripts/Plot_from_stored_efs.py) | `fig3`–`fig9`, `figa1` | the `k_*.npz` eigenfunctions in `EF_DIR` |
| [`torsional_oscillations_streamlined_32.py`](../scripts/torsional_oscillations_streamlined_32.py) | `fig10`, `fig11` | `EF_DIR` plus raw maps for `hmi_rda_05_new_300` |
| [`Direct_RS_calculation_and_plot_2DFFT.py`](../scripts/Direct_RS_calculation_and_plot_2DFFT.py) | `fig12`, `figc1`, `figc2` | raw flow maps |

Each also writes non-`fig*` output — exploratory plots under other names. See
[scripts.md](scripts.md) for the full per-script output lists.

`Plots_data.py` and `Plot_from_stored_efs.py` gate their saves behind a
`save_fig` flag near the top (both default to `True`); the other three save
unconditionally. So every script here overwrites files in `FIG_DIR` as soon as
you run it.

> **TODO (needs the author):** this page records *where* each figure is made,
> not *what it shows*. Add a one-line caption per figure, and confirm the
> appendix lettering (`a`/`b`/`c`) matches the submitted manuscript.
