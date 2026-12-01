# Script index

Every script in [`scripts/`](../scripts), grouped by folder. Run each with
`python`; cells are marked `# %%`.
Inputs are flow maps (via `read_flowmaps`, see [data.md](data.md)) or the
eigenfunctions in `EF_DIR`. Paths come from
[`config.py`](../src/inertial_mode/config.py) (see
[data.md → Paths](data.md#paths)), except for the one hard-coded path noted
under `conference/`.

| Folder | Contents |
|---|---|
| [`flowmap/`](#flowmap--building-flow-maps) | building the flow-map datasets |
| [`paper/`](#paper--the-paper-workflow) | the workflow behind the paper figures |
| [`thesis/`](#thesis) | thesis figures |
| [`conference/`](#conference--talks-meetings-outreach) | talks, meetings and outreach |
| [`general/`](#general--general-tools) | general tools: power spectra, single-mode extraction and plotting |
| [`others/`](#others) | variants, synthetic-data checks and other analyses |

---

## `flowmap/` — building flow maps

Run once per dataset. Each script explains its own flow-map build stages in its header.

| Script | What it does |
|---|---|
| [`Build_flowmaps_and_post_processing_HMIRDA05.py`](../scripts/flowmap/Build_flowmaps_and_post_processing_HMIRDA05.py) | HMI 5° → `hmi_rda_05_new_300`, the recommended dataset. Needs JSOC access only. See [data.md → Building](data.md#building-the-hmi-5-maps-from-scratch-recommended). |
| [`Build_flowmaps_and_post_processing_HMIRDA15.py`](../scripts/flowmap/Build_flowmaps_and_post_processing_HMIRDA15.py) | HMI 15° → `MAIN_FOLDER_fd15`. Needs `show_info` (NetDRMS) on the `helio` host. |
| [`Build_flowmaps_and_post_processing_GONGRDA15.py`](../scripts/flowmap/Build_flowmaps_and_post_processing_GONGRDA15.py) | GONG 15° → `GONG_MAPS_FOLDER`. The docstring explains how to fetch the raw tarballs from gong.nso.edu. |

## `paper/` — the paper workflow

In workflow order; see [paper_figures.md](paper_figures.md) for how to run them
and which line writes each figure.

| Script | What it does |
|---|---|
| [`eigenfunction_extraction_v0.py`](../scripts/paper/eigenfunction_extraction_v0.py) | Extraction of the 16 paper modes → `SFF_DIR` ([workflow stage 2](paper_figures.md#workflow-stages-23--eigenfunctions)). |
| [`Eigenfunction_smoothing_smoothtest.py`](../scripts/paper/Eigenfunction_smoothing_smoothtest.py) | Legendre projection, smoothing and error bars, `SFF_DIR` → `EF_DIR/k_<n>.npz` ([workflow stage 3](paper_figures.md#workflow-stages-23--eigenfunctions)). |
| [`Plots_data.py`](../scripts/paper/Plots_data.py) | `fig1`, `figb1`, `data_vorticity` — data overview |
| [`compare_mode_params.py`](../scripts/paper/compare_mode_params.py) | `fig2`, `mode_crossing_m3.pdf` |
| [`Plot_from_stored_efs.py`](../scripts/paper/Plot_from_stored_efs.py) | `fig3`–`fig9`, `figa1`, `EFs_k*` — eigenfunction galleries |
| [`torsional_oscillations_streamlined_32.py`](../scripts/paper/torsional_oscillations_streamlined_32.py) | ⚠️ `fig10`, `fig11`, `RS_derivative_42.pdf`, `RS_MCZF.pdf`, `RS_latcuts.pdf`, `RS_timecuts.pdf`, `Q_MZ.pdf`, `dMZ_dRSALL.pdf` |
| [`Direct_RS_calculation_and_plot_2DFFT.py`](../scripts/paper/Direct_RS_calculation_and_plot_2DFFT.py) | ⚠️ Reynolds stress directly from the flow maps → `fig12`, `figc1`, `figc2` |

## `thesis/`

| Script | Output |
|---|---|
| [`Plot_DR.py`](../scripts/thesis/Plot_DR.py) | `DR_hmi.v_sht_2drls.pdf`, `Thesis_DR*.png`, `Thesis_SI_regions.png` |

## `conference/` — talks, meetings, outreach

| Script | Output |
|---|---|
| [`Plots_Berlin2025.py`](../scripts/conference/Plots_Berlin2025.py) | conference-talk figures. **The only script with a hard-coded output path** (`/scratch/seismo/mandowara/2025_Berlin`), on purpose: a one-off. |
| [`Fachbeirat_2026.py`](../scripts/conference/Fachbeirat_2026.py) | figures for the 2026 Fachbeirat meeting → `FB2026_*.png` |
| [`Plot_ef_intro.py`](../scripts/conference/Plot_ef_intro.py) | `ef_intro.pdf` |
| [`Plot_night-of-science_streamplots.py`](../scripts/conference/Plot_night-of-science_streamplots.py) | outreach figures (orthographic streamplots) |

## `general/` — general tools

The place to start if you want a mode that is not in the paper.

| Script | What it does |
|---|---|
| [`eigenfunction_for_others.py`](../scripts/general/eigenfunction_for_others.py) | One mode, end to end → `OTHERS_DIR`. |
| [`eigenfunction_extraction_general.py`](../scripts/general/eigenfunction_extraction_general.py) | **Start here.** Extraction and smoothing of one mode, chosen by (m, comp, frequency), with an optional Lorentzian fit, over the full series or a chosen `TIME_RANGE`. Saves the u_φ, u_θ, divergence and vorticity eigenfunctions, all projected onto one SVD time dependence → `OUTPUT_ROOT/eigenfunctions_general`. The docstring explains the `comp` keyword. See the [README quickstart](../README.md#3-extract-a-mode). |
| [`Plot_power_spectra.py`](../scripts/general/Plot_power_spectra.py) | Latitude–frequency and frequency–m power spectra of u_φ, u_θ, vorticity and divergence, used to choose the latitude band and fit range before extracting a mode → `FIG_DIR/Plot_power_spectra`. |
| [`Plot_eigenfunctions_sphere.py`](../scripts/general/Plot_eigenfunctions_sphere.py) | Orthographic (cartopy) maps of the four eigenfunctions saved by `eigenfunction_extraction_general.py`: u_φ, u_θ, horizontal divergence and radial vorticity, with the flow as streamlines; north, equatorial and south views, with the critical latitudes marked. Raw or smoothed eigenfunction → `FIG_DIR/eigenfunctions_sphere`. |

## `others/`

**Variants of the paper scripts**

| Script | What it does |
|---|---|
| [`Eigenfunction_smoothing.py`](../scripts/others/Eigenfunction_smoothing.py) | Same as `paper/Eigenfunction_smoothing_smoothtest.py`, but the printed table uses a propagated error on the peak velocity (`estimate_vmax_error_propagation`). Writes the same `EF_DIR/k_<n>.npz` files. |
| [`eigenfunction_extraction_asymm.py`](../scripts/others/eigenfunction_extraction_asymm.py) | ⚠️ Self-labelled `NO SYMMETRY, DO NOT USE`. Kept for reference. |
| [`Direct_RS_calculation_and_plot.py`](../scripts/others/Direct_RS_calculation_and_plot.py) | Reynolds stress computed directly from the flow maps, not from the fitted modes. |
| [`Direct_RS_calculation_and_plot_overlapm1.py`](../scripts/others/Direct_RS_calculation_and_plot_overlapm1.py) | ⚠️ `_overlapm1` variant → `reynold_stress_1Dfft_m1.pdf`. |
| [`torsional_oscillations.py`](../scripts/others/torsional_oscillations.py) | ⚠️ the original, longest torsional-oscillation analysis |
| [`torsional_oscillations_streamlined.py`](../scripts/others/torsional_oscillations_streamlined.py) | ⚠️ `zonalFlows_vs_RS.pdf` |
| [`torsional_oscillations_streamlined_GH.py`](../scripts/others/torsional_oscillations_streamlined_GH.py) | ⚠️ `zonalFlows_vs_RS_GH.pdf/.png` |
| [`torsional_oscillations_streamlined_32_filt.py`](../scripts/others/torsional_oscillations_streamlined_32_filt.py) | ⚠️ `RS_derivative_22_filt.pdf`, `zonalFlows_vs_RS_GH32_filt.pdf`; also reads the `hmi_rda_05_new_300` flow maps |

**Synthetic-data checks**

Validate the current and new algorithms on synthetic data, and check them against new
flow maps: run them after changing the FFT, windowing or Reynolds-stress code, or
when a new flow-map dataset is added. Despite the `Test_` prefix these are **not**
unit tests: they need the flow maps and produce plots to inspect by eye. The
data-free unit tests are in [`tests/`](../tests).

| Script | What it does |
|---|---|
| [`Test_direct_rs_calculation.py`](../scripts/others/Test_direct_rs_calculation.py) | Direct Reynolds-stress calculation on a synthetic mode, built in the Carrington and Stonyhurst frames and masked with the real HMI 5° data coverage (`MAIN_FOLDER_fd05`) |
| [`Test_amplitude_correction.py`](../scripts/others/Test_amplitude_correction.py) | Compares the `'new'`, `'old'` and `'old2'` amplitude corrections in `calculate_fft_custom_window`, on the flow maps and on a synthetic mode masked with the data coverage |

**Other analyses**

| Script | Output |
|---|---|
| [`Direct_vorticity_div_2DFFT.py`](../scripts/others/Direct_vorticity_div_2DFFT.py) | vorticity and divergence power spectra → `vort_m1-14_2D.pdf`, `div_m1-14_2D.pdf`, `vort_1Dpower.pdf` |
| [`Compare_RS_modelobs_discussion.py`](../scripts/others/Compare_RS_modelobs_discussion.py) | observed Reynolds stress against Mukhopadhyay's eigenmode models |
| [`modepower_vs_Br.py`](../scripts/others/modepower_vs_Br.py) | mode power and SVD Reynolds stress against the radial magnetic field |
| [`Plot_gamma_obstheory_discussion.py`](../scripts/others/Plot_gamma_obstheory_discussion.py) | `gamma_m.pdf` — observed vs theoretical linewidths |
| [`Plot_m1238_ef.py`](../scripts/others/Plot_m1238_ef.py) | `ef_m1238.pdf`, `efdiv_m1238.pdf`, `ef_m123x2.pdf` |
| [`Plot_m3_powervst.py`](../scripts/others/Plot_m3_powervst.py) | `powervsm`, `powervslat`, `m3_powervst_o`, `singular_values.png` |
| [`m3_LinearModel_Sup.py`](../scripts/others/m3_LinearModel_Sup.py) | supplementary m=3 linear-model figures from the theory grids |
| [`m4_LLanalysis.py`](../scripts/others/m4_LLanalysis.py) | m=4 low-latitude analysis |
| [`powerSpectra_LonMeanRemoved.py`](../scripts/others/powerSpectra_LonMeanRemoved.py) | power spectra with the longitudinal mean removed |
| [`test_fitwithMCerrors.py`](../scripts/others/test_fitwithMCerrors.py) | **Not** a unit test (those are in [`tests/`](../tests)) — a scratch script for the Monte-Carlo error estimation on real spectra |

---

## Known rough edges

- [`Direct_vorticity_div_2DFFT.py`](../scripts/others/Direct_vorticity_div_2DFFT.py#L169)
  uses undefined `nta` / `ntq` (lines 169–174), and
  [`m3_LinearModel_Sup.py`](../scripts/others/m3_LinearModel_Sup.py#L253) an undefined
  `f_diff` (line 253). Those cells cannot run as written; they presumably relied
  on state from an interactive session.
- `sinusoid` / `sinusoid_resid` are duplicated between the HMIRDA05 and
  HMIRDA15 build scripts. They close over a script-level global (`nu_1y`), so
  moving them into the package would change their signature; not worth it for
  two rarely run scripts.
- [`torsional_oscillations_streamlined_32.py`](../scripts/paper/torsional_oscillations_streamlined_32.py#L154)
  calls `rs_full_sm1 = np.nan_to_num(rs_full_sm1)` after `gaussian_filter_nan`.
  This keeps behaviour that used to happen implicitly, back when the helper
  mutated its input. Removing it excludes those NaNs from panel (e) and the
  active/quiet means, which changes those numbers.
