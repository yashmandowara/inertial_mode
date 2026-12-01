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
| [`build_flowmaps_hmi_rda_05.py`](../scripts/flowmap/build_flowmaps_hmi_rda_05.py) | HMI 5° → `hmi_rda_05_new_300`, the recommended dataset. Needs JSOC access only. See [data.md → Building](data.md#building-the-hmi-5-maps-from-scratch-recommended). |
| [`build_flowmaps_hmi_rda_15.py`](../scripts/flowmap/build_flowmaps_hmi_rda_15.py) | HMI 15° → `MAIN_FOLDER_fd15`. Needs `show_info` (NetDRMS) on the `helio` host. |
| [`build_flowmaps_gong_rda_15.py`](../scripts/flowmap/build_flowmaps_gong_rda_15.py) | GONG 15° → `GONG_MAPS_FOLDER`. The docstring explains how to fetch the raw tarballs from gong.nso.edu. |

## `paper/` — the paper workflow

In workflow order; see [paper_figures.md](paper_figures.md) for how to run them
and which line writes each figure.

| Script | What it does |
|---|---|
| [`modes_extraction.py`](../scripts/paper/modes_extraction.py) | Extraction of the 16 paper modes → `SFF_DIR` ([workflow stage 2](paper_figures.md#workflow-stages-23--eigenfunctions)). |
| [`modes_smoothing_and_errors.py`](../scripts/paper/modes_smoothing_and_errors.py) | Legendre projection, smoothing and error bars, `SFF_DIR` → `EF_DIR/k_<n>.npz` ([workflow stage 3](paper_figures.md#workflow-stages-23--eigenfunctions)). |
| [`flowmap_snapshots_and_amp_correction.py`](../scripts/paper/flowmap_snapshots_and_amp_correction.py) | `fig1`, `figb1`, `data_vorticity` — data overview |
| [`modes_frequency_and_linewidth.py`](../scripts/paper/modes_frequency_and_linewidth.py) | `fig2`, `mode_crossing_m3.pdf` |
| [`modes_eigenfunction_and_reynolds_stress.py`](../scripts/paper/modes_eigenfunction_and_reynolds_stress.py) | `fig3`–`fig9`, `figa1`, `EFs_k*` — eigenfunction galleries |
| [`reynolds_stress_modes_vs_fluc.py`](../scripts/paper/reynolds_stress_modes_vs_fluc.py) | ⚠️ `fig10`, `fig11`, `RS_derivative_42.pdf`, `RS_MCZF.pdf`, `RS_latcuts.pdf`, `RS_timecuts.pdf`, `Q_MZ.pdf`, `dMZ_dRSALL.pdf` |
| [`reynolds_stress_direct_fourier.py`](../scripts/paper/reynolds_stress_direct_fourier.py) | ⚠️ Reynolds stress directly from the flow maps → `fig12`, `figc1`, `figc2` |

## `thesis/`

| Script | Output |
|---|---|
| [`differential_rotation.py`](../scripts/thesis/differential_rotation.py) | `DR_hmi.v_sht_2drls.pdf`, `Thesis_DR*.png`, `Thesis_SI_regions.png` |
| [`intro_mode_sphere_maps.py`](../scripts/thesis/intro_mode_sphere_maps.py) | eigenfunction figure for the thesis introduction → `ef_intro.pdf` |

## `conference/` — talks, meetings, outreach

| Script | Output |
|---|---|
| [`Plots_Berlin2025.py`](../scripts/conference/Plots_Berlin2025.py) | conference-talk figures. **The only script with a hard-coded output path** (`/scratch/seismo/mandowara/2025_Berlin`), on purpose: a one-off. |
| [`Fachbeirat_2026.py`](../scripts/conference/Fachbeirat_2026.py) | figures for the 2026 Fachbeirat meeting → `FB2026_*.png` |
| [`Plot_night-of-science_streamplots.py`](../scripts/conference/Plot_night-of-science_streamplots.py) | outreach figures (orthographic streamplots) |

## `general/` — general tools

The place to start if you want a mode that is not in the paper.

| Script | What it does |
|---|---|
| [`single_mode_extraction.py`](../scripts/general/single_mode_extraction.py) | **Start here.** Extraction and smoothing of one mode, chosen by (m, comp, frequency), with an optional Lorentzian fit, over the full series or a chosen `TIME_RANGE`. Saves the u_φ, u_θ, divergence and vorticity eigenfunctions, all projected onto one SVD time dependence → `OUTPUT_ROOT/eigenfunctions_general`. The docstring explains the `comp` keyword. See the [README quickstart](../README.md#3-extract-a-mode). |
| [`power_spectra.py`](../scripts/general/power_spectra.py) | Latitude–frequency and frequency–m power spectra of u_φ, u_θ, vorticity and divergence, used to choose the latitude band and fit range before extracting a mode → `FIG_DIR/power_spectra`. |
| [`single_mode_sphere_maps.py`](../scripts/general/single_mode_sphere_maps.py) | Orthographic (cartopy) maps of the four eigenfunctions saved by `single_mode_extraction.py`: u_φ, u_θ, horizontal divergence and radial vorticity, with the flow as streamlines; north, equatorial and south views, with the critical latitudes marked. Raw or smoothed eigenfunction → `FIG_DIR/eigenfunctions_sphere`. |

## `others/`

**Variants of the paper scripts**

| Script | What it does |
|---|---|
| [`modes_smoothing_propagated_errors.py`](../scripts/others/modes_smoothing_propagated_errors.py) | Same as `paper/modes_smoothing_and_errors.py`, but the printed table uses a propagated error on the peak velocity (`estimate_vmax_error_propagation`). Writes the same `EF_DIR/k_<n>.npz` files. |
| [`modes_extraction_no_symmetry.py`](../scripts/others/modes_extraction_no_symmetry.py) | ⚠️ Self-labelled `NO SYMMETRY, DO NOT USE`. Kept for reference. |
| [`reynolds_stress_direct_fourier_1d.py`](../scripts/others/reynolds_stress_direct_fourier_1d.py) | Variant of `paper/reynolds_stress_direct_fourier.py`: Reynolds stress computed directly from the flow maps with a temporal FFT (`fft_omega`), for the active Sun, quiet Sun and full period → `reynold_stress_direct_all.pdf`. |
| [`reynolds_stress_direct_fourier_1d_m1.py`](../scripts/others/reynolds_stress_direct_fourier_1d_m1.py) | ⚠️ The same, restricted to m = 1 → `reynold_stress_1Dfft_m1.pdf`. |
| [`zonal_flow_flowmaps_vs_mode_rs.py`](../scripts/others/zonal_flow_flowmaps_vs_mode_rs.py) | ⚠️ Torsional oscillation measured from the flow maps themselves (Stonyhurst, \|lon\| ≤ 30°), not from the global rotation inversion, against the summed mode Reynolds stress and its acceleration → `zonalFlows_vs_RS.pdf`. A cross-check on `paper/reynolds_stress_modes_vs_fluc.py`. |
| [`reynolds_stress_modes_vs_fluc_bandpass.py`](../scripts/others/reynolds_stress_modes_vs_fluc_bandpass.py) | ⚠️ Earlier version of `paper/reynolds_stress_modes_vs_fluc.py`; also shows the flow-map Reynolds stress band-passed to the inertial range (31.7 < \|ν\| ≤ 912 nHz) → `RS_derivative_22_filt.pdf`, `zonalFlows_vs_RS_GH32_filt.pdf`. Reads the `hmi_rda_05_new_300` flow maps. |

**Synthetic-data checks**

Validate the current and new algorithms on synthetic data, and check them against new
flow maps: run them after changing the FFT, windowing or Reynolds-stress code, or
when a new flow-map dataset is added. These are **not**
unit tests: they need the flow maps and produce plots to inspect by eye. The
data-free unit tests are in [`tests/`](../tests).

| Script | What it does |
|---|---|
| [`synthetic_check_direct_reynolds_stress.py`](../scripts/others/synthetic_check_direct_reynolds_stress.py) | Direct Reynolds-stress calculation on a synthetic mode, built in the Carrington and Stonyhurst frames and masked with the real HMI 5° data coverage (`MAIN_FOLDER_fd05`) |
| [`synthetic_check_amplitude_correction.py`](../scripts/others/synthetic_check_amplitude_correction.py) | Compares the `'new'`, `'old'` and `'old2'` amplitude corrections in `calculate_fft_custom_window`, on the flow maps and on a synthetic mode masked with the data coverage |

**Other analyses**

| Script | Output |
|---|---|
| [`vorticity_divergence_power_spectra.py`](../scripts/others/vorticity_divergence_power_spectra.py) | vorticity and divergence power spectra → `vort_m1-14_2D.pdf`, `div_m1-14_2D.pdf`, `vort_1Dpower.pdf` |
| [`model_vs_obs_reynolds_stress.py`](../scripts/others/model_vs_obs_reynolds_stress.py) | observed Reynolds stress against Mukhopadhyay's eigenmode models |
| [`mode_power_vs_magnetic_field.py`](../scripts/others/mode_power_vs_magnetic_field.py) | mode power and SVD Reynolds stress against the radial magnetic field |
| [`model_vs_obs_linewidths.py`](../scripts/others/model_vs_obs_linewidths.py) | `gamma_m.pdf` — observed vs theoretical linewidths |
| [`eigenfunctions_m1238_active_quiet.py`](../scripts/others/eigenfunctions_m1238_active_quiet.py) | `ef_m1238.pdf`, `efdiv_m1238.pdf`, `ef_m123x2.pdf` |
| [`m3_power_vs_time.py`](../scripts/others/m3_power_vs_time.py) | `powervsm`, `powervslat`, `m3_powervst_o`, `singular_values.png` |
| [`m3_linear_model_supplementary.py`](../scripts/others/m3_linear_model_supplementary.py) | supplementary m=3 linear-model figures from the theory grids |
| [`m4_low_latitude_power.py`](../scripts/others/m4_low_latitude_power.py) | m=4 low-latitude analysis |
| [`power_spectra_lon_mean_removed.py`](../scripts/others/power_spectra_lon_mean_removed.py) | power spectra with the longitudinal mean removed |
| [`fit_monte_carlo_errors.py`](../scripts/others/fit_monte_carlo_errors.py) | **Not** a unit test (those are in [`tests/`](../tests)) — a scratch script for the Monte-Carlo error estimation on real spectra |

---

## Known rough edges

- [`vorticity_divergence_power_spectra.py`](../scripts/others/vorticity_divergence_power_spectra.py#L169)
  uses undefined `nta` / `ntq` (lines 169–174). That cell cannot run as
  written; it presumably relied on state from an interactive session.
- [`m3_linear_model_supplementary.py`](../scripts/others/m3_linear_model_supplementary.py#L253)
  calls an undefined `f_diff` (line 253): an interpolator of the model's
  background rotation Ω(r, θ) in nHz, called as `f_diff(r, theta)` (e.g. a
  `RectBivariateSpline`). It is used to contour the critical surface
  (Ω − Ω₀)/Ω₀ = ω/m on the meridional cut. The script still runs, because
  that path is behind `have_diffrot = False` and the meridional plot calls are
  commented out. To enable it, build `f_diff` from the rotation profile used for
  the `RZ_final_nu_top_7e12` model runs and set `have_diffrot = True`.

- [`reynolds_stress_modes_vs_fluc.py`](../scripts/paper/reynolds_stress_modes_vs_fluc.py#L154)
  calls `rs_full_sm1 = np.nan_to_num(rs_full_sm1)` after `gaussian_filter_nan`.
  This keeps behaviour that used to happen implicitly, back when the helper
  mutated its input. Removing it excludes those NaNs from panel (e) and the
  active/quiet means, which changes those numbers.
