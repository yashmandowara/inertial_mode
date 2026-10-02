# Script index

Every tracked script in [`scripts/`](../scripts). They are jupytext "percent"
files — run them top to bottom with `python`, or open them as notebooks (see
the README section on notebooks).

Most scripts consume either raw flow maps via `read_flowmaps` (see
[data.md](data.md)) or the stored eigenfunctions in `EF_DIR`. Paths come from
`inertial_mode.config`; nothing is hard-coded any more, with one noted exception.

> **TODO (needs the author):** the entries marked ⚠️ below have suffixes whose
> meaning is not recoverable from the code. Fill in what `_32`, `_GH`, `_filt`,
> `_2DFFT`, `_overlapm1` and `_carr` denote, and mark which member of each
> family is current. Until then a newcomer cannot tell these apart.

---

## 1. Building flow maps from raw data

Run once per dataset; they download/assemble and post-process the ring-diagram
inversions. Expensive, and some steps must run on a host with DRMS access.

| Script | What it does |
|---|---|
| `Build_flowmaps_and_post_processing_HMIRDA05.py` | **HMI 5° tiles → `MAIN_FOLDER_fd05`, producing `hmi_rda_05_new_300` — the dataset the pipeline works best with.** Pulls `hmi.rdubinserD_fd05` from JSOC via `drms`, so with JSOC access you can build it from the ground up rather than sourcing it from someone. Five stages; see [data.md](data.md#building-the-hmi-5-maps-from-scratch-recommended). Stage 1 is long but restartable. |
| `Build_flowmaps_and_post_processing_HMIRDA15.py` | HMI 15° tiles → `MAIN_FOLDER_fd15`. Needs `show_info` (NetDRMS) on the `helio` host. |
| `Build_flowmaps_and_post_processing_GONGRDA15.py` | GONG 15° tiles → `GONG_MAPS_FOLDER`. Its module docstring explains how to fetch the raw tarballs from gong.nso.edu. |

## 2. Extracting eigenfunctions

| Script | What it does |
|---|---|
| `eigenfunction_for_others.py` | **Start here.** Self-contained worked example: pick a dataset, `m`, component and central frequency; SVD-extract one eigenfunction; write an `.npz` to `OTHERS_DIR`. The parameter block is marked `==> parameters <==`. |
| `eigenfunction_extraction_v0.py` | The production extraction loop over many modes → `SFF_DIR`. |
| `eigenfunction_extraction_asymm.py` | ⚠️ Self-labelled `### NO SYMMETRY, DO NOT USE` at the top of the file. Kept for reference; do not build on it. |
| `Eigenfunction_smoothing.py` | Legendre-projects and smooths the raw eigenfunctions in `SFF_DIR` → the `k_<m>.npz` files in `EF_DIR` that most plotting scripts read. |
| `Eigenfunction_smoothing_smoothtest.py` | ⚠️ Variant of the above exploring the `l_cutoff` choice. |

## 3. Reynolds stress

| Script | What it does |
|---|---|
| `Direct_RS_calculation_and_plot.py` | Reynolds stress computed directly from the flow maps rather than from the fitted modes. |
| `Direct_RS_calculation_and_plot_2DFFT.py` | ⚠️ `_2DFFT` variant. Produces `figc1`, `figc2`, `fig12`. |
| `Direct_RS_calculation_and_plot_overlapm1.py` | ⚠️ `_overlapm1` variant. Produces `reynold_stress_1Dfft_m1.pdf`. |
| `Direct_vorticity_div_2DFFT.py` | Vorticity and divergence power spectra → `vort_m1-14_2D.pdf`, `div_m1-14_2D.pdf`, `vort_1Dpower.pdf`. |
| `Compare_RS_modelobs_discussion.py` | Overlays observed Reynolds stress against Mukhopadhyay's eigenmode models. |
| `modepower_vs_Br.py` | Mode power and SVD Reynolds stress against the radial magnetic field. |

## 4. Torsional oscillations / zonal flows

⚠️ Five variants of the same analysis. All read `EF_DIR`; the `_32` pair also
reads raw flow maps for `hmi_rda_05_new_300`.

| Script | Output |
|---|---|
| `torsional_oscillations.py` | the original, longest version |
| `torsional_oscillations_streamlined.py` | `zonalFlows_vs_RS.pdf` |
| `torsional_oscillations_streamlined_GH.py` | `zonalFlows_vs_RS_GH.pdf/.png` |
| `torsional_oscillations_streamlined_32.py` | `RS_derivative_42.pdf`, `RS_MCZF.pdf`, `RS_latcuts.pdf`, `RS_timecuts.pdf`, `fig10/11`, `Q_MZ.pdf`, `dMZ_dRSALL.pdf` |
| `torsional_oscillations_streamlined_32_filt.py` | `RS_derivative_22_filt.pdf`, `zonalFlows_vs_RS_GH32_filt.pdf` |

## 5. Figures and analysis

| Script | Output |
|---|---|
| `Plots_data.py` | `fig1`, `figb1`, `data_vorticity` — the data-overview figures |
| `Plot_from_stored_efs.py` | `EFs_k*`, `fig7`, `fig8`, `fig9` — eigenfunction galleries from `EF_DIR` |
| `Plot_m1238_ef.py` | `ef_m1238.pdf`, `efdiv_m1238.pdf`, `ef_m123x2.pdf` |
| `Plot_ef_intro.py` | `ef_intro.pdf` |
| `Plot_m3_powervst.py` | `powervsm`, `powervslat`, `m3_powervst_o`, `singular_values.png` |
| `Plot_DR.py` | `DR_hmi.v_sht_2drls.pdf`, `Thesis_DR*.png`, `Thesis_SI_regions.png` |
| `Plot_gamma_obstheory_discussion.py` | `gamma_m.pdf` — observed vs theoretical linewidths |
| `compare_mode_params.py` | `fig2.pdf`, `mode_crossing_m3.pdf` |
| `m3_LinearModel_Sup.py` | supplementary m=3 linear-model figures from the theory grids |
| `m4_LLanalysis.py` | m=4 low-latitude analysis |
| `powerSpectra_LonMeanRemoved.py` | power spectra with the longitudinal mean removed |
| `Plot_ef_intro.py`, `Plot_night-of-science_streamplots.py` | outreach/talk figures (orthographic streamplots) |
| `Plots_Berlin2025.py` | conference-talk figures. **The only script that still hard-codes its output path** (`/scratch/seismo/mandowara/2025_Berlin`), deliberately — it is a one-off and not worth a config entry. |
| `test_fitwithMCerrors.py` | Despite the name this is **not** a unit test — it is a scratch script exercising the Monte-Carlo error estimation on real spectra. The real tests are in [`tests/`](../tests). |

---

## Known rough edges

Honest notes so you do not lose time on them:

- `Direct_vorticity_div_2DFFT.py` references undefined names `nta` / `ntq`
  (lines 165–170), and `m3_LinearModel_Sup.py` references an undefined `f_diff`
  (line 260). These predate the cleanup and mean those specific cells cannot run
  as written — they presumably relied on state from an interactive session.
- `sinusoid` / `sinusoid_resid` are still duplicated between the two
  `Build_flowmaps_*_HMIRDA{05,15}.py` scripts. They close over a script-level
  global (`nu_1y`), so hoisting them into the package would change their
  signature and both call sites; not worth the risk for two rarely-run scripts.
- `torsional_oscillations_streamlined_32.py` has an explicit
  `rs_full_sm1 = np.nan_to_num(rs_full_sm1)` after its `gaussian_filter_nan`
  call. That preserves behaviour that used to happen implicitly, when the helper
  still mutated its input. Remove it only if you want those NaNs excluded from
  panel (e) and the active/quiet means — which will change those numbers.
