# Development scripts (`devel/`)

`devel/` holds scratch and exploratory work. Most of it is untracked; the
tracked scripts are listed below. Nothing here is part of the paper workflow
([paper_figures.md](paper_figures.md)), and there are no guarantees: several
scripts write to **hard-coded paths** under `/scratch/seismo/mandowara/`
instead of using [`config.py`](../src/inertial_mode/config.py), and one is
abandoned. Files starting with `_` are scratch and are deliberately not
versioned (see `.gitignore`).

| Script | What it does | Status |
|---|---|---|
| [`Br_pipeline.py`](../devel/Br_pipeline.py) | Downloads HMI synoptic radial magnetic field maps (`hmi.b_synoptic`, `Br`) to `dwn/data` | needs NetDRMS (`module load … NetDRMS`) and the `gosip_swan` package from `/home/gosip` |
| [`Direct_reynold_stress_calculation.py`](../devel/Direct_reynold_stress_calculation.py) | Earlier version of the direct Reynolds-stress calculation in the `Direct_RS_*` scripts | hard-coded output path |
| [`Direct_reynold_stress_calculation_1DFT.py`](../devel/Direct_reynold_stress_calculation_1DFT.py) | Same, with a 1D Fourier transform in time (`fft_omega`) | |
| [`Test_direct_rs_calculation.py`](../devel/Test_direct_rs_calculation.py) | Checks of the direct Reynolds-stress calculation, including synthetic data | |
| [`Test_amplitude_correction.py`](../devel/Test_amplitude_correction.py) | Checks of the amplitude correction in `calculate_fft_custom_window` | |
| [`change_of_frame.py`](../devel/change_of_frame.py) | Compares Stonyhurst and Carrington frames (`find_amplitude_correction`) | |
| [`RS_supergranulation.py`](../devel/RS_supergranulation.py) | Reynolds stress from supergranulation (LCT) | |
| [`m3_analysis_July25.py`](../devel/m3_analysis_July25.py) | m = 3 mode analysis against the sunspot number | reads the sunspot file from a hard-coded path |
| [`vorticity_sph_l_notequal_m.py`](../devel/vorticity_sph_l_notequal_m.py) | Vorticity analysis for Hanasoge (2025): Fourier transform of spherical-harmonic coefficients with l ≠ m. No thermal Rossby modes found | |
| [`mode_movie.py`](../devel/mode_movie.py) | Orthographic streamline frames of a mode, for a movie | hard-coded output path |
| [`SDO_plots_m1harmonics.py`](../devel/SDO_plots_m1harmonics.py) | Figures for the 2025 SDO meeting, m = 1 harmonics | hard-coded output paths; some cells use undefined names (`lat_val`, `v3s`) |
| [`Plots_WAVES_and_S3.py`](../devel/Plots_WAVES_and_S3.py) | Figures for the 2024 WAVES and S3 talks | **deprecated, abandoned** — kept for reference only; it does not run (imports from old `base.`/`proj.` packages, outdated `read_flowmaps` call) |
| [`depth_gong.py`](../devel/depth_gong.py) | Depth dependence of an m = 15 mode in `gong_rda_15_new` | |

To promote a script to [`scripts/`](scripts.md), make it read its paths from
`config.py` and add it to [scripts.md](scripts.md).
