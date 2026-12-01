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
| [`br_butterfly_diagram.py`](../devel/br_butterfly_diagram.py) | Downloads HMI synoptic radial magnetic field maps (`hmi.b_synoptic`, `Br`) to `dwn/data`, reduces them to Br(time, latitude) and plots the butterfly diagram → `Br.fits`, `Br_reduced.fits`, `Br_map.pdf` | needs NetDRMS (`module load … NetDRMS`) and the `gosip_swan` package from `/home/gosip` |
| [`reynolds_stress_direct_prototype.py`](../devel/reynolds_stress_direct_prototype.py) | Earlier version of the direct Reynolds-stress calculation in `scripts/paper/reynolds_stress_direct_fourier.py` and `scripts/others/reynolds_stress_direct_fourier_1d*.py` | hard-coded output path |
| [`reynolds_stress_direct_prototype_1d.py`](../devel/reynolds_stress_direct_prototype_1d.py) | Same, with a 1D Fourier transform in time (`fft_omega`) | |
| [`reference_frame_comparison.py`](../devel/reference_frame_comparison.py) | Compares Stonyhurst and Carrington frames (`find_amplitude_correction`) | |
| [`reynolds_stress_supergranulation.py`](../devel/reynolds_stress_supergranulation.py) | Reynolds stress from supergranulation (LCT) | |
| [`m3_vs_sunspot_number.py`](../devel/m3_vs_sunspot_number.py) | m = 3 mode analysis against the sunspot number | reads the sunspot file from a hard-coded path |
| [`vorticity_harmonics_l_neq_m.py`](../devel/vorticity_harmonics_l_neq_m.py) | Vorticity analysis for Hanasoge (2025): Fourier transform of spherical-harmonic coefficients with l ≠ m. No thermal Rossby modes found | |
| [`mode_movie_frames.py`](../devel/mode_movie_frames.py) | Orthographic streamline frames of a mode, for a movie | hard-coded output path |
| [`talk_2025_sdo_m1_harmonics.py`](../devel/talk_2025_sdo_m1_harmonics.py) | Figures for the 2025 SDO meeting, m = 1 harmonics | hard-coded output paths; some cells use undefined names (`lat_val`, `v3s`) |
| [`talk_2024_waves_s3_deprecated.py`](../devel/talk_2024_waves_s3_deprecated.py) | Figures for the 2024 WAVES and S3 talks | **deprecated, abandoned** — kept for reference only; it does not run (imports from old `base.`/`proj.` packages, outdated `read_flowmaps` call) |
| [`gong_m15_depth_dependence.py`](../devel/gong_m15_depth_dependence.py) | Depth dependence of an m = 15 mode in `gong_rda_15_new` | |

To promote a script to [`scripts/`](scripts.md), make it read its paths from
`config.py` and add it to [scripts.md](scripts.md).
