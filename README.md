# Anonymized Computational Pipeline Repository

Anonymized analysis, model-fitting, parameter-recovery, and figure-generation code accompanying *Behavioral Bode Plots: Passive Low-Pass Filtering and Decision-Noise Artifacts in Reward Learning* (double-blind peer review copy).

## Verified Software Environment
- Python `3.12.16`
- Core packages: `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `matplotlib==3.11.2`, `pyarrow==26.0.1`, `pillow==13.0.0`
- Auxiliary runtime and archive packages: `numba==0.68.1`, `h5py==3.16.0`, `requests==2.34.2`, `ONE-api==3.6.2`

## Public Data Sources
1. **IBL Sensory-Prior Mice (`N = 50`):** `https://data.internationalbrainlab.org`
2. **Sabatini-Lab Two-Armed Bandit Mice (`N = 49`, DANDI 001767):** `https://dandiarchive.org/dandiset/001767`
3. **Janelia Sparse-Baited Foraging Mice (`N = 15`):** `https://github.com/hanhou/Dynamic-Foraging`
4. **Allen Institute for Neural Dynamics (AIND) Bonsai Mice (`N = 65`):** `https://github.com/AllenNeuralDynamics/aind-dynamic-foraging-models`
5. **McCoy-Lawson Volatility-Noise Human Task (`N = 80`):** `https://osf.io/tjuxc/`
6. **Gagne Clinical & Dimensional Reversal Task (`N = 87` + `147`, plus `cb200`):** `https://osf.io/8mzuj/`

## Execution Order (`src/`)
1. `src/01_fetch_ibl_data.py` & `src/02_fetch_human_reversal_data.py`: Fetch and normalize public trial logs.
2. `src/03_fit_ibl_and_human_bode.py`: Fit IBL and McCoy-Lawson (`osf.io/tjuxc`) RC Bode models.
3. `src/04_fit_stationary_and_foraging.py`: Stationary human controls and Sabatini/Janelia foraging fits.
4. `src/05_fit_clinical_reversal_bode.py`: Gagne (`osf.io/8mzuj`) clinical and dimensional Bode fits.
5. `src/06_run_clinical_benchmarks_and_recovery.py`: `HGF-3L`, `MOS`, parameter recovery, and cross-talk checks.
6. `src/07_verify_human_free_beta.py`: Nested free-beta verification on the McCoy-Lawson task.
7. `src/08_fit_baiting_vs_sparsity.py`: Same-rig AIND Bonsai baiting-vs.-sparsity audits.
8. `src/09_run_halfwave_recovery_and_ppcs.py`: Half-wave diode fits, closed-loop recovery, and reversal PPCs.
9. `src/10_render_bode_figures.py` & `src/11_compute_cutoffs_and_composite_plates.py`: Render figures and cutoffs.

## Fitted Parameter & Simulation Tables (`fitted_tables/`)
- `01_ibl_tjuxc_fits.csv`, `02_ibl_tjuxc_bode_curves.csv`: IBL & McCoy-Lawson subject fits and Bode curves
- `03_human_stationary_fits.csv`, `04_mouse_foraging_fits.csv`, `05_mouse_bode_curves.csv`: Stationary & foraging fits
- `06_clinical_exp1_fits.csv`, `07_clinical_exp2_fits.csv`, `08_clinical_bode_curves.csv`: Gagne clinical/dimensional fits
- `09_clinical_exp1_benchmarks.csv`, `10_clinical_exp2_benchmarks.csv`: 5-model `Fixed-RC`/`Tunable`/`HGF-3L`/`MOS` benchmarks
- `11_human_free_beta_fits.csv`: 4-model free-beta factorial fits on McCoy-Lawson
- `12_baiting_vs_sparsity_fits.csv`, `13_halfwave_hanhou_fits.csv`: Two-port leak & half-wave foraging fits
- `14_reversal_ppc_curves.csv`: Empirical vs. simulated post-reversal PPC trajectories
- `15_recovery_simulations.csv`, `16_crosstalk_simulations.csv`: Synthetic recovery & shared-vs.-free-beta stress tests
