# charts-mvdr

General-purpose pipeline for spatial RFI mitigation (MVDR beamforming) and
calibration on CHARTS (Canadian–Chilean Array for Radio Transient Studies)
data, validated on simulations at two levels of fidelity.

> **Status:** work in progress. Methods are validated first on simulated data
> with known ground truth, then applied to real observations.

## Scope

- Spatial RFI mitigation with an MVDR (Capon) beamformer, following the
  two-stage architecture of Argyriou & Andrew (2025).
- Point-source gain calibration (rank-1 WALS) via `charts_utils.cal.solve_gain`,
  as described in the CHARTS point-source calibration memo.
- Diagnostic and visualization tools for Kotekan GPU correlation dumps and
  baseband frames.
- Two simulation tiers (see below). Every analysis script consumes a covariance
  cube `R[freq, ant, ant]`, regardless of whether it comes from a real
  observation, a CPU simulation or the Kotekan GPU correlator.

## Simulation tiers

| Tier | Runs on | Pipeline | Purpose |
|------|---------|----------|---------|
| **CPU (light)** | login / `debugjob` | Analytic covariance `R = sum_k p_k a_k a_k^H + N`, or voltage-level simulation (complex Gaussian sources, optional 4-bit quantization) followed by a NumPy reference correlator | Unit tests of the beamformer, finite-sample effects, diagonal loading, saturation studies |
| **Kotekan (full)** | GPU nodes | `test_charts/charts_sim.py` (baseband generator) → Kotekan replay → GPU tensor-core correlator | End-to-end validation in the production data format |

The NumPy reference correlator is also used to cross-check Kotekan output:
both compute integer sums, so they must agree exactly. This pins down the
baseline indexing and conjugation conventions.

## Dependencies

### charts-utils (required)

[`charts-utils`](https://github.com/charts-experiment/charts-utils) is
**not** included here. Install it in editable mode:

```bash
git clone https://github.com/charts-experiment/charts-utils.git
cd charts-utils
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Works with `charts-utils` `4ab71ed` (2026-10-19) and `cf567b1` (2026-11-09, gains format 2):
see *Conventions* for the two generations of cubes and gains files.
`charts_constants` is resolved from site-packages (pip install from GitHub).

### Kotekan (optional, full tier)

```bash
git clone -b kotekan_charts https://github.com/charts-experiment/kotekan.git $SCRATCH/kotekan
source $SCRATCH/charts-utils/.venv/bin/activate
pip install -r $SCRATCH/kotekan/test_charts/requirements.txt
```

Generating baseband needs only Python. Correlating requires a compiled Kotekan
binary, built on a GPU node with `jobs/build_kotekan.sh` (see Usage). On
Trillium the build removes `/usr/lib64` from the RPATH of the binaries: CMake
puts it first, which loads the OS glibc instead of the StdEnv/2023 one and the
binary fails with `GLIBC_2.35 not found`.

Reference commit: `kotekan_charts` at `d88295e4` (Release build). With it the
GPU correlator reproduces `np_correlator` exactly on a 99-frame simulated window.

## Installation

Install this repository as an editable package in the same environment as
`charts-utils`. Run this on a login node: the build step needs internet access.

```bash
source $SCRATCH/charts-utils/.venv/bin/activate
cd $SCRATCH/charts-mvdr
pip install -e .
```

The package is then importable from any directory as `charts_mvdr`. The test suite also needs
`pip install -e ".[test]"`; tests that need `charts-utils`, `charts_constants` or `fitburst` are
skipped without them.

## Environment

Developed and tested on Trillium (Digital Research Alliance of Canada / SciNet).
On other systems, replace `debugjob` / `sbatch` with the local scheduler.

- Light tests and CPU-tier work on login nodes; heavier runs via `debugjob`.
- Kotekan is built and run on GPU nodes (submit from `trig-login01`).
- Compute nodes have no internet access: install packages from a login node.
- Data live under `$SCRATCH` and are **not** tracked in this repository.
- **Always set `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS`** (e.g. 4). Without
  them NumPy starts one BLAS thread per core (192 on a Trillium node) for every
  small matrix operation, which makes the scripts orders of magnitude slower.

## Repository layout

```
pyproject.toml
charts_mvdr/                    # importable package (pip install -e .)
  data_io.py                    # baseband frames, window metadata, events, frame selection, correlation dumps
  np_correlator.py              # NumPy (CPU) reference correlator
  beamforming.py                # steering vectors, DFT/MVDR weights, beam response, grating lobes, (l, m) grid
  checks.py                     # pre-flight checks of MVDR assumptions
  quantization.py               # 4-bit saturation model (Bussgang gain, input sigma)
  ghosts.py                     # intermodulation ghosts of 4-bit clipping: levels (Gaussian model), directions, beam hits
  transients.py                 # dispersion delays, arrival times, on-pulse masks
  fringes.py                    # coherence with a geometric fringe model: baseline fit, channel classification
  rfi_census.py                 # RFI census of autocorrelations: spectral peaks, occupancy, classes, fringe crossing
  tracking.py                   # stage rules with a moving look direction on real covariances; gain interpolation, sidecar
  real_io.py                    # cubes and gains files of both charts-utils generations, converted on load; shared --gains options
  cadence.py                    # stale MVDR weights: excess output power versus weight age, per band
  stage_reference.py            # NumPy reference of the Kotekan MVDR stage (blind local covariance window, gains)
  klt_reference.py              # NumPy reference of the Kotekan KLT slow path (protected subspace, hard nulls) and the tracker's KLT weights
  baseband.py                   # raw Kotekan baseband dumps: frame headers, short covariances (gaps, dispersed start, windows)
  sim_cpu.py                    # CPU tier: analytic covariance, voltage simulation
scripts/
  00_check_assumptions.py       # runs all checks on a frame, summary per check
  01_inspect.py                 # dataset diagnostics (format, antennas, frames)
  02_snapshot_view.py           # per-source snapshot visualization (in progress)
  03_validate_mvdr.py           # SINR sweeps on CPU-tier data with ground truth
  04_compare_correlators.py     # Kotekan GPU correlator vs np_correlator
  05_mvdr_correlations.py       # DFT localization (refined) + MVDR on correlation dumps, power budget
  06_saturation_analysis.py     # 4-bit saturation per channel vs Bussgang prediction
  07_beam_response.py           # DFT vs MVDR beam response |w^H a(l, m)|^2 maps from correlation dumps
  08_transient_snr.py           # dispersed burst: S/N through DFT and MVDR (on, all, off-pulse covariances)
  09_beamform_waterfall.py      # voltage-domain DFT vs KL beamforming: waterfalls, per-channel and dedispersed S/N
  10_requantization_sweep.py    # CPU tier: per-channel gain before 4-bit requantization (flux gain, ghosts, S/N)
  11_fringe_coherence.py        # real frames: baseline fit per band and source/conjugate/stationary channel classes
  12_stage_reference.py         # reference of the Kotekan MVDR stage: beam power per frame/channel/beam, weights
  13_compare_kotekan_mvdr.py    # Kotekan chartsMVDRBeams output vs the reference on the same frames
  14_stage_transient_snr.py     # burst S/N in the stage beam power, paired windows (per channel, group, dedispersed)
  15_stage_waterfall.py         # Figs. 1-2 analogue from stage outputs: z(t, f) and dedispersed S/N, paired windows
  16_rfi_census.py              # real frames: reduced cube (extract) and RFI census crossed with fringe classes (census)
  17_real_nulling.py            # real covariances: DFT vs MVDR towards a tracked look direction, rejection and WNG per channel
  18_kotekan_real_mvdr.py       # chartsMVDRBeams on real correlation frames: window + configs (prepare), check against 17 (compare)
  19_fringe_recovery.py         # Sun fringe recovery in RFI bands after nulling (MVDR filter or whitened eigenmode projection); 2-D phase vs model; running window with held updates and noise-floor debiasing
  20_nulling_gains.py           # per-antenna power before/after eigenmode nulling (BURSTT-style) and the voltage-domain matrices M = P G^-1
  21_weight_cadence.py          # how often MVDR weights must be recomputed: excess power of stale weights per band and lag
  23_baseband_covariances.py    # raw baseband dumps: is the recording continuous (check), covariances of 1 to 100 ms as cubes (blocks, mean)
  24_visibility_sign.py         # sign of the correlator products: two readers on one frame, fringe-rate sign on a Sun transit, synthetic run
jobs/
  validate_mvdr.sh              # Slurm: 03_validate_mvdr sweeps (CPU node)
  build_kotekan.sh              # Slurm: build Kotekan with CUDA (GPU node)
  correlate_kotekan.sh          # Slurm: Kotekan correlator on a window + comparison
  analyze_window.sh             # Slurm: 05 and 06 on a correlated window (runs from a text file)
  mvdr_kotekan.sh               # Slurm: correlator + chartsMVDRBeams on a window, comparison with 13
  tracker_gains_poc.sh          # Slurm: calibration test of cudaDirectBeamTracker with known gains
  tracker_against_numpy.sh      # Slurm: cudaDirectBeamTracker against NumPy beams, 17 option sets and the hot reload of gains
  kotekan_test_charts.sh        # Slurm: build and run Kotekan's test_charts suites (+ cal-solver workflow test)
  run_watched.sh                # no Slurm: one analysis beside a live Kotekan, stopped if that Kotekan loses packets
  build_kotekan_cpu.sh          # no Slurm: CPU-only Kotekan in its own worktree beside a live Kotekan, with the same watch
  watch_functions.sh            # packet counters of the live Kotekans of other users, and idle CPU threads (sourced by both)
tests/                          # pytest suite (no external data needed)
tools/
  export_md.py                  # export tracked source files as one Markdown bundle
  export_github_md.py           # export GitHub metadata (PRs, issues, commits)
  diagnose_astron_layout.py     # layout/convention diagnosis of correlator dumps
  make_grating_lobe_events.py   # events file with interferers near a grating lobe (+ MVDR prediction)
  make_frb_events.py            # events file with a dispersed FRB + RFI (capture and off-pulse windows, frame estimate vs window)
  compare_paired.py             # paired windows (with / without RFI): S/N relative to the clean DFT by RFI group
  apply_test_gains.py           # known quarter-turn gains on a window + charts-utils gains file
  compare_tracker_beams.py      # complex scale and residual between two tracker runs
  tracker_against_numpy.py      # synthetic window with a known source, and tracker beams against an independent NumPy beamformer
  fig_beam_response.py          # composite beam-response figure (maps; null depth and WNG vs distance to a grating lobe, ideal model)
  fig_real_nulling.py           # real-data nulling figure: MVDR/DFT ratio and WNG per channel, several runs overlaid
  fig_beam_power.py             # beam power without (DFT) and with (MVDR) nulling from a 17_real_nulling output
  fig_phase2d_nulling.py        # visibility phase vs time and frequency for antenna pairs, before/after nulling selected bands
  kotekan_gains.py              # full-width gains file (one column per correlator input, NaN unsolved) from a calibration solution
legacy/                         # early exploratory scripts, kept for reference
```

## Roadmap

Array status (October 2026): four antennas on site (logical 0, 5, 32, 37, one east-west
row) plus a CHORD feed on input 40; the correlator is configured for 64 inputs.
CHARTS-64 is expected from mid-November to December 2026, the full array (256 inputs)
in 2027.

Next:

- `charts_mvdr/sensitivity.py`, `scripts/18_sun_sefd.py`: SEFD of the elements from the
  Sun (correlation coefficient of long baselines, autocorrelations over the transit).
- `scripts/19_source_sensitivity.py`: radiometer sensitivity, pulsar and FRB thresholds
  versus number of antennas.
- Joint fit of antenna positions (one position per antenna instead of one baseline per
  pair), for the CHARTS-64 layout.
- Configuration of the Kotekan MVDR stage from run metadata (element order, positions,
  steering sign) and a first run on real correlator frames.
- Synthetic FRB injection into real data.

## Usage

```bash
source $SCRATCH/charts-utils/.venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $SCRATCH/charts-mvdr

python -m pytest -q tests/                                         # unit tests
python scripts/00_check_assumptions.py <frame.bin>                 # MVDR pre-flight checks
python scripts/00_check_assumptions.py <frame.bin> --multi-frame    # + #9 stationarity over the window
python scripts/00_check_assumptions.py <frame.bin> --look L M --on T0 T1 --off T0 T1   # + #10
python scripts/00_check_assumptions.py <frame.bin> --look L M --multi-frame          # + #11 on the window mean
python scripts/01_inspect.py --input <data_dir> --pattern "corr_*_0000000.bin" --summary
sbatch jobs/validate_mvdr.sh                                       # SINR sweeps
```

Full tier (Kotekan):

```bash
# Generate a baseband window (CPU, from a Kotekan worktree)
python test_charts/charts_sim.py generate --duration-s 5 --antennas 64 --num-freq 336 \
    --profile day --start-time 2026-03-20T15:00:00 --scratch-dir $SCRATCH/data/sim_test/<name>

# Scenario with interferers at increasing offsets from a grating lobe of the look
# direction (one channel each); pass the file to the generator with --events-json
python tools/make_grating_lobe_events.py --look L M --spacing DX DY --lobe P Q \
    --channels <ch ...> --offsets <offset ...> --amp 4 --out <events.json>

# Paired windows (same seed and schedule, RFI amplitude 0 in one): run 09 (or 08) on
# both, then compare per RFI group; exits with status 2 if the windows are not paired
python tools/compare_paired.py --rfi <rfi_out> --clean <clean_out> --window-dir <rfi_window_dir> \
    [--group NAME=id1,id2 ...] [--csv paired.csv]

# Composite beam-response figure from 07 outputs (normal case, grating-lobe case, sweep)
python tools/fig_beam_response.py --normal <normal_out>/beam_response.npz:<ch> \
    --grating <grating_out>/beam_response.npz:<ch> --events <grating_events.json> --out <fig.png>

# Per-channel digital gain before the 4-bit requantization (CPU tier, ~2 min):
# flux-scale gain, k = -3 ghost level and S/N of a beam with and without the ghost,
# Gaussian vs tone emitter, as a function of G sigma_in
python scripts/10_requantization_sweep.py --out <out_dir>

# Real GPU correlation frames: coherence with the Sun's fringe model (no gain calibration needed).
# Baseline vector fitted per band vs the layout, its negative (conjugated data) and zero
# (stationary signal); per-channel classes saved to <out_dir>/fringe_coherence.npz
python scripts/11_fringe_coherence.py --input <frame_dir> --antennas <a,b,c> --positions <positions.npy> \
    --time-start <ISO UTC> --time-stop <ISO UTC> --out <out_dir> [--bands 300-410 431-501.6] [--exclude 360-381.5]

# RFI census (Fig. 3 complement): reduced cube where the frames live (light I/O, every n-th frame),
# then the census anywhere; classes persistent / intermittent / variable crossed with the fringe classes
python scripts/16_rfi_census.py extract --input <frame_dir> --antennas <a,b,c> --stride 4 --out <vis.npz>
python scripts/16_rfi_census.py census --vis <vis.npz> --fringe <fringe_coherence.npz> --out <out_dir> \
    [--gains <final_coeffs_adc0.npy> --gains-map 0:0,5:5]
# --gains: F-engine digital gains (8192 FFT bins, one run per FDM chain; chains 1-3 are lower
# sideband and are reversed to increasing sky frequency; runs are mapped to chains with the
# start bins of charts_constants.CHAIN_BANDS); the census runs on A / g^2.

# Nulling test on real covariances (stage rules, look direction tracked frame by frame)
python scripts/17_real_nulling.py --vis <vis.npz> --gains <gains_sun_*.npz> \
    --positions <positions.npy> --look sun --interp-gains --rfi <MHz ranges> --clean <MHz ranges> --out <out_dir> \
    [--sign -1 --loading-ref min --loading 0.1]
# --gains: the charts-utils gain file (.npz); a bare .npy needs --gain-antennas <a,b,c> and
# --gains-format 1|2 (see Conventions). The same options in 19, 20, fig_phase2d_nulling.py and
# kotekan_gains.py. Real frames need --sign -1. Gains outside the solved range keep the fitted
# delay (--gain-edge linear, default). With few antennas use
# --loading-ref min: interference lifts the median eigenvalue and MVDR collapses to DFT.
# A channel with a singular covariance (e.g. an input of only zeros) gets no weights (NaN).
python tools/fig_real_nulling.py "<label>=<run_a>/real_nulling.npz" "<label>=<run_b>/real_nulling.npz" \
    --rfi <MHz ranges> --clean <MHz ranges> --out <figure.png>

# Reference of the Kotekan MVDR stage on a correlated window: covariance from frames
# guard < |k - t| <= half-window around each frame, DFT and MVDR (loading 10 x noise floor)
# beam power per frame, channel and beam, weights at each update (npz)
python scripts/12_stage_reference.py --corr-dir <corr_dir> --window-dir <window_dir> \
    --beams <l1> <m1> [<l2> <m2> ...] --out <out.npz> [--half-window 10 --guard 1 --gains <gains.npy>]

# Kotekan MVDR stage on a window and comparison with the reference (GPU, from trig-login01);
# outputs in $SCRATCH/data/kotekan_mvdr/<label>_<jobid>/{corr,mvdr}, verdict in comparison.txt.
# Gains options of the stage, passed to both: GAINS, CONJUGATE_GAINS=true (format-1 file, e.g.
# tools/apply_test_gains.py), GAIN_ANTENNAS=<a,b,...> (narrower file), INTERPOLATE_GAINS=true;
# LOADING_REF=min. 12 and 13 take the same options (--conjugate-gains, --gain-antennas,
# --gains-first-channel, --interpolate-gains, --loading-ref min).
sbatch --export=ALL,KOTEKAN_SRC=<kotekan_worktree>,WINDOW_DIR=<window_dir>,BEAMS="<l1> <m1> ...",LABEL=<label> \
    jobs/mvdr_kotekan.sh

# Kotekan MVDR stage on real correlation frames (CPU-only build is enough), checked against
# 17_real_nulling.py on the same frames. prepare takes a full-width gains file (one column
# per correlator input) and sets conjugate_gains from its format (sidecar or --gains-format).
python tools/kotekan_gains.py --gains <gains_sun_*.npz> \
    --run-metadata <run_dir>/run_metadata_<id>.json --interp-gains --out <gains_full.npy>
python scripts/18_kotekan_real_mvdr.py prepare --input <run_dir> --first <frame> --count <n> \
    --gains <gains_full.npy> --positions <positions.npy> --beams <l,m> [<l,m> ...] \
    --loading 0.1 --loading-ref noise --out <out_dir>
# run the printed Kotekan command per block from the Kotekan source tree, then:
python scripts/16_rfi_census.py extract --input <out_dir>/window --antennas <a,b,c> --stride 1 \
    --out <out_dir>/vis_window.npz
python scripts/17_real_nulling.py --vis <out_dir>/vis_window.npz --gains <gains_sun_*.npz> \
    --interp-gains --positions <positions.npy> --look <l,m> --sign auto \
    --clean <MHz ranges> --half-window 40 --loading 0.1 --out <out_dir>/nulling
python scripts/18_kotekan_real_mvdr.py compare --prepared <out_dir> --nulling <out_dir>/nulling --beam 0

# Does the sky come back after nulling? Fringes of the Sun in an RFI band, against the model
# filtered the same way (2-D phase figure by default); per-antenna power and voltage matrices.
python scripts/19_fringe_recovery.py --vis <cube.npz> --gains <gains_sun_*.npz> \
    --positions <positions.npy> --filter mvdr --bands <rfi MHz> <clean MHz> --examples <MHz> --out <prefix>
# Running-window filter updated every N frames (as an online system); the projected noise
# floor is subtracted (a time-varying filter otherwise biases the correlation low).
python scripts/19_fringe_recovery.py --vis <cube.npz> --gains <gains_sun_*.npz> --positions <positions.npy> \
    --filter project --k auto --window 3 --update-every 6 --bands <rfi MHz> <clean MHz> --only-bands --out <prefix>
python scripts/20_nulling_gains.py --vis <cube.npz> --gains <gains_sun_*.npz> \
    --auto 2 --rfi <MHz ranges> --out <prefix>
python tools/fig_phase2d_nulling.py --vis <cube.npz> --gains <gains_sun_*.npz> \
    --pairs <a,b> --zoom <MHz> --null-bands <MHz> --demean --out <png>

# How often must MVDR weights be recomputed? Weights trained on --n-avg frames, applied k
# frames later, against fresh weights (same constraint): excess output power per band and lag,
# for a fixed look direction. Extract the cube with --stride 1 so lags start at one frame.
python scripts/21_weight_cadence.py --vis <cube.npz> --gains <gains_sun_*.npz> \
    --bands <MHz ranges> --out <prefix>

# Raw baseband dump: is it one recording? Then covariances shorter than an integration, as cubes for the
# scripts above. charts_utils RawBasebandReader gives the voltages, only of continuous dumps; this also
# takes gaps, a dispersed start and separate windows.
python scripts/23_baseband_covariances.py check <dump_dir> [--period-ms <ms>]
python scripts/23_baseband_covariances.py blocks --dump <dump_dir> --channels <lo-hi:number,...> --out <prefix> \
    [--antennas <a,b,c> --dense-ms 1 --dense-s 12 --sparse-ms 10 --sparse-every 0.5]

# Figures from the Kotekan stage: beam response of the applied weights (07 --stage-npz, then
# tools/fig_beam_response.py) and waterfalls of a paired FRB window (15)
python scripts/07_beam_response.py --corr-dir <run>/corr --window-dir <window_dir> --channels <ch...> \
    --look <l> <m> --stage-npz <run>/stage_output.npz --out <out_dir>
python scripts/15_stage_waterfall.py --rfi <run_rfi>/stage_output.npz --clean <run_clean>/stage_output.npz \
    --window-dir <window_dir> --out <out_dir>

# Beams of Kotekan's Direct Beam Tracker against an independent NumPy beamformer (GPU): signs, gains, SEFD
# weights, both kernels and the hot reload. Exit code 1 if a case is not as expected
sbatch --export=ALL,KOTEKAN_SRC=<kotekan_worktree>,LABEL=<label> jobs/tracker_against_numpy.sh

# Build Kotekan and correlate a window (GPU, from trig-login01)
sbatch --export=ALL,KOTEKAN_SRC=<kotekan_worktree> jobs/build_kotekan.sh
sbatch --export=ALL,KOTEKAN_SRC=<kotekan_worktree>,WINDOW_DIR=<window_dir> jobs/correlate_kotekan.sh

# Kotekan's test_charts suites (GPU; own build directory build-tests, Debug: asserts on) and,
# once build_kotekan.sh has built the binary, the calibration-solver workflow test
sbatch --export=ALL,KOTEKAN_SRC=<kotekan_worktree> jobs/kotekan_test_charts.sh
sbatch --dependency=afterok:<build_job> --export=ALL,KOTEKAN_SRC=<kotekan_worktree>,CAL_SOLVER=true \
    jobs/kotekan_test_charts.sh

# On a machine where another user runs a live Kotekan: work on idle CPU threads, and stop if it loses packets.
# The memory has no limit here: look at free -h first
bash jobs/run_watched.sh <log> python scripts/16_rfi_census.py extract --input <run_dir> --antennas <a,b,c> --out <vis.npz>
nohup bash jobs/build_kotekan_cpu.sh <kotekan_clone> <commit> > <log> 2>&1 &

# MVDR and saturation analysis of the correlated window (CPU; run list in a text file)
sbatch --export=ALL,WINDOW_DIR=<window_dir>,CORR_DIR=<dump_dir>,OUT_DIR=<out_dir>,LOOK="L M",RUNS_FILE=<runs.txt> \
    jobs/analyze_window.sh
# Interferers near a grating lobe: look-source power from the clean channels
#   (add EXTRA_05="--p-look-ref clean" to the --export list)
```

Dataset paths are always passed as command-line arguments; no path is
hard-coded in the scripts.

Library usage:

```python
from charts_mvdr.data_io import read_baseband_frame, read_astron_correlation
from charts_mvdr.np_correlator import correlate

V = read_baseband_frame(path, num_freq=336, num_ant=64)       # (time, freq, antenna)
R = correlate(V, normalize=True)                               # (freq, antenna, antenna)
Rk = read_astron_correlation(corr_path, num_freq=336, num_ant=64)  # same convention, sums
```

## Data formats

**Baseband frames** (`<window>_%07d.bin`, simulated windows): one `uint32` prefix
followed by `samples × freq × antennas` bytes, each byte a 4-bit complex sample of the
voltage `v` (real in the low nibble, imaginary in the high nibble, two's complement),
values in [-7, +7]. The F-engine packs its own sample with the real part in the high
nibble, and that sample is `conj(v)`. Kotekan's correlator reads every byte real-high, so
it sees `i conj(v)` in a simulated window and `conj(v)` in F-engine data: the same sky
gives the same products and beam directions, up to a common phase. Companion files:
`<window>_meta.h5` (frequencies, antenna positions) and `<window>_events.json`
(injected events).

**Correlation dumps** (Kotekan `cudaCorrelatorAstron` → `rawFileWrite`,
`corr_%07d.bin`): `uint32` metadata size, metadata, then `int32` (re, im) pairs
with shape `(freq, blocks, 2, 2, 2)`. Blocks of 2×2 elements cover the lower
block triangle in row-major order. Read with `data_io.read_astron_correlation`.

Raw data, intermediate products (`.npy`), Slurm logs and generated bundles are
excluded via `.gitignore`.

## Conventions

- Visibilities: `R_ij[f] = sum_t v_i[t, f] * conj(v_j[t, f])` (`np_correlator`).
- The Kotekan correlator stores the conjugate, `sum_t conj(v_i) v_j`;
  `read_astron_correlation` conjugates, so both sources share one convention.
  Verified with `04_compare_correlators.py`: exact agreement for data in
  [-7, +7].
- Samples equal to -8 (outside the F-engine range) are **not** correlated
  exactly: the kernel negates one operand in 4-bit arithmetic, so -(-8) wraps
  to -8 and the imaginary part of the affected cross-correlations is wrong
  (always by multiples of 16). Simulated data must be clipped to [-7, +7].
- Steering vector (simulations, Kotekan test generator): `a_n = exp(-j 2 pi f (l x_n + m y_n) / c)`.
- charts-utils readers take the stored Kotekan product as `V_ab = x_a conj(x_b)`, i.e.
  `x = conj(v)`: cubes read with charts-utils (16, 17, `tracking.run_tracking`) are the
  conjugate of `np_correlator` / `read_astron_correlation`. charts-utils models the phase
  of `V_ab` as `+2 pi f s.(r_a - r_b) / c`, which fits the real fringes, so such cubes
  need conjugated steering vectors (`sign = -1`, `--sign -1` in 17); the raw voltages
  follow the simulator sign. For a single east-west row this equals a sign error in x,
  so check the positions file first.
- Gains files of that generation follow `x_obs = g x`, so the voltage-domain gain is
  `conj(g)`. Code that works on such cubes uses `g` (`tracking.run_tracking`,
  17); code that works on Kotekan correlations uses the voltage-domain gain
  (`stage_reference.load_gains` and the Kotekan loader `chartsMvdr::load_gains_npy` read it
  from a version-2 file as stored, and conjugate a version-1 file with `conjugate=True` /
  `conjugate_gains: true`). On the 2026-10-27 Sun transit a beam `w^H V w` on a
  version-1 cube, i.e. the power of `sum_e w_e conj(x'_e)` with `x'` the sample the
  correlator decodes, was coherent only with measured ENU positions and `conj(g)` of a
  version-1 file: that checks a tracker that decodes the real part from the low nibble
  (`i conj(x')`). Since Kotekan `3ba8b81e1` the tracker decodes real-high by default, i.e.
  `x'` itself, which mirrors its beam and doubles the phases of format-2 gains (sign
  confirmed on real Sun transits, 2026-12-09/10; kotekan#66); kotekan#71 restores the
  real-low decode.
- Two generations of charts-utils products (`charts_mvdr/real_io.py`). Version 1 (up to
  `4ab71ed`): the two items above. Version 2 (gains `format_version` 2, `cf567b1`): the
  readers conjugate the stored product, `V_ab = v_a conj(v_b)` with the simulator sign,
  and gain files (`.npz`) hold the voltage gains. A version-2 cube or gains array is the
  conjugate of the version-1 one; dividing a cube by `g_a conj(g_b)` is valid within one
  version only. charts-mvdr works in version 1 internally and converts on load:
  `16 extract` stores `vis_convention` in the cube (cubes without it are version 1), a
  `.npz` gain file carries its version, and a bare `.npy` needs `--gains-format 1|2`
  (or `format_version` in its sidecar). So `--sign -1` holds for real cubes of both
  generations, and old and new files can be mixed. Kotekan gains files
  (`tools/kotekan_gains.py`) are version 2 by default (`--format 1` for consumers set to
  `conjugate_gains: true`); the sidecar records `format_version`.
- Antenna positions: logical antenna order, ENU metres. The design layout is the
  charts-utils default grid (`default_charts_antenna_positions`: eight antennas per
  east-west row, 0.6 m spacing, index increasing west then north; 4.2 m x 4.2 m for
  CHARTS-64). The four October 2026 antennas are not on it (one row at 0, 0.6, 3.6 and
  4.2 m west of antenna 0, fitted from the Sun), so real data use a measured
  `positions_*.npy` until the array follows the design.
- Voltages in ADC units (LSB).
- Baseband frame: 1536 samples × 10/3 µs = 5.12 ms. One simulated correlation
  dump per frame; the production correlator integrates 10.24 s.
- Frequency grid: 0.3 MHz channels starting at 300 MHz; each dump holds 336
  of the 672 channels.
- Array geometry is taken from `charts_constants` or from the dataset metadata;
  no layout is hard-coded in the scripts.

## References

- Argyriou & Andrew (2025), *ApJS*.
- Pollarolo & Cassanelli, CHARTS internal memo on point-source calibration.
- CHARTS Simulation Framework in Kotekan (internal presentation).

## Author

Octavio Rodríguez ([@octrodriguez](https://github.com/octrodriguez)) —
CHARTS team, AstroLab.