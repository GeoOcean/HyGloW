# HyWaves: the method

HyWaves turns an offshore wave hindcast into nearshore waves without running
a spectral wave model for every hour. The code is in
[bluemath_tk](https://github.com/GeoOcean/BlueMath_tk) (`waves/hywaves/`);
this folder holds the case template, the case checks and the command line.

## Physics in one page

**Goals.** The offshore sea enters the nearshore domain through a few points
on its open boundary, the *goals*, each with the sector of directions from
which waves can reach the coast. Each goal takes its waves from the nearest
node of an offshore hindcast (WHACS, ERA5, ...), as bulk sea state or as
spectral partitions (wind sea and swells).

**Training cases.** For every goal, a few hundred stationary runs of a
nearshore model (SnapWave or SWAN) force waves at that goal only, sampling its
sea states with a Latin hypercube: significant height Hs, peak period Tp,
direction, directional spreading and water level. Hs and Tp are sampled
independently, so the design also holds seas that do not occur (a 9 m sea at
4 s): samples steeper than `simulations.max_steepness` (Hs / L0, with the
deep-water wavelength L0 = g Tp² / 2π; 0.06 in the template, around which waves
break by whitecapping; a case raises it when its offshore record, calibrated
storms included, is steeper) are dropped, not resampled, so a goal keeps fewer
cases than sampled. The limit is a minimum period per height. Each run gives Hs, Tp, direction and
spreading at the output sites (isobaths, buoys, mesh areas), which are chosen
inside the model mesh and always wet.

**Metamodel.** Per goal, a maximum-dissimilarity selection (MDA) picks the
training cases; the fields at the sites are compressed with one PCA per
variable (direction as its two components), and a Gaussian process maps the
offshore sea state to the principal components. The rest of the cases check
it (holdout).

**Reconstruction by linear summation.** For each hour, every goal (and every
offshore partition) is predicted at the sites, turned into a directional
spectrum (JONSWAP in frequency, cos²ˢ in direction), and the spectra of all
goals are **added as energy**; the nearshore bulk parameters (or the full
spectrum) come from the sum. This works because wave energy propagates
linearly away from breaking and wind growth, and because both models spread
each goal's energy along the open boundary with weights that add up to one,
so the sum of single-goal runs equals a run with every goal forced.

**What the sum leaves out, and the options for it.**

- *Local wind.* The training runs have no wind (with wind, every goal's run
  would grow its own copy of the local sea), so the sum leaves out the sea the
  local wind grows over the domain. The dynamic runs can be forced with wind
  (ERA5) to show how much that is, or with no boundary waves to give the sea the
  wind alone grows. Not in the reconstruction yet; the way found (a wind-only
  term damped by the share of the sea already there), what was tried and the
  numbers are in [`WIND.md`](WIND.md).
- *Water level.* A metamodel input: constant, or a tide and surge series per
  goal.
- *Offshore bias.* The hindcast can be calibrated against satellite
  altimetry before reconstructing (notebook 07b). The partitions are first
  closed on the bulk: a hindcast can write fewer systems than its spectrum has
  (WHACS: the wind sea and the three largest swells), so each hour's partition
  Hs are scaled by sqrt(Hs² / Σ phs²), periods and directions kept. Then two
  steps. First, per goal, the level: each partition Hs is multiplied by a factor for its family
  (wind sea or swell) and the 22.5° sector of its own direction, and the bulk
  Hs follows the change in partition energy. Then, per goal on its own
  passes, the storm tail: one quantile map of the bulk Hs (a constant offset
  beyond the highest quantile that keeps 5 passes above it, at most p99.9),
  whose ratio map(Hs)/Hs multiplies the bulk and every
  partition, so the sea/swell shares of the first step are kept. The
  altimeter only sees bulk Hs: how the tail correction is shared among the
  partitions is a choice, not data; it matters little where storms are wind
  sea (Netherlands), more where storms can be swell. Deep buoys near the goals and SWOT KaRIn at each goal node,
  never used in the fit, are the independent checks.
- *Validation nearshore with SWOT* (notebook 10b). SWOT KaRIn measures Hs in
  2 km pixels up to ~2 km from the coast. The area is cut into fixed 2 km cells;
  each cell with output sites gets, per pass, the KaRIn pixels inside it
  (screened against the SWOT nadir altimeter of the same pass, which removes the
  quality-0 artefacts) and the reconstruction at its sites, per metamodel set.
  Where no buoy is, this is the check of the propagation.
- *Depth-induced breaking* (`metamodel.reconstruction.depth_cap`). Each goal
  breaks in its own training runs, so at every site Hs / h of one goal stays
  under a ceiling. The goals added as energy do not break together: in the
  biggest seas the sum goes above that ceiling at the shallow sites, where a
  run with every goal breaks. The reconstruction caps it: Hs at most
  *ceiling x h*, with h the mesh depth plus the water level of the hour (the
  mean of the goals, the one level of a dynamic run) and the ceiling the
  highest Hs / h at the site of the training cases of any goal whose Tp is in
  the band of the hour's Tp (2 s bands). The period matters because breaking
  dissipation goes as 1 / Tp: long waves reach a higher Hs / h, so the
  highest case of all sits above what a shorter storm reaches. The summed
  spectrum is scaled by the same energy factor, so Tp, direction and
  spreading are kept. It needs only the training cases (nothing fitted on
  the dynamic runs) and touches only the hours above the ceiling. At 5 m the
  training cases show a real ceiling; at 20 m Hs / h keeps growing with the
  offshore sea, so the cap barely acts there, as nothing breaks. The effect on
  2013: the Breaking page of the Netherlands dashboard. The ceiling is
  SnapWave's, not nature's: a fixed breaking threshold (`gamma` x h) and a
  dissipation that goes as 1 / T, so swell and wind sea differ only through
  the period. That is what the cap must reproduce (a run with every goal), so
  it comes from the training cases. Netherlands `09a_Breaking` checks it: a
  per-site ceiling fitted against the local steepness falls with the
  steepness almost everywhere and matches the Tp bands, so the bands stay.
- *Non-linear processes* (strong breaking, wave-current interaction, time lag
  across a large domain) are what the **dynamic runs** check: the model run
  hour by hour with every goal, wind and water level, against which the
  reconstruction is validated, and buoys are the final check.

## Plan: periods, direction and spreading (2026-12-04, not built)

Hs reconstructs well; tm01, direction and spreading less so. Per goal the
metamodel is not the cause (holdout errors sit in near-zero-Hs cases), and
the energy sum is exact for direction and spreading (they depend only on each
contribution's energy and first circular moment; Cartwright with
`s = 2/σ² − 1` reproduces the Kuik spread exactly). The losses are elsewhere,
found by rebuilding the spectra at the goals as `reconstruct` does and
comparing them with the hindcast's own bulk `t01`, `dir`, `spr` (no
propagation; Netherlands 2013, Samoa 2016):

1. **Spectral shape.** JONSWAP γ = 3.3 puts tm01 about +0.5 s high at the
   goals in both cases; γ = 1 is close to unbiased (only 1, 2 and 3.3
   tried). Samoa's spectral buoys show the same tm01 bias. Bulk mode cannot
   give tm01 (one JONSWAP for a mixed sea). Plan: γ as a `reconstruction`
   setting (rebuilds the stores, no re-fit).
2. **Partition closure.** Scaling the partitions up to the bulk (07b) gives
   the energy of the swells WHACS does not partition the directions of the
   ones it does: in Samoa the rebuilt sea is ~4° narrower than the bulk at
   the goals, the same as at Aunu'u, and worse the more energy is missing.
   Plan: a *residual partition* instead (bulk minus partitions in energy,
   first circular moment and m1, so period from `t01`, which 07a must then
   extract). At the Samoa goals it removes the spreading bias and halves the
   tm01 error; the mean direction stays poor in broad seas (spread > 50°),
   not yet explained. Cost: one more contribution per goal.
3. **Local sea (Netherlands).** At the buoys the reconstruction is rotated
   towards the NW (SW and NE seas lost), a quarter of the records come from
   the east (offshore wind, no goal can send it), spreading is too narrow and
   Tp too long; there the spectral reconstruction is worse than the bulk one
   and than the raw closest goal for direction and Tp. SW seas also run
   parallel to the diagonal boundary of goals 2-5, so only their westward
   half enters. The fix is the local-sea term of [`WIND.md`](WIND.md).
4. **09b referee for periods.** SnapWave without wind uses one period for the
   whole domain: the plain mean of the boundary Tp (`update_boundaries`,
   `wind /= 1`). So 09b Tp is not a local period, and the dynamic run refracts
   and breaks with that mean (matters on Samoa's ring boundary). Plan: drop Tp
   from 09b, or test a zero `u10` field (switches `wind = 1`, which keeps one
   period per node).
5. **Scores.** Unweighted direction and spreading errors are dominated by
   calm and broad seas, where the mean direction is ill-defined; add
   Hs-weighted (or Hs > 1 m) scores to 06, 09b and 10a so gains in the hours
   that matter show. Periods: validate on Rijkswaterstaat Tm02 (1980-2025)
   rather than 1/fp (our spectral grid stops at 0.5 Hz, Tm02 goes to 1 Hz).

Order: 1, 2, 5 and 4 are cheap; 3 is the largest gain in the Netherlands and
the most work.

## Plan: training sectors and small seas (2026-12-15, not built)

Two limits of the training design, found in the 2026 cases; both general.

1. **Out-of-sector seas** (Balearic, `Balearic/README.md`). The
   reconstruction drops a goal-hour whose offshore direction is outside the
   goal's `angles` (`valid_timesteps`: no training there). On a closed ring
   such seas still put energy in (spreading, along the boundary): the exact
   sum of every goal equals the dynamic run, the sum of the in-sector goals
   matches the GP sum, so the gap is the dropped goal-hours. SWAN lets part of
   the sea in up to ~30° past the sector edge and next to nothing beyond, so
   the drop is right far outside the sector and loses real energy just
   outside it. Plan: widen the training sectors by a margin (~30°) in 04.
2. **Small seas** (DeltaEbro, the deep Tarragona buoy, 2017). The metamodel
   predicts absolute Hs, and the training Hs is uniform between the bounds, so
   few cases are small seas. In deep water the energy ratio site / goal is
   nearly constant, but the predicted ratio grows as the offshore Hs falls
   (a few cm of absolute error on a 0.3 m sea): small seas come out too high,
   and where they dominate the record (a sheltered or calm coast) the
   reconstruction scores worse than the offshore node. The training cases
   themselves conserve energy, and the holdout hides it (its test cases share
   the uniform Hs). Plan: predict Hs / Hs at the goal (Tp, Dir, Spr
   absolute; a re-fit, no new runs), tested first on DeltaEbro against the
   current fit at Tarragona; or sample Hs log-uniformly (new runs, keeps the
   absolute-error floor). Score 06 per Hs band so the holdout shows it.

## Running it: resources and timings

Fitting and reconstructing are the heavy steps. Before each, one call looks
at the machine (cores, free memory, GPU) and **proposes** settings using at
most 75% of it; you read the proposal, change it if you want, and run with
it. Nothing is guessed silently, and no queue system is needed (SLURM is only
used for the SnapWave / SWAN runs).

```python
res = mm.fit_resources()                   # prints the machine, the fits to do, the proposal
mm.fit_all(resources=res)

res = mm.reconstruction_resources("2013", 550, metamodel="isobaths", spectral=True)
res.workers = 20                           # optional: leave cores to others
ds = mm.reconstruct("2013", 550, metamodel="isobaths", spectral=True, resources=res)
```

How the work is split:

- **Fit**: every (goal, metamodel set, MDA size) is an independent small
  fit, run as its own single-thread process, many at a time.
- **Reconstruction**: in calls of up to 12 months x all sites; the GP of
  every goal runs in its own process, then the spectra of all goals are
  summed per site and hour in worker processes. Results are cached per site
  and month (`tmp/reconstruct/`), so a request only computes what is missing.
  Details and open points: [`RECONSTRUCTION.md`](RECONSTRUCTION.md).

Timings, Netherlands (10 goals, 38 buoys), WHACS, MDA 550, with water level,
on one 48-core node (36 cores used, shared), nothing cached, October 2026:

| Task | Time | Peak memory |
| --- | --- | --- |
| 38 buoys, one year, bulk / spectral | 44 s / 84 s | 53 / 76 GiB |
| 38 buoys, 1979-2023, spectral, spectra saved | ~73 min, ~90 GB of spectra | 77 GiB |
| One buoy, 1980-2023, bulk | 14 min | 11 GiB |
| One buoy and year read back from the cache | 1 s | 1 GiB |

Samoa (16 goals), WHACS_cal, MDA 800, with water level, same node, nothing
cached, November 2026 (peak memory not measured):

| Task | Time |
| --- | --- |
| 1,434 isobath sites, one year, bulk / spectral | 11 min / 44 min |
| 512 polygon sites, one year, bulk / spectral | 3.5 min / 12 min |
| 384 fits (16 goals x 3 sets x 8 MDA sizes, 1000 epochs), 36 processes | 3 h |

Okinawa (14 goals), WHACS_cal, MDA 800, with water level, same node, nothing
cached, December 2026:

| Task | Time |
| --- | --- |
| 196 fits (14 goals x 2 sets x 7 MDA sizes, 2,089 isobath sites, ~400 PCs per goal), 36 processes | 5 h 40 min (one MDA 800 fit ~5.5 h) |
| 2,091 sites, one year, bulk and spectral, both sets | 63 min |

Fits: 30 fits (MDA 50, 30 epochs) and their MDA take 16 s in 30 processes.
The proposal prints its own time estimate for each request (an order of
magnitude on other machines).

## Commands

```bash
python -m hywaves start --name MyCase   # start a new case
python -m hywaves validate MyCase/      # check the structure and data of the case
python -m hywaves publish MyCase/       # build its portal (MyCase/portal/, read by the GUI)
python -m hywaves snapshot MyCase/ v1   # keep the current portal under a tag
python -m hywaves update MyCase/        # bring the templates code (utils/) to the case
```

One file per command in this folder (`start.py`, `validate.py`,
`publish.py`, `snapshot.py`, `update.py`), plus `common.py` for what they
share; `template/` is what `start` copies. `--help` on any command explains
its options.

Tests (all in `tests/`; `tests/case_utils/` checks the template's `utils/`
inside a freshly started case):

```bash
python -m unittest discover -s hywaves/tests -t .
```
