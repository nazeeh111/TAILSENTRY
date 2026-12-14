# What the bound does, and what it does not

This is a source-bound worked example, not another benchmark study. The current local workbench ran the supported eight-factor Gaussian delta-gamma workload with budget 4,096, seed 42 and the fixed projected-union method. The displayed threshold is 4.64427487894; the UI rounds the model default to 12 significant digits. [Exported record](worked-record.json) retains the exact used threshold, model, source hashes, oracle counts, prefix trace and finite interval.

The estimate is approximately **1.00899e−4**, with 95% fixed-budget empirical-Bernstein bound **[9.40766e−5, 1.07721e−4]**. The workload's known reference is 1e−4. A single successful interval is not empirical coverage evidence. The band is the final bound repeated across the trace for comparison; it is not a sequential confidence band. Prefixes do not authorize optional stopping.

## Read the mechanism

For the supported maximum of quadratic losses under a Gaussian or declared Student-t scale mixture, a proved halfspace cover bounds the event. Correcting cover overlap gives a bounded contribution. Analytically integrating a Gaussian direction reduces variance within that proposal. It does not imply better elapsed-time efficiency than a different estimator. Severity, VaR and ES need separate conditions and are not certified by this probability bound. Arbitrary black-box loss functions are outside this conditional interface.

## Preserve the negative result

The middle panel uses the original [primary analysis](primary-analysis.json), not this newly executed record. Candidate versus conditional-Sobol MSE × time ratio is **38.789**, paired bootstrap 95% interval **[26.475, 57.322]**; lower is better. Versus raw union, the ratio is 0.02518. The within-proposal improvement does not overturn the failed primary target.

The bottom panel encodes every stored [missed-mode run](missed-mode-runs.json), in seed order. Its separate malicious two-sided Gaussian experiment has truth 1e−5, 20,000 draws per run and 10% defensive mass. Ordinary asymptotic intervals cover in only **3/512** runs. **509/512** runs miss the hidden mode, despite median observed tail ESS about 18,000. All finite bounds include truth, but are too broad to deliver the desired precision. This is abstention, not evidence of accurate useful tail prediction. [Original summary](missed-mode-summary.json).

## Check the full repository

Start from the checkout root. Python 3.11+ alone is enough for the first two commands.

```bash
python3 -B docs/presentation/check.py
python3 -B docs/presentation/check.py --json --record docs/presentation/matching-cli-record.json
.venv/bin/python -B docs/presentation/check.py --bootstrap --replay
```

| Question | How to read the answer |
|---|---|
| What does the budget count? | The 4,096 confirmations determine the probability interval. A separate 4,096 conditional calls measure branch contributions on those same draws. This run used 8,192 conditional evaluations in total. Only the first 4,096 enter the sample size. |
| Why does the worked estimate meet 10%? | With 4,096 confirmations, the sampling and range terms add to a radius of 6.82223e−6. Dividing by the lower endpoint gives 7.252% if coverage holds. |
| Did this estimator win? | No. The primary 95% upper limit had to be below 1 against conditional Sobol. It was **57.3224**. Raw union is a separate comparison. |
| Can every interval cover yet be uninformative? | Yes. All 512 missed-mode finite intervals began at zero. None supports a finite relative precision claim, despite the high observed effective sample size. |

The reader binds 18 named inputs to the [original revision](https://github.com/nazeeh111/TAILSENTRY/tree/58c6e218fa76ed126b595f025c411f645438c943), verifies the worked and archived primary source hashes and reconciles the presentation copies. It matches the 3,840 primary-v2 records with the final dataset, then uses the [protocol](../protocol.md) and [amendment](../protocol-amendment.md) to identify the 128 records per method at 16,384 calls. It rebuilds point ratios from squared errors and recorded elapsed times. Initial timings included contention. The 32 separate timing measurements per method stay separate. No new timings enter either comparison.

- **Default** uses the archived bootstrap intervals. The bounds are reconstructed from recorded standard errors and known contribution ranges. This cannot establish independence from the records alone. The two-sided form applies [Maurer and Pontil, theorem 4](https://www.learningtheory.org/colt2009/papers/012.pdf) to each tail with half the error budget. A [time-uniform confidence sequence](https://arxiv.org/abs/1810.08240) would require a different analysis.
- **`--bootstrap`** needs NumPy. It recomputes all nine percentile intervals, using 4,000 resamples per comparator and generator seed 901. Each [paired draw](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) shares the row indices for both estimators. Seed labels couple the computations without implying identical scenarios.
- **`--record FILE`** checks a JSON export of the **exact** [worked command](../../README.md#run). The saved digest must agree with its contents. All fields other than durations and the resulting digest must match. The [default-threshold run](cli-record.json) uses 4.644274878942939 and deliberately fails this comparison. No file supplies execution parameters.
- **`--replay`** needs NumPy and SciPy. It repeats only the 4,096-draw estimate. [Numerical libraries and platform choices](https://numpy.org/doc/stable/reference/random/compatibility.html) can change a seeded result. An exact mismatch alone does not refute the estimator.

Exit 0 means the requested checks agree, including the failed primary outcome. Exit 2 identifies the first mismatch on stderr. Keep the differing export, check the threshold and compare environments. For a changed published file, compare against the original revision before repeating the check. Regenerating the release manifest cannot change the pinned input identity.

## Open the original compact bundle

[Wide evidence](evidence.html) and [phone evidence](evidence-mobile.html) are standalone reader pages with a real mobile viewport. [Current workspace](workspace.png) and [phone workspace](workspace-mobile.png) are actual Chrome captures, not designed product mockups. Figure fonts are Arial with portable Helvetica/sans-serif fallback. The figures preserve all 64 prefix points, both paired bootstrap intervals and all 512 outcome cells; the ratio axis is logarithmic and probability axis linear. The matrix has no physical-space meaning.

The original ZIP has its own earlier reader and omits the full study. With Python 3.11+, run `python -B docs/presentation/check.py` from an extracted bundle root in ordinary mode, with assertions enabled. It uses only the standard library for stored integrity and counts. Install the declared NumPy/SciPy dependencies and add `--replay` to recompute only the saved estimate. The recorded current runtime was Python 3.14.10, NumPy 2.5.4 and SciPy 1.18.1, distinct from the original research environment. Timing and digest changes in a fresh run are expected. `figure.py` regenerates SVG/HTML from stored records without sampling.

The ZIP contains this guide, runnable package source, license, exact records, figures and a complete SHA-256 manifest. It excludes the full research campaign, which remains in the source repository. The archive reader verifies byte identity, not mathematical validity or real-world distributional assumptions. The package workbench exports records, and recovers the prior completed result on reload in the same running service. It has no JSON-import GUI or restart-persistent record store; reopening here means reading/recomputing the native JSON with the documented reader.
