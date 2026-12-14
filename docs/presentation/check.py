"""Read the published TAILSENTRY evidence. The default check needs only Python."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
CASE, SELECTED = "delta_gamma_1e4", "envelope_projected_fixed"
COMPARATORS = ("conditional_sobol", "envelope_raw", "ce_single")
HOLDOUT = "results/holdout/primary-v2"
# SHA-256 of sorted-key JSON for these entries of RELEASE_MANIFEST.json at
# 58c6e218fa76ed126b595f025c411f645438c943. Resealing the checkout cannot
# silently replace a study input or a worked record with its own new digest.
INPUT_DIGEST = "bf1077d05b58500782b6eb2402cc6ddc4873c9c441546e3605822da03f13358f"
PUBLISHED = (
    'docs/protocol.md', 'docs/protocol-amendment.md',
    'docs/presentation/worked-record.json', 'docs/presentation/matching-cli-record.json',
    'docs/presentation/primary-analysis.json', 'docs/presentation/missed-mode-runs.json',
    'docs/presentation/missed-mode-summary.json', 'results/final/receipt.json',
    'results/final/primary-analysis.json', 'results/final/summary.json', 'results/final/runs.jsonl',
    'results/holdout/primary-v2/configuration.json', 'results/holdout/primary-v2/runs.jsonl',
    'results/timing/runs.json', 'results/missed-mode/runs.json', 'results/missed-mode/summary.json',
    'src/tailsentry/benchmark.py', 'src/tailsentry/references.py',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def unique_fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON field")
    return result


def checked_bytes(name, digest):
    data = (ROOT / name).read_bytes()
    require(sha256(data).hexdigest() == digest, f"{name} differs from the published bytes")
    return data


def inputs():
    files = json.loads((ROOT / "RELEASE_MANIFEST.json").read_bytes(),
                       object_pairs_hook=unique_fields)["files"]
    pinned = {name: files[name] for name in PUBLISHED}
    require(sha256(canonical(pinned)).hexdigest() == INPUT_DIGEST,
            "published input inventory differs from revision 58c6e21")
    data = {name: checked_bytes(name, digest) for name, digest in pinned.items()}
    receipt = json.loads(data["results/final/receipt.json"])
    for name, digest in receipt["hashes"].items():
        if name in pinned:
            require(pinned[name] == digest, f"{name} disagrees with the frozen receipt")
    for copy, original in (("primary-analysis", "final/primary-analysis"),
                           ("missed-mode-runs", "missed-mode/runs"),
                           ("missed-mode-summary", "missed-mode/summary")):
        require(data[f"docs/presentation/{copy}.json"] == data[f"results/{original}.json"],
                f"presentation copy differs from {original}")
    return data


def check_record(record, expected):
    # A self-checksum protects content, not authorship. Compare all fields
    # against the anchored run as well, except the two measured durations.
    require(type(record) is dict, "expected a JSON object for the worked export")
    body = dict(record)
    digest = body.pop("record_sha256")
    require(sha256(canonical(body)).hexdigest() == digest, "record digest mismatch")
    require(record.keys() == expected.keys(), "record fields differ")
    for key in ("case", "threshold", "seed", "budget", "method"):
        require(canonical(body[key]) == canonical(expected[key]), f"worked record differs at {key}")
    for key, value in body.items():
        if key in ("seconds", "wall_seconds_including_attribution"):
            require(type(value) in (int, float) and value >= 0, f"invalid {key}")
        else:
            require(canonical(value) == canonical(expected[key]), f"worked record differs at {key}")


def close(observed, expected, label):
    require(math.isclose(observed, expected, rel_tol=2e-12), f"{label} does not reproduce")


def bound(row, n, maximum, interval_key="interval"):
    # The saved standard error already contains 1/sqrt(n). For these records
    # delta = .05, divided across both tails of Maurer & Pontil, theorem 4.
    log = math.log(4 / .05)
    sample = row["standard_error"] * math.sqrt(2 * log)
    support = 7 * maximum * log / (3 * (n - 1))
    mean, radius = row["estimate"], sample + support
    low, high = row[interval_key]
    close(low, max(0., mean - radius), "lower probability endpoint")
    close(high, min(1., mean + radius), "upper probability endpoint")
    require(low <= mean <= high, "inconsistent probability range")
    relative = max(mean - low, high - mean) / low if low > 0 else None
    return dict(variance_term=sample, range_term=support, relative_bound=relative)


def worked(data, record_path, replay):
    record = json.loads(data["docs/presentation/worked-record.json"])
    check_record(record, record)
    check_record(json.loads(data["docs/presentation/matching-cli-record.json"]), record)
    for name, digest in record["source_sha256"].items():
        checked_bytes("src/tailsentry/" + name, digest)
    n = record["confirmation_samples"]
    require(n == record["budget"] == record["conditional_evaluations"] == 4096
            and record["attribution_conditional_calls"] == n
            and record["point_evaluations"] == record["selection_calls"] == 0
            and record["confidence"] == .95, "worked call accounting or confidence changed")
    close(math.fsum(record["cover"]["masses"]), record["observation_bound"], "cover sum")
    detail = bound(record, n, record["observation_bound"])
    require(detail["relative_bound"] <= record["requested_relative_error"]
            and record["status"] == "precision-supported", "worked precision is unsupported")
    if record_path:
        check_record(json.loads(record_path.read_bytes(), object_pairs_hook=unique_fields), record)
    if replay:
        # Replay only the published workload, never parameters in an outside file.
        sys.path.insert(0, str(ROOT / "src"))
        from tailsentry.service import investigate
        config = {k: record[k] for k in ("case", "method", "threshold", "budget", "seed", "confidence")}
        check_record(investigate(dict(config, precision=record["requested_relative_error"])), record)
    return dict(detail, confirmation_samples=n, attribution_conditional_calls=record["attribution_conditional_calls"],
                estimate=record["estimate"], interval=record["interval"],
                confidence=record["confidence"], requested_relative_error=record["requested_relative_error"],
                status=record["status"], export_matched=bool(record_path), replayed=replay)


def primary_rows(data):
    config = json.loads(data[f"{HOLDOUT}/configuration.json"])
    for name, digest in config["source_hashes"].items():
        checked_bytes(f"{HOLDOUT}/source/{name}", digest)
    checked_bytes(f"{HOLDOUT}/source/scripts/benchmark.py", config["runner_sha256"])
    checked_bytes(f"{HOLDOUT}/source/docs/protocol.md", config["protocol_sha256"])
    seeds = range(220000, 220128)
    expected = {(method, budget, seed) for method in config["methods"]
                for budget in (4096, 16384) for seed in seeds}
    rows = {}
    for line in BytesIO(data[f"{HOLDOUT}/runs.jsonl"]):
        row = json.loads(line)
        key = (row["method"], row["budget"], row["seed"])
        require(row["case"] == CASE and key in expected and key not in rows, "unexpected primary row")
        rows[key] = row
    require(rows.keys() == expected, "incomplete primary study")
    for line in BytesIO(data["results/final/runs.jsonl"]):
        row = json.loads(line)
        if row["case"] == CASE:
            key = (row["method"], row["budget"], row["seed"])
            require(row.pop("origin") == "primary-v2" and key in expected and rows[key] == row,
                    "final primary rows differ from primary-v2")
            expected.remove(key)
    require(not expected, "incomplete final primary rows")
    return {m: [rows[m, 16384, seed] for seed in seeds] for m in (SELECTED, *COMPARATORS)}


def bootstrap(groups, timing, reports):
    import numpy as np
    # Keep the four draws per resample in the order used by scripts/aggregate.py.
    # Indexing complete matched rows retains each error's own elapsed time.
    rng = np.random.default_rng(901)
    selected = np.array(groups[SELECTED])
    times = np.array(timing[SELECTED])
    for name, report in zip(COMPARATORS, reports, strict=True):
        competitor, alternate = np.array(groups[name]), np.array(timing[name])
        draws = []
        for _ in range(4000):
            a, b = (rng.integers(128, size=128) for _ in range(2))
            i, j = (rng.integers(32, size=32) for _ in range(2))
            error, seconds = selected[a].mean(axis=0)
            other_error, other_seconds = competitor[b].mean(axis=0)
            cost = error * seconds
            draws.append((cost / competitor[a].mean(axis=0).prod(),
                          cost / (other_error * other_seconds),
                          error * times[i].mean() / (other_error * alternate[j].mean())))
        intervals = np.quantile(draws, [.025, .975], axis=0).T
        for kind, limits in zip(("paired", "unpaired", "isolated"), intervals, strict=True):
            for actual, saved in zip(limits, report[kind + "_bootstrap_interval"], strict=True):
                close(actual, saved, f"{name} {kind} bootstrap")


def primary(data, resample):
    groups = primary_rows(data)
    hits = supported = 0
    widths = []
    for row in groups[SELECTED]:
        result = bound(row, 16384, row["cover_bound"])
        low, high = row["interval"]
        hits += low <= row["truth"] <= high
        widths.append(high - low)
        met = result["relative_bound"] is not None and result["relative_bound"] <= .1
        require(met == (row["status"] == "precision-supported"), "primary precision status changed")
        supported += met
    coverage = next(row["finite_coverage"] for row in json.loads(data["results/final/summary.json"])
                    if row["case"] == CASE and row["budget"] == 16384 and row["method"] == SELECTED)
    require(hits == coverage["count"] == 128 and coverage["rate"] == 1, "coverage changed")
    close(fmean(widths), coverage["mean_width"], "mean interval width")
    close(.025 ** (1 / hits), coverage["binomial_interval"][0], "coverage lower endpoint")
    require(coverage["binomial_interval"][0] >= .90, "coverage requirement changed")
    pairs = {m: [((r["estimate"] - r["truth"]) ** 2, r["seconds"]) for r in rows]
             for m, rows in groups.items()}
    times = json.loads(data["results/timing/runs.json"])
    isolated = {m: [r["seconds"] for r in times if r["method"] == m] for m in groups}
    require(all(len(t) == 32 for t in isolated.values()), "incomplete isolated timing")
    costs = {m: (fmean(e for e, _ in rows), fmean(t for _, t in rows)) for m, rows in pairs.items()}
    reports = json.loads(data["results/final/primary-analysis.json"])
    results = {}
    for name, report in zip(COMPARATORS, reports, strict=True):
        require(report["selected"] == SELECTED and report["comparator"] == name, "comparator mismatch")
        mse = costs[SELECTED][0] / costs[name][0]
        ratio = mse * costs[SELECTED][1] / costs[name][1]
        sensitivity = mse * fmean(isolated[SELECTED]) / fmean(isolated[name])
        close(mse, report["mse_ratio"], f"{name} MSE")
        close(ratio, report["mse_time_ratio"], f"{name} elapsed ratio")
        close(sensitivity, report["isolated_timing_ratio"], f"{name} isolated ratio")
        interval = report["paired_bootstrap_interval"]
        # All 128 finite intervals covered. Even the lower confidence limit
        # exceeds the protocol’s 90% coverage requirement in this study.
        target = interval[1] < 1 if name == COMPARATORS[0] else None
        require(target is report["original_target_met"], f"{name} primary target changed")
        results[name] = dict(mse_time_ratio=ratio, paired_interval=interval, primary_target_met=target,
                             unpaired_interval=report["unpaired_bootstrap_interval"],
                             isolated_ratio=sensitivity, isolated_interval=report["isolated_bootstrap_interval"])
    if resample:
        bootstrap(pairs, isolated, reports)
    return dict(budget=16384, runs=128, covered=hits, precision_supported=supported,
                mean_width=fmean(widths), coverage_interval=coverage["binomial_interval"],
                comparisons=results, bootstrap_rebuilt=resample)


def missed_modes(data):
    rows = json.loads(data["results/missed-mode/runs.json"])
    summary = json.loads(data["results/missed-mode/summary.json"])
    require([r["seed"] for r in rows] == list(range(610000, 610512)), "missed-mode seed mismatch")
    require(summary["truth"] == 1e-5 and summary["budget"] == 20000, "missed-mode settings changed")
    finite = ordinary = missed = abstained = 0
    for row in rows:
        detail = bound(row, 20000, 10, "finite_interval")
        abstained += detail["relative_bound"] is None
        finite += row["finite_interval"][0] <= 1e-5 <= row["finite_interval"][1]
        ordinary += row["asymptotic_interval"][0] <= 1e-5 <= row["asymptotic_interval"][1]
        missed += row["hidden_hits"] == 0
    require(len(rows) == summary["runs"] and finite == 512 * summary["finite_coverage"]
            and ordinary == 512 * summary["asymptotic_coverage"]
            and missed == 512 * summary["observed_hidden_mode_miss_rate"], "missed-mode counts disagree")
    ess = median(row["tail_ess"] for row in rows)
    close(ess, summary["median_tail_ess"], "median tail ESS")
    return dict(runs=len(rows), hidden_mode_missed=missed, finite_covered=finite,
                ordinary_covered=ordinary, finite_abstained=abstained, median_tail_ess=ess)


def report(result):
    example, study, missed = result["worked"], result["primary"], result["missed_modes"]
    main = study["comparisons"]["conditional_sobol"]
    raw = study["comparisons"]["envelope_raw"]
    low, high = example["interval"]
    lower, upper = main["paired_interval"]
    method = "rebuilt" if study["bootstrap_rebuilt"] else "archived"
    print(f"Worked estimate   {example['estimate']:.9g}    95% interval [{low:.9g}, {high:.9g}]")
    print(f"{example['attribution_conditional_calls']:,} additional conditional calls for branch attribution"
          " (excluded from the interval sample size)")
    print(f"{example['confirmation_samples']:,} confirmations    radius = {example['variance_term']:.6g} sample term"
          f" + {example['range_term']:.6g} range term")
    print(f"Relative bound    {example['relative_bound']:.3%} ≤ 10% if the interval covers")
    if example["export_matched"] or example["replayed"]:
        print("All requested comparisons match the worked record, excluding durations and run digest.")
    print(f"\nPrimary target    {'MET' if main['primary_target_met'] else 'FAILED'}"
          "    128 runs per method at 16,384 calls")
    print(f"MSE × time vs conditional Sobol    {main['mse_time_ratio']:.4f}×"
          f"    {method} paired 95% interval [{lower:.4f}, {upper:.4f}]")
    print(f"The upper limit had to be below 1. Separate timing gave {main['isolated_ratio']:.4f}×.")
    print(f"Versus raw union only    {raw['mse_time_ratio']:.5f}×    Lower is better.")
    print(f"Finite coverage    {study['covered']}/128    mean width {study['mean_width']:.5g}"
          f"    precision supported {study['precision_supported']}/128")
    print(f"\nMissed-mode test    {missed['hidden_mode_missed']}/512 missed the hidden mode")
    print(f"Ordinary intervals covered {missed['ordinary_covered']}/512. Finite intervals covered"
          f" {missed['finite_covered']}/512 and abstained {missed['finite_abstained']}/512.")
    print(result["scope"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit one machine-readable report")
    parser.add_argument("--record", type=Path, help="compare a JSON export of this exact worked example")
    parser.add_argument("--bootstrap", action="store_true", help="rebuild recorded percentiles with NumPy")
    parser.add_argument("--replay", action="store_true", help="rerun only the 4,096-draw example with NumPy and SciPy")
    args = parser.parse_args()
    try:
        data = inputs()
        result = dict(schema="tailsentry.published.v1", worked=worked(data, args.record, args.replay),
                      primary=primary(data, args.bootstrap),
                      missed_modes=missed_modes(data),
                      scope="Fixed-budget model probability only. No optional stopping, severity or model validity claim.")
    except (OSError, ValueError, ImportError, KeyError, TypeError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"Evidence check failed. {exc}\nCheck the original inputs and the recorded environment.\n")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        report(result)


if __name__ == "__main__":
    main()
