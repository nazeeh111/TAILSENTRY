"""Check immutable evidence in a real checkout, including optimized Python."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "docs/presentation/check.py"
WORKED = READER.with_name("worked-record.json")


def read(*flags, site=False):
    cmd = [sys.executable, "-B", "-O"]
    if not site:
        cmd.append("-S")
    return subprocess.run([*cmd, READER, "--json", *flags], text=True, capture_output=True, check=False)


def test_stored_report_only_uses_the_standard_library():
    process = read("--record", READER.with_name("matching-cli-record.json"))
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["schema"] == "tailsentry.published.v1"
    worked = result["worked"]
    assert worked["export_matched"] and not worked["replayed"]
    assert worked["confirmation_samples"] == 4096
    assert worked["attribution_conditional_calls"] == 4096
    assert worked["relative_bound"] == pytest.approx(.07251786058682154)
    assert worked["range_term"] > worked["variance_term"]
    assert worked["interval"][1] == pytest.approx(
        worked["estimate"] + worked["variance_term"] + worked["range_term"], rel=1e-13)
    primary = result["primary"]
    assert primary["covered"] == primary["precision_supported"] == 128
    assert not primary["bootstrap_rebuilt"]
    assert primary["comparisons"]["conditional_sobol"]["primary_target_met"] is False
    assert primary["comparisons"]["envelope_raw"]["primary_target_met"] is None
    missed = result["missed_modes"]
    assert missed["ordinary_covered"] == 3 and missed["hidden_mode_missed"] == 509
    assert missed["finite_abstained"] == missed["finite_covered"] == 512


def test_bootstrap_reproduces_negative_primary_and_positive_within_proposal_result():
    process = read("--bootstrap", site=True)
    assert process.returncode == 0, process.stderr
    primary = json.loads(process.stdout)["primary"]
    assert primary["bootstrap_rebuilt"]
    main = primary["comparisons"]["conditional_sobol"]
    assert main["mse_time_ratio"] == pytest.approx(38.78902219105768)
    assert min(main["paired_interval"] + main["unpaired_interval"] + main["isolated_interval"]) > 1
    assert primary["comparisons"]["envelope_raw"]["paired_interval"][1] < 1


@pytest.mark.parametrize("field,value", [
    ("confirmation_samples", 4096.0), ("source_sha256", {}), ("status", "insufficient-budget"),
    ("interval", [0, 0]), ("case", "single_1e3"), ("seed", True),
])
def test_rehashed_exports_must_still_describe_the_exact_run(field, value, tmp_path):
    changed = json.loads(WORKED.read_bytes())
    changed.pop("record_sha256")
    changed[field] = value
    changed["record_sha256"] = sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest()
    export = tmp_path / "estimate.json"
    export.write_text(json.dumps(changed))
    failure = read("--record", export)
    assert failure.returncode == 2 and not failure.stdout
    assert field in failure.stderr and "Traceback" not in failure.stderr


def test_malformed_json_and_wrong_default_threshold_have_actionable_failures(tmp_path):
    path = tmp_path / "record.json"
    for text in ("[]", '{"seed": 42, "seed": 42}', "{"):
        path.write_text(text)
        failure = read("--record", path)
        assert failure.returncode == 2 and not failure.stdout and "Traceback" not in failure.stderr
    failure = read("--record", READER.with_name("cli-record.json"))
    assert failure.returncode == 2 and not failure.stdout
    assert "worked record differs" in failure.stderr


def test_copies_and_edited_release_inventory_cannot_replace_published_inputs(tmp_path, monkeypatch):
    reader = runpy.run_path(str(READER))
    monkeypatch.setitem(reader["inputs"].__globals__, "ROOT", tmp_path)
    manifest = json.loads((ROOT / "RELEASE_MANIFEST.json").read_bytes())
    files = manifest["files"]
    for name in reader["PUBLISHED"]:
        copy = tmp_path / name
        copy.parent.mkdir(exist_ok=True, parents=True)
        copy.write_bytes((ROOT / name).read_bytes())
    release = tmp_path / "RELEASE_MANIFEST.json"
    release.write_text(json.dumps(manifest))
    for name in ("docs/presentation/primary-analysis.json", "docs/presentation/missed-mode-runs.json",
                 "docs/presentation/missed-mode-summary.json", "results/timing/runs.json",
                 "results/holdout/primary-v2/runs.jsonl", "docs/presentation/worked-record.json"):
        path = tmp_path / name
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        with pytest.raises(ValueError, match=name):
            reader["inputs"]()
        path.write_bytes(original)
    files["results/timing/runs.json"] = sha256(b"[]").hexdigest()
    (tmp_path / "results/timing/runs.json").write_bytes(b"[]")
    release.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inventory"):
        reader["inputs"]()
