"""Programmatic engine and loopback viewer CLI."""
import argparse,json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from .benchmark import CASES
from .service import investigate, serve


def _save_estimate(path, text):
    published_directory = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.tailsentry-', dir=path.parent) as directory:
            staged = Path(directory) / 'estimate.json'
            staged.write_text(text+'\n', encoding='utf-8')
            try:
                os.link(staged, path)
            except FileExistsError:
                raise SystemExit(f'Output already exists: {path}. Choose a new path.') from None
            published_directory = directory
    except OSError as error:
        if published_directory is None:
            raise SystemExit(f'Could not save estimate to {path}: {error}') from None
        print(f'Estimate saved to {path}; could not clean staging directory {published_directory}: {error}',
              file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="TAILSENTRY rare-event research engine")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("estimate", help="compute one fixed-budget estimate",
                              formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run.add_argument("--case", default="delta_gamma_1e4", choices=CASES, help="published workload")
    run.add_argument("--threshold", type=float,
                     help="case default if omitted. The worked record uses exactly 4.64427487894")
    run.add_argument("--budget", type=int, default=16384, help="estimator calls from 256 to 65536. Projected envelope methods "
                          "also make separate conditional calls for branch attribution")
    run.add_argument("--seed", type=int, default=42, help="nonnegative 32-bit integer")
    run.add_argument("--confidence", type=float, default=.95,
                     help="probability interval confidence. Comparators require 0.95")
    run.add_argument("--precision", type=float, default=.1,
                     help="relative error target for the final envelope bound, never a stopping rule")
    run.add_argument("--method", default="envelope_projected_fixed",
                     help="envelope_projected_fixed, envelope_projected, envelope_raw, "
                          "mc, ce_single, sobol or conditional_sobol")
    run.add_argument("--output", type=Path, help="new JSON file. Omit to print the record")
    view = commands.add_parser("serve", help="open the local workbench server")
    view.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    if args.command == "serve":
        return serve(args.port)
    if not 256 <= args.budget <= 65536:
        run.error("--budget must be from 256 to 65536 calls")
    if not 0 <= args.seed < 2**32:
        run.error("--seed must be from 0 to 4294967295")
    if not 0 < args.precision < 1 or not 0 < args.confidence < 1:
        run.error("--confidence and --precision must each be strictly between 0 and 1")
    config = {k: v for k, v in vars(args).items() if k not in ("command", "output") and v is not None}
    try:
        result = investigate(config)
        text = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, ArithmeticError) as exc:
        run.error(str(exc))
    if args.output:
        _save_estimate(args.output, text)
        print(args.output.resolve())
    else:print(text)

if __name__=='__main__':main()
