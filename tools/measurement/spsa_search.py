"""SPSA search-parameter tuner for Koi.

The tool tunes search-policy margins by staging perturbed copies of the
``detail/`` headers, building each variant, playing a short match, and applying
the simultaneous-perturbation-stochastic-approximation update. Nothing is edited
in ``src/``: every variant is written under a caller-provided staging root, and
adopting a tuned value remains a separate, gated change (the Mac speed gate and
the project strength A/B rules still apply).

Builds and matches are delegated to a runner command supplied by the caller so
the same driver works for the Mac harness and for a local checkout. The runner
receives the staged directory, a tag, and the parameters JSON path via
``{dir}``, ``{tag}`` and ``{params}`` placeholders, and must write
``<dir>/score.json`` containing ``{"score": <side-to-move score fraction>}``.

Usage:
    python tools/measurement/spsa_search.py --emit-default-manifest spsa.json
    python tools/measurement/spsa_search.py --manifest spsa.json \
        --staging-root artifacts/training/spsa --iterations 40 \
        --runner "bash tools/measurement/spsa_runner.sh {dir} {tag} {params}"

The default manifest tunes the razor, child-futility, reverse-futility,
prob-cut, null-move, and late-move constants centralized in
``search_constants.hpp``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tests" / "support"))
from unittest_progress import format_progress_eta  # noqa: E402

REPORT_SCHEMA = "koi-spsa-report-v1"
MANIFEST_SCHEMA = "koi-spsa-manifest-v1"


class TuningError(RuntimeError):
    """Raised for unusable manifests or staging failures."""


@dataclass(frozen=True)
class Parameter:
    """One tunable integer carried by a literal pattern with one capture group."""

    name: str
    path: str
    pattern: str
    value: int
    minimum: int
    maximum: int
    step: int


DEFAULT_PARAMETERS = (
    Parameter(
        "razor_margin_per_depth_squared",
        "src/koi/detail/search_constants.hpp",
        r"kRazorMarginPerDepthSquared = (\d+)",
        120, 60, 220, 8,
    ),
    Parameter(
        "child_futility_base_margin",
        "src/koi/detail/search_constants.hpp",
        r"kChildFutilityBaseMargin = (\d+)",
        96, 48, 180, 8,
    ),
    Parameter(
        "reverse_futility_base_margin",
        "src/koi/detail/search_constants.hpp",
        r"kReverseFutilityBaseMargin = (\d+)",
        70, 40, 160, 8,
    ),
    Parameter(
        "transposition_prob_cut_margin",
        "src/koi/detail/search_constants.hpp",
        r"kTranspositionProbCutMargin = (\d+)",
        428, 300, 560, 16,
    ),
    Parameter(
        "null_move_min_depth",
        "src/koi/detail/search_constants.hpp",
        r"kNullMoveMinDepth = (\d+)",
        4, 3, 6, 1,
    ),
    Parameter(
        "null_move_base_reduction",
        "src/koi/detail/search_constants.hpp",
        r"kNullMoveBaseReduction = (\d+)",
        3, 2, 5, 1,
    ),
    Parameter(
        "null_move_excess_divisor",
        "src/koi/detail/search_constants.hpp",
        r"kNullMoveExcessDivisor = (\d+)",
        200, 128, 320, 16,
    ),
    Parameter(
        "lmr_base_offset_hundredths",
        "src/koi/detail/search_constants.hpp",
        r"kLmrBaseOffsetHundredths = (\d+)",
        50, 10, 120, 10,
    ),
    Parameter(
        "lmr_base_divisor_hundredths",
        "src/koi/detail/search_constants.hpp",
        r"kLmrBaseDivisorHundredths = (\d+)",
        235, 160, 320, 15,
    ),
)


def default_manifest() -> dict[str, object]:
    return {
        "schema": MANIFEST_SCHEMA,
        "parameters": [asdict(parameter) for parameter in DEFAULT_PARAMETERS],
    }


def _validate_relative_path(relative: str, parameter_name: str) -> pathlib.Path:
    if not relative or not relative.strip():
        raise TuningError(f"parameter {parameter_name} has an empty path")
    candidate = pathlib.Path(relative)
    if (candidate.is_absolute() or candidate.anchor or candidate.drive
            or relative.startswith(("/", "\\")) or ".." in candidate.parts):
        raise TuningError(
            f"parameter {parameter_name} path must stay relative inside root: {relative}")
    return candidate


def _resolve_within(base: pathlib.Path, relative: str, parameter_name: str) -> pathlib.Path:
    rel_path = _validate_relative_path(relative, parameter_name)
    resolved_base = base.resolve()
    resolved_target = (resolved_base / rel_path).resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise TuningError(
            f"parameter {parameter_name} path escapes {resolved_base}: {relative}")
    return resolved_target


def _require_int_field(entry: dict[str, object], key: str) -> int:
    raw = entry[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"field {key} must be an integer")
    return raw


def _parse_parameters(raw: object) -> list[Parameter]:
    if not isinstance(raw, list) or not raw:
        raise TuningError("manifest must contain a non-empty parameters list")
    parameters: list[Parameter] = []
    names: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise TuningError("malformed parameter entry: expected an object")
        try:
            name = str(entry["name"]).strip()
            path = str(entry["path"])
            pattern = str(entry["pattern"])
            parameter = Parameter(
                name=name,
                path=path,
                pattern=pattern,
                value=_require_int_field(entry, "value"),
                minimum=_require_int_field(entry, "minimum"),
                maximum=_require_int_field(entry, "maximum"),
                step=_require_int_field(entry, "step"),
            )
        except (TypeError, KeyError, ValueError) as error:
            raise TuningError(f"malformed parameter entry: {error}") from error
        if not parameter.name:
            raise TuningError("parameter name must be non-empty")
        if parameter.name in names:
            raise TuningError(f"duplicate parameter name: {parameter.name}")
        _validate_relative_path(parameter.path, parameter.name)
        _compiled(parameter)
        if parameter.minimum > parameter.maximum:
            raise TuningError(f"parameter {parameter.name} has an empty range")
        if not parameter.minimum <= parameter.value <= parameter.maximum:
            raise TuningError(f"parameter {parameter.name} starts outside its range")
        if parameter.step < 1:
            raise TuningError(f"parameter {parameter.name} needs a positive step")
        names.add(parameter.name)
        parameters.append(parameter)
    return parameters


def load_manifest(path: pathlib.Path) -> list[Parameter]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TuningError(f"manifest is unreadable: {error}") from error
    if not isinstance(document, dict):
        raise TuningError("manifest root must be a JSON object")
    if document.get("schema") != MANIFEST_SCHEMA:
        raise TuningError(f"manifest schema must be {MANIFEST_SCHEMA}")
    return _parse_parameters(document.get("parameters"))


def _compiled(parameter: Parameter) -> re.Pattern[str]:
    try:
        pattern = re.compile(parameter.pattern)
    except re.error as error:
        raise TuningError(
            f"parameter {parameter.name} has an invalid regex: {error}") from error
    if pattern.groups != 1:
        raise TuningError(
            f"parameter {parameter.name} must carry exactly one capture group")
    return pattern


def apply_values(text: str, parameter: Parameter, value: int) -> str:
    """Replace the single captured literal for one parameter."""
    pattern = _compiled(parameter)
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise TuningError(
            f"parameter {parameter.name} matched {len(matches)} times in "
            f"{parameter.path}; expected exactly one")
    match = matches[0]
    start, end = match.span(1)
    replacement = str(value)
    return text[:start] + replacement + text[end:]


def stage_variant(
    root: pathlib.Path,
    parameters: list[Parameter],
    values: dict[str, int],
    output: pathlib.Path,
) -> pathlib.Path:
    """Write one variant tree (only the touched headers) under ``output``."""
    by_path: dict[str, str] = {}
    targets: dict[str, pathlib.Path] = {}
    for parameter in parameters:
        if parameter.name not in values:
            raise TuningError(f"missing value for {parameter.name}")
        value = values[parameter.name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TuningError(
                f"value for {parameter.name} must be an integer: {value!r}")
        if not parameter.minimum <= value <= parameter.maximum:
            raise TuningError(
                f"value {value} for {parameter.name} is outside its range")
        source = _resolve_within(root, parameter.path, parameter.name)
        destination = _resolve_within(output, parameter.path, parameter.name)
        targets[parameter.path] = destination
        text = by_path.get(parameter.path)
        if text is None:
            try:
                text = source.read_text(encoding="utf-8")
            except OSError as error:
                raise TuningError(f"cannot read {source}: {error}") from error
        by_path[parameter.path] = apply_values(text, parameter, value)
    for relative, text in by_path.items():
        destination = targets[relative]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    return output


def spsa_step(
    values: dict[str, int],
    parameters: list[Parameter],
    delta: dict[str, int],
    score_plus: float,
    score_minus: float,
    coefficient: float,
    rng: random.Random | None = None,
) -> dict[str, int]:
    """One simultaneous-perturbation update, clamped to every parameter range.

    Integer knobs take whole steps; the fractional part becomes a stochastic
    rounding probability so small gradients still move a parameter sometimes.
    """
    if not (math.isfinite(score_plus) and math.isfinite(score_minus)
            and math.isfinite(coefficient)):
        raise TuningError("SPSA scores and gain coefficient must be finite")
    rng = rng if rng is not None else random.Random(0)
    gradient = (score_plus - score_minus) / 2.0
    updated: dict[str, int] = {}
    for parameter in parameters:
        change = coefficient * gradient * delta[parameter.name] * parameter.step
        magnitude = abs(change)
        steps = int(magnitude)
        if rng.random() < (magnitude - steps):
            steps += 1
        if change < 0:
            steps = -steps
        candidate = values[parameter.name] + steps
        updated[parameter.name] = max(parameter.minimum,
                                      min(parameter.maximum, candidate))
    return updated


def _validate_run_options(
    iterations: int, games: int, a0: float, alpha: float, a_bar: float,
) -> None:
    if iterations < 1:
        raise TuningError("iterations must be positive")
    if games < 1:
        raise TuningError("games must be positive")
    if not math.isfinite(a0) or a0 <= 0.0:
        raise TuningError("a0 must be finite and positive")
    if not math.isfinite(a_bar) or a_bar <= 0.0:
        raise TuningError("a_bar must be finite and positive")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise TuningError("alpha must be finite and non-negative")


def _perturbed_variants(
    parameters: list[Parameter],
    values: dict[str, int],
    delta: dict[str, int],
) -> tuple[dict[str, int], dict[str, int]]:
    plus: dict[str, int] = {}
    minus: dict[str, int] = {}
    for parameter in parameters:
        step = parameter.step * delta[parameter.name]
        plus[parameter.name] = max(
            parameter.minimum, min(parameter.maximum, values[parameter.name] + step)
        )
        minus[parameter.name] = max(
            parameter.minimum, min(parameter.maximum, values[parameter.name] - step)
        )
    return plus, minus


def _evaluate_variant(
    runner: str,
    tag: str,
    iteration: int,
    games: int,
    variant: dict[str, int],
    output: pathlib.Path,
) -> float:
    params_json = output / "parameters.json"
    params_json.write_text(json.dumps(variant, indent=2), encoding="utf-8")
    command = (
        runner.replace("{dir}", str(output))
        .replace("{tag}", tag)
        .replace("{params}", str(params_json))
        .replace("{games}", str(games))
    )
    completed = subprocess.run(command, shell=True, check=False)
    if completed.returncode != 0:
        raise TuningError(f"runner failed for {tag} at iteration {iteration}")
    score_file = output / "score.json"
    try:
        score = float(json.loads(score_file.read_text(encoding="utf-8"))["score"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise TuningError(
            f"runner did not leave a usable score.json in {output}: {error}"
        ) from error
    if not math.isfinite(score):
        raise TuningError(f"runner left a non-finite score in {output}: {score}")
    return score


def _atomic_write_text(path: pathlib.Path, content: str) -> None:
    if path.is_dir():
        raise TuningError(f"output path points to an existing directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_report(
    report_path: pathlib.Path,
    parameters: list[Parameter],
    history: list[dict[str, object]],
    values: dict[str, int],
) -> dict[str, object]:
    report: dict[str, object] = {
        "schema": REPORT_SCHEMA,
        "parameters": [asdict(parameter) for parameter in parameters],
        "iterations": history,
        "final": dict(values),
    }
    _atomic_write_text(report_path, json.dumps(report, indent=2))
    return report


def run(
    root: pathlib.Path,
    parameters: list[Parameter],
    staging_root: pathlib.Path,
    runner: str,
    iterations: int,
    games: int,
    seed: int,
    a0: float,
    alpha: float,
    a_bar: float,
    report_path: pathlib.Path,
    dry_run: bool,
) -> dict[str, object]:
    _validate_run_options(iterations, games, a0, alpha, a_bar)
    if staging_root.exists() and not staging_root.is_dir():
        raise TuningError(f"staging root points to an existing regular file: {staging_root}")
    if report_path.is_dir():
        raise TuningError(f"report path points to an existing directory: {report_path}")
    rng = random.Random(seed)
    values = {parameter.name: parameter.value for parameter in parameters}
    history: list[dict[str, object]] = []
    started = time.monotonic()

    for iteration in range(iterations):
        delta = {parameter.name: rng.choice((-1, 1)) for parameter in parameters}
        plus, minus = _perturbed_variants(parameters, values, delta)
        coefficient = a0 / ((iteration + a_bar) ** alpha)

        staged = {"plus": plus, "minus": minus}
        staged_dirs: dict[str, pathlib.Path] = {}
        for tag, variant in staged.items():
            output = staging_root / f"iter{iteration:03d}-{tag}"
            stage_variant(root, parameters, variant, output)
            staged_dirs[tag] = output

        if dry_run:
            history.append({"iteration": iteration, "delta": delta,
                            "plus": plus, "minus": minus, "dry_run": True})
            continue

        scores = {
            tag: _evaluate_variant(runner, tag, iteration, games, staged[tag], staged_dirs[tag])
            for tag in ("plus", "minus")
        }
        values = spsa_step(
            values, parameters, delta, scores["plus"], scores["minus"], coefficient, rng
        )
        history.append({
            "iteration": iteration,
            "delta": delta,
            "plus": staged["plus"],
            "minus": staged["minus"],
            "score_plus": scores["plus"],
            "score_minus": scores["minus"],
            "coefficient": coefficient,
            "values": dict(values),
        })
        _write_report(report_path, parameters, history, values)
        print(
            f"[SPSA] iter {iteration + 1}/{iterations} "
            f"plus={scores['plus']:.3f} minus={scores['minus']:.3f} | "
            f"{format_progress_eta(iteration + 1, iterations, time.monotonic() - started)}",
            flush=True,
        )

    return _write_report(report_path, parameters, history, values)


def stage_final(root: pathlib.Path, parameters: list[Parameter],
                report: dict[str, object], out_dir: pathlib.Path) -> pathlib.Path:
    """Stage the report's final theta as a buildable candidate tree."""
    if out_dir.exists() and not out_dir.is_dir():
        raise TuningError(f"output directory points to an existing regular file: {out_dir}")
    values = report.get("final")
    if not isinstance(values, dict):
        raise TuningError("report has no final theta to stage")
    stage_variant(root, parameters, values, out_dir)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=pathlib.Path,
                        help="manifest JSON; omit with --emit-default-manifest")
    parser.add_argument("--emit-default-manifest", type=pathlib.Path,
                        help="write the built-in parameter manifest and exit")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."),
                        help="repository root holding the source headers")
    parser.add_argument("--staging-root", type=pathlib.Path,
                        default=pathlib.Path("artifacts/training/spsa"))
    parser.add_argument("--runner",
                        help="command template using {dir}, {tag}, {params}, {games}")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--a0", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.602)
    parser.add_argument("--a-bar", type=float, default=10.0)
    parser.add_argument("--report", type=pathlib.Path,
                        default=pathlib.Path("artifacts/training/spsa-report.json"))
    parser.add_argument("--dry-run", action="store_true",
                        help="stage one iteration of variants and stop")
    parser.add_argument("--stage-final", nargs=2, metavar=("REPORT", "DIR"),
                        help="stage the final theta from a report and exit")
    arguments = parser.parse_args(argv)

    if arguments.stage_final:
        report_path, out_dir = (pathlib.Path(item) for item in arguments.stage_final)
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise TuningError("report root must be a JSON object")
            parameters = _parse_parameters(report.get("parameters"))
            stage_final(arguments.root, parameters, report, out_dir)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, TuningError) as error:
            print(f"spsa stage-final failed: {error}", file=sys.stderr)
            return 1
        print(f"staged {out_dir}")
        return 0

    if arguments.emit_default_manifest:
        try:
            _atomic_write_text(
                arguments.emit_default_manifest,
                json.dumps(default_manifest(), indent=2),
            )
        except (OSError, TuningError) as error:
            print(f"spsa emit-default-manifest failed: {error}", file=sys.stderr)
            return 1
        print(f"wrote {arguments.emit_default_manifest}")
        return 0
    if not arguments.manifest:
        parser.error("--manifest is required unless --emit-default-manifest is used")
    if not arguments.runner and not arguments.dry_run:
        parser.error("--runner is required unless --dry-run is used")

    try:
        parameters = load_manifest(arguments.manifest)
        result = run(
            root=arguments.root,
            parameters=parameters,
            staging_root=arguments.staging_root,
            runner=arguments.runner or "",
            iterations=1 if arguments.dry_run else arguments.iterations,
            games=arguments.games,
            seed=arguments.seed,
            a0=arguments.a0,
            alpha=arguments.alpha,
            a_bar=arguments.a_bar,
            report_path=arguments.report,
            dry_run=arguments.dry_run,
        )
    except (OSError, TuningError) as error:
        print(f"spsa search failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result.get("final"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
