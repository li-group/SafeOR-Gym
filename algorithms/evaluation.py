"""Shared, dependency-light utilities for reproducible policy evaluation.

The versioned seed namespace in this module is separate from the legacy AEC
seed mapping in environments.multiagent.scenarios. The legacy mapping is
not changed or migrated here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
import random
import statistics
from collections.abc import Callable, Iterator, Sequence
from typing import Any


_SEED_NAMESPACE = "safeor.shared-evaluation.v1"
_SEED_INDEX_LIMIT = 1 << 28
_SEED_PREFIX_SHIFT = 28
_SEED_PAYLOAD_MASK = (1 << _SEED_PREFIX_SHIFT) - 1
_SPLIT_TAGS = {"train": 4, "validation": 5, "test": 6}
_SEED_METADATA_KEY = "evaluation_seed_namespace"


def _nonnegative_integer(value: Any, name: str) -> int:
    """Return a Python int, rejecting bools and non-integral numeric values."""

    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer (bool is not accepted)")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def split_seed(split: str, index: int, *, master_seed: int = 0) -> int:
    """Return a stable seed in this module's disjoint, versioned split namespace.

    The namespace uses separate high-bit tags for training, validation, and
    test seeds. It is disjoint from the small integer ranges used by the
    legacy multi-agent AEC seed mapping; that mapping remains unchanged.
    """

    if not isinstance(split, str):
        raise TypeError("split must be a string")
    if split not in _SPLIT_TAGS:
        raise ValueError("split must be 'train', 'validation', or 'test'")
    seed_index = _nonnegative_integer(index, "index")
    if seed_index >= _SEED_INDEX_LIMIT:
        raise ValueError(f"index must be less than {_SEED_INDEX_LIMIT}")
    seed_master = _nonnegative_integer(master_seed, "master_seed")

    payload = f"{_SEED_NAMESPACE}\0{seed_master}".encode("ascii")
    digest = hashlib.blake2b(
        payload,
        digest_size=8,
        person=b"safeor-eval-v1",
    ).digest()
    offset = int.from_bytes(digest[:4], byteorder="big") & _SEED_PAYLOAD_MASK
    multiplier = (int.from_bytes(digest[4:], byteorder="big") & _SEED_PAYLOAD_MASK) | 1
    value = (multiplier * seed_index + offset) & _SEED_PAYLOAD_MASK
    return (_SPLIT_TAGS[split] << _SEED_PREFIX_SHIFT) | value


class TrainingSeedStream(Iterator[int]):
    """Yield training-run seeds on demand, without entering eval namespaces."""

    def __init__(self, master_seed: int = 0, start_index: int = 0) -> None:
        self._master_seed = _nonnegative_integer(master_seed, "master_seed")
        self._index = _nonnegative_integer(start_index, "start_index")
        if self._index > _SEED_INDEX_LIMIT:
            raise ValueError(f"start_index must not exceed {_SEED_INDEX_LIMIT}")

    def __iter__(self) -> TrainingSeedStream:
        return self

    def __next__(self) -> int:
        if self._index >= _SEED_INDEX_LIMIT:
            raise StopIteration
        seed = split_seed("train", self._index, master_seed=self._master_seed)
        self._index += 1
        return seed


def _validate_json_value(value: Any, path: str) -> None:
    """Ensure a value is strict JSON data, including finite floating values."""

    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} object keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} must contain only JSON-compatible values")


def _validated_metric_values(value: Any) -> tuple[dict[str, int | float], dict[str, float]]:
    if not isinstance(value, dict) or not value:
        raise ValueError("evaluate(...)[metrics] must be a non-empty dict")

    raw_metrics: dict[str, int | float] = {}
    numeric_metrics: dict[str, float] = {}
    for name, metric_value in value.items():
        if not isinstance(name, str) or not name:
            raise TypeError("metric names must be non-empty strings")
        if isinstance(metric_value, bool) or not isinstance(metric_value, numbers.Real):
            raise TypeError(f"metric {name!r} must be a real scalar (bool is not accepted)")
        try:
            number = float(metric_value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"metric {name!r} must be finite and representable") from exc
        if not math.isfinite(number):
            raise ValueError(f"metric {name!r} must be finite")
        if isinstance(metric_value, numbers.Integral):
            raw_metrics[name] = int(metric_value)
        else:
            raw_metrics[name] = number
        numeric_metrics[name] = number
    return raw_metrics, numeric_metrics


def _validate_seed_sequence(seeds: Sequence[int], name: str) -> list[int]:
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
        raise TypeError(f"{name} must be a sequence of integers")
    if not seeds:
        raise ValueError(f"{name} must not be empty")
    result = [_nonnegative_integer(seed, f"{name}[{index}]") for index, seed in enumerate(seeds)]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique seeds")
    return result


def _mean(values: Sequence[float]) -> float:
    # Divide before summation so a representable mean does not overflow merely
    # because an intermediate sum is larger than the floating-point range.
    return math.fsum(value / len(values) for value in values)


def _sample_std(values: Sequence[float], label: str) -> float | None:
    if len(values) < 2:
        return None
    try:
        result = statistics.stdev(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} could not be represented as a finite statistic") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} could not be represented as a finite statistic")
    return result


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]
    return lower * (1.0 - fraction) + upper * fraction


def _bootstrap_ci(
    run_means: Sequence[float], *, rng: random.Random, samples: int
) -> list[float] | None:
    if len(run_means) < 2:
        return None
    run_count = len(run_means)
    bootstrap_means = [
        _mean([run_means[rng.randrange(run_count)] for _ in range(run_count)])
        for _ in range(samples)
    ]
    bootstrap_means.sort()
    return [_percentile(bootstrap_means, 0.025), _percentile(bootstrap_means, 0.975)]


def evaluate_seed_grid(
    evaluate: Callable[..., dict[str, Any]],
    *,
    run_seeds: Sequence[int],
    scenario_seeds: Sequence[int],
    metadata: dict[str, Any] | None = None,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    """Evaluate every policy-run/scenario pair and summarize both variation axes.

    evaluate is called sequentially with keyword arguments run_seed and
    scenario_seed. It must return a mapping with a non-empty metrics dict of
    finite real scalars; any other top-level values are retained as
    JSON-compatible episode data in that raw record.

    The bootstrap percentile interval resamples independent per-run means,
    conditional on the fixed scenario seed set paired across runs. It does not
    flatten episodes into independent training runs.
    """

    if not callable(evaluate):
        raise TypeError("evaluate must be callable")
    normalized_run_seeds = _validate_seed_sequence(run_seeds, "run_seeds")
    normalized_scenario_seeds = _validate_seed_sequence(scenario_seeds, "scenario_seeds")
    seed_for_bootstrap = _nonnegative_integer(bootstrap_seed, "bootstrap_seed")
    sample_count = _nonnegative_integer(bootstrap_samples, "bootstrap_samples")
    if sample_count < 1:
        raise ValueError("bootstrap_samples must be positive")

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dict or None")
    caller_metadata = {} if metadata is None else metadata
    _validate_json_value(caller_metadata, "metadata")
    if (
        _SEED_METADATA_KEY in caller_metadata
        and caller_metadata[_SEED_METADATA_KEY] != _SEED_NAMESPACE
    ):
        raise ValueError(f"metadata[{_SEED_METADATA_KEY!r}] is reserved for this utility")
    caller_metadata = copy.deepcopy(caller_metadata)
    result_metadata = {**caller_metadata, _SEED_METADATA_KEY: _SEED_NAMESPACE}

    records: list[dict[str, Any]] = []
    episode_values: dict[str, list[float]] = {}
    per_run_values: dict[str, dict[int, list[float]]] = {}

    for run_seed in normalized_run_seeds:
        for scenario_seed in normalized_scenario_seeds:
            result = evaluate(run_seed=run_seed, scenario_seed=scenario_seed)
            if not isinstance(result, dict):
                raise TypeError("evaluate must return a dict")
            if "metrics" not in result:
                raise ValueError("evaluate result must contain 'metrics'")
            if "run_seed" in result or "scenario_seed" in result:
                raise ValueError("evaluate result must not override seed fields")

            raw_metrics, numeric_metrics = _validated_metric_values(result["metrics"])
            metric_names = set(numeric_metrics)
            if episode_values and metric_names != set(episode_values):
                raise ValueError("all evaluation records must contain the same metric names")
            for name in numeric_metrics:
                episode_values.setdefault(name, []).append(numeric_metrics[name])
                per_run_values.setdefault(name, {}).setdefault(run_seed, []).append(
                    numeric_metrics[name]
                )

            extra_data = {key: value for key, value in result.items() if key != "metrics"}
            _validate_json_value(extra_data, "evaluate result extras")
            extra_data = copy.deepcopy(extra_data)
            record = {
                "run_seed": run_seed,
                "scenario_seed": scenario_seed,
                "metrics": raw_metrics,
                **extra_data,
            }
            records.append(record)

    rng = random.Random(seed_for_bootstrap)
    metric_summaries: dict[str, dict[str, Any]] = {}
    for name in sorted(episode_values):
        values = episode_values[name]
        run_means = [
            {"run_seed": seed, "mean": _mean(seed_values)}
            for seed, seed_values in per_run_values[name].items()
        ]
        independent_run_means = [item["mean"] for item in run_means]
        metric_summaries[name] = {
            "mean": _mean(independent_run_means),
            "run_std": _sample_std(independent_run_means, f"metric {name!r} run_std"),
            "bootstrap_ci_95": _bootstrap_ci(
                independent_run_means, rng=rng, samples=sample_count
            ),
            "episode_mean": _mean(values),
            "episode_sample_std": _sample_std(values, f"metric {name!r} episode_sample_std"),
            "per_run_means": run_means,
        }

    output = {
        "metadata": result_metadata,
        "seed_grid": {
            "run_seeds": normalized_run_seeds,
            "scenario_seeds": normalized_scenario_seeds,
            "record_count": len(records),
        },
        "records": records,
        "metrics": metric_summaries,
        "bootstrap": {
            "method": "percentile",
            "unit": "independent_run_mean",
            "conditioning": "fixed_paired_scenario_seeds",
            "confidence_level": 0.95,
            "samples": sample_count,
            "seed": seed_for_bootstrap,
        },
    }
    # Keep the public return value directly JSON-serializable and reject any
    # accidental non-finite summary produced by arithmetic edge cases.
    try:
        json.dumps(output, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("evaluation result is not finite JSON data") from exc
    return output


__all__ = ["TrainingSeedStream", "evaluate_seed_grid", "split_seed"]
