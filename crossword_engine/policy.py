"""Estimate entry difficulty from completed attempts on earlier puzzles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .domain import Candidate, Play


Bucket = tuple[str, str, str]
_PRIORS: dict[Bucket, float] = {
    ("headline", "full", "none"): 0.74,
    ("headline", "full", "some"): 0.84,
    ("headline", "headline", "none"): 0.70,
    ("headline", "headline", "some"): 0.80,
    ("body", "full", "none"): 0.75,
    ("body", "full", "some"): 0.85,
    ("body", "headline", "none"): 0.25,
    ("body", "headline", "some"): 0.35,
}
_BUCKETS = tuple(_PRIORS)
_BUCKET_INDEX = {bucket: index for index, bucket in enumerate(_BUCKETS)}
_PRIOR_STRENGTH = 6
_SCHEMA_VERSION = 1
_SOLVED_BY_OUTCOME = {"correct": 1, "wrong": 0, "blank": 0}


@dataclass(frozen=True)
class _Counts:
    solved: int = 0
    missed: int = 0

    def snapshot(self, bucket: Bucket) -> dict[str, int | float]:
        return {
            "solved": self.solved,
            "missed": self.missed,
            "predicted_solve_rate": self.probability(bucket),
        }

    def probability(self, bucket: Bucket) -> float:
        prior_solves = _PRIORS[bucket] * _PRIOR_STRENGTH
        return (prior_solves + self.solved) / (_PRIOR_STRENGTH + self.solved + self.missed)


@dataclass(frozen=True)
class Policy:
    """Pool solve outcomes by evidence location, news access, and crossing letters."""

    _counts: tuple[_Counts, ...] = (_Counts(),) * len(_BUCKETS)

    def predict(self, candidate: Candidate, access: str, crossing: str) -> float:
        bucket = (candidate.evidence, access, crossing)
        return self._counts[_BUCKET_INDEX[bucket]].probability(bucket)

    def update(self, plays: tuple[Play, ...]) -> tuple[Policy, list[dict]]:
        """Return the next snapshot and a change record for each observed bucket."""
        counts = list(self._counts)
        for play in plays:
            for attempt in play.attempts:
                crossing = "some" if any(letter != "?" for letter in attempt.pattern_before) else "none"
                bucket = (attempt.evidence, attempt.access, crossing)
                index = _BUCKET_INDEX[bucket]
                before = counts[index]
                solved = _SOLVED_BY_OUTCOME[attempt.outcome]
                counts[index] = _Counts(before.solved + solved, before.missed + (1 - solved))

        changes = []
        for bucket, before, after in zip(_BUCKETS, self._counts, counts, strict=True):
            if before != after:
                evidence, access, crossing = bucket
                changes.append({
                    "evidence": evidence,
                    "access": access,
                    "crossing": crossing,
                    "before": before.snapshot(bucket),
                    "after": after.snapshot(bucket),
                })
        return Policy(tuple(counts)), changes

    def to_dict(self) -> dict:
        return {
            "schema_version": _SCHEMA_VERSION,
            "buckets": {
                "/".join(bucket): {"solved": counts.solved, "missed": counts.missed}
                for bucket, counts in zip(_BUCKETS, self._counts, strict=True)
            },
        }

    @classmethod
    def from_dict(cls, payload: object) -> Policy:
        if not isinstance(payload, dict) or payload.keys() != {"schema_version", "buckets"}:
            raise ValueError("Policy must contain schema_version and buckets")
        version = payload["schema_version"]
        if type(version) is not int or version != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported policy schema version: {version!r}")
        buckets = payload["buckets"]
        names = tuple("/".join(bucket) for bucket in _BUCKETS)
        if not isinstance(buckets, dict) or buckets.keys() != set(names):
            raise ValueError("Policy must contain exactly the supported difficulty buckets")

        counts = []
        for name in names:
            values = buckets[name]
            if not isinstance(values, dict) or values.keys() != {"solved", "missed"}:
                raise ValueError(f"Policy bucket {name} must contain solved and missed counts")
            solved, missed = values["solved"], values["missed"]
            if any(type(count) is not int or count < 0 for count in (solved, missed)):
                raise ValueError(f"Policy bucket {name} requires nonnegative integer counts")
            counts.append(_Counts(solved, missed))
        return cls(tuple(counts))
