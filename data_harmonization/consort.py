"""CONSORT-style cohort attrition tracking.

TRIPOD+AI and ICH M15 both expect a reproducible account of how many patients were
excluded at each step and why. Every filter in the pipeline must go through this
tracker so the number in the paper is generated, not remembered.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConsortStep:
    name: str
    n_in: int
    n_out: int
    reason: str = ""

    @property
    def excluded(self) -> int:
        return self.n_in - self.n_out

    @property
    def retention(self) -> float:
        return 1.0 if self.n_in == 0 else self.n_out / self.n_in


@dataclass
class ConsortTracker:
    """Accumulates cohort attrition across pipeline filters."""

    title: str = "cohort"
    steps: list[ConsortStep] = field(default_factory=list)
    _count: int | None = None

    def start(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self._count = int(n)

    def filter(self, name: str, kept: int, reason: str = "") -> int:
        """Record a filter step and return the surviving count."""
        if self._count is None:
            raise RuntimeError("call start() before filter()")
        if kept < 0 or kept > self._count:
            raise ValueError(f"{name}: kept={kept} outside [0, {self._count}]")
        self.steps.append(ConsortStep(name=name, n_in=self._count, n_out=int(kept), reason=reason))
        self._count = int(kept)
        return self._count

    @property
    def final_n(self) -> int:
        if self._count is None:
            raise RuntimeError("tracker was never started")
        return self._count

    def total_excluded(self) -> int:
        if not self.steps:
            return 0
        return self.steps[0].n_in - self.final_n

    def to_rows(self) -> list[dict[str, object]]:
        return [
            {
                "step": i + 1,
                "name": s.name,
                "n_in": s.n_in,
                "n_out": s.n_out,
                "excluded": s.excluded,
                "retention": round(s.retention, 4),
                "reason": s.reason,
            }
            for i, s in enumerate(self.steps)
        ]

    def render_markdown(self) -> str:
        header = f"### {self.title}: cohort attrition\n\n"
        header += "| Step | Filter | N in | N out | Excluded | Retention | Reason |\n"
        header += "|---|---|---|---|---|---|---|\n"
        for row in self.to_rows():
            header += (
                f"| {row['step']} | {row['name']} | {row['n_in']} | {row['n_out']} | "
                f"{row['excluded']} | {row['retention']:.2%} | {row['reason']} |\n"
            )
        header += f"\n**Final cohort: {self.final_n}**\n"
        return header
