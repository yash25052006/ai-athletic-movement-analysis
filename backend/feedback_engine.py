"""Measurement-grounded, neutral descriptive feedback for movement sequences."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

if __package__:
    from .movement_analysis import (
        FrameMovementMetrics,
        MetricStats,
        MovementSummary,
    )
else:
    from movement_analysis import (
        FrameMovementMetrics,
        MetricStats,
        MovementSummary,
    )

DEFAULT_MIN_COMPARISON_SAMPLES = 3
_DEFAULT_REL_TOL = 1e-6
_DEFAULT_ABS_TOL = 1e-6

# Ordered metric metadata: (MovementSummary/FrameMovementMetrics field, report attr, label)
_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("left_knee_angle_deg", "left_knee", "Left knee angle"),
    ("right_knee_angle_deg", "right_knee", "Right knee angle"),
    ("left_hip_angle_deg", "left_hip", "Left hip angle"),
    ("right_hip_angle_deg", "right_hip", "Right hip angle"),
    ("trunk_inclination_deg", "trunk", "Trunk inclination"),
)


def _is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> float | None:
    """Convert value to a finite float, returning None for None/NaN/infinity."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("Metric angle values must be numeric or None, not bool.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Metric angle values must be numeric or None, got {type(value).__name__}."
        ) from exc
    if not math.isfinite(numeric):
        return None
    return numeric


def _validate_min_samples(min_samples: Any) -> int:
    """Validate that min_samples is a positive integer."""
    if not _is_int(min_samples):
        raise TypeError(
            f"min_samples must be an int, got {type(min_samples).__name__}."
        )
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, got {min_samples}.")
    return int(min_samples)


def _validate_summary_stat(metric_key: str, stat: Any) -> None:
    """Validate type and internal consistency of a single MetricStats object."""
    if not isinstance(stat, MetricStats):
        raise TypeError(
            f"summary.{metric_key} must be a MetricStats instance, "
            f"got {type(stat).__name__}."
        )
    if not _is_int(stat.valid_count) or stat.valid_count < 0:
        raise ValueError(
            f"summary.{metric_key}.valid_count must be a non-negative integer, "
            f"got {stat.valid_count!r}."
        )

    bound_values = (
        ("min_deg", stat.min_deg),
        ("max_deg", stat.max_deg),
        ("mean_deg", stat.mean_deg),
    )

    if stat.valid_count == 0:
        for field_name, val in bound_values:
            if val is not None:
                raise ValueError(
                    f"summary.{metric_key}.{field_name} must be None when "
                    f"valid_count is 0, got {val!r}."
                )
        return

    parsed: dict[str, float] = {}
    for field_name, val in bound_values:
        if val is None or isinstance(val, bool):
            raise ValueError(
                f"summary.{metric_key}.{field_name} must be a finite float when "
                f"valid_count > 0, got {val!r}."
            )
        try:
            numeric = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"summary.{metric_key}.{field_name} must be numeric, got {val!r}."
            ) from exc
        if not math.isfinite(numeric):
            raise ValueError(
                f"summary.{metric_key}.{field_name} must be finite, got {val!r}."
            )
        parsed[field_name] = numeric

    if parsed["min_deg"] > parsed["max_deg"]:
        raise ValueError(
            f"summary.{metric_key} has min_deg ({parsed['min_deg']}) > "
            f"max_deg ({parsed['max_deg']})."
        )
    if not (parsed["min_deg"] <= parsed["mean_deg"] <= parsed["max_deg"]):
        raise ValueError(
            f"summary.{metric_key} has mean_deg ({parsed['mean_deg']}) outside "
            f"[{parsed['min_deg']}, {parsed['max_deg']}]."
        )


def _summarize_finite(values: list[float]) -> MetricStats:
    """Compute MetricStats from an already-filtered list of finite floats."""
    if not values:
        return MetricStats(
            valid_count=0, min_deg=None, max_deg=None, mean_deg=None
        )
    return MetricStats(
        valid_count=len(values),
        min_deg=min(values),
        max_deg=max(values),
        mean_deg=sum(values) / len(values),
    )


def _format_deg(value: float | None) -> str:
    """Format an angle value in degrees for neutral text output."""
    if value is None:
        return "N/A"
    return f"{value:.2f} deg"


@dataclass(frozen=True)
class MetricFeedback:
    """Neutral descriptive statistics for a single kinematic angle metric."""

    metric_key: str
    label: str
    valid_count: int
    min_deg: float | None
    max_deg: float | None
    mean_deg: float | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this metric."""
        return {
            "metric_key": self.metric_key,
            "label": self.label,
            "valid_count": self.valid_count,
            "min_deg": self.min_deg,
            "max_deg": self.max_deg,
            "mean_deg": self.mean_deg,
            "description": self.description,
        }


@dataclass(frozen=True)
class BilateralComparison:
    """Neutral left-versus-right mean comparison gated by minimum sample counts.

    When ``comparable`` is True, ``mean_difference_deg`` equals
    ``left_mean_deg - right_mean_deg``. When ``comparable`` is False, all mean
    and difference fields are ``None``.
    """

    joint: str
    left_valid_count: int
    right_valid_count: int
    min_samples_required: int
    comparable: bool
    left_mean_deg: float | None
    right_mean_deg: float | None
    mean_difference_deg: float | None
    abs_mean_difference_deg: float | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this comparison."""
        return {
            "joint": self.joint,
            "left_valid_count": self.left_valid_count,
            "right_valid_count": self.right_valid_count,
            "min_samples_required": self.min_samples_required,
            "comparable": self.comparable,
            "left_mean_deg": self.left_mean_deg,
            "right_mean_deg": self.right_mean_deg,
            "mean_difference_deg": self.mean_difference_deg,
            "abs_mean_difference_deg": self.abs_mean_difference_deg,
            "description": self.description,
        }


@dataclass(frozen=True)
class AnalysisLimitations:
    """Contextual measurement limitations covering camera angle, phase, and visibility."""

    camera_angle_2d: str
    movement_phase: str
    visibility: str

    def as_tuple(self) -> tuple[str, str, str]:
        """Return all limitation notes in a fixed-order tuple."""
        return (self.camera_angle_2d, self.movement_phase, self.visibility)

    def to_dict(self) -> dict[str, str]:
        """Return a dictionary mapping each limitation category to its explanation."""
        return {
            "camera_angle_2d": self.camera_angle_2d,
            "movement_phase": self.movement_phase,
            "visibility": self.visibility,
        }


@dataclass(frozen=True)
class FeedbackReport:
    """Structured neutral feedback report derived from validated movement metrics."""

    total_frames: int
    frames_with_any_metric: int
    min_comparison_samples: int
    left_knee: MetricFeedback
    right_knee: MetricFeedback
    left_hip: MetricFeedback
    right_hip: MetricFeedback
    trunk: MetricFeedback
    knee_comparison: BilateralComparison
    hip_comparison: BilateralComparison
    limitations: AnalysisLimitations

    def metrics(self) -> tuple[MetricFeedback, ...]:
        """Return all five metric summaries in canonical order."""
        return (
            self.left_knee,
            self.right_knee,
            self.left_hip,
            self.right_hip,
            self.trunk,
        )

    def comparisons(self) -> tuple[BilateralComparison, BilateralComparison]:
        """Return bilateral knee and hip comparisons as a tuple."""
        return (self.knee_comparison, self.hip_comparison)

    def format_text(self) -> str:
        """Render the complete structured feedback report as neutral plain text."""
        lines = [
            (
                f"Sequence coverage: {self.frames_with_any_metric} of "
                f"{self.total_frames} frame(s) contain at least one valid metric."
            ),
            "Metrics:",
        ]
        for item in self.metrics():
            lines.append(f"- {item.description}")
        lines.append("Bilateral comparisons:")
        for comp in self.comparisons():
            lines.append(f"- {comp.description}")
        lines.append("Limitations:")
        for note in self.limitations.as_tuple():
            lines.append(f"- {note}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the report."""
        return {
            "total_frames": self.total_frames,
            "frames_with_any_metric": self.frames_with_any_metric,
            "min_comparison_samples": self.min_comparison_samples,
            "left_knee": self.left_knee.to_dict(),
            "right_knee": self.right_knee.to_dict(),
            "left_hip": self.left_hip.to_dict(),
            "right_hip": self.right_hip.to_dict(),
            "trunk": self.trunk.to_dict(),
            "knee_comparison": self.knee_comparison.to_dict(),
            "hip_comparison": self.hip_comparison.to_dict(),
            "limitations": self.limitations.to_dict(),
        }


class FeedbackEngine:
    """Generates validated, neutral descriptive feedback from movement metrics."""

    def __init__(
        self, min_samples: int = DEFAULT_MIN_COMPARISON_SAMPLES
    ) -> None:
        """Initialize the engine with a configurable minimum sample threshold.

        Args:
            min_samples: Minimum number of valid samples required on both left
                and right sides to compute a bilateral mean comparison.
        """
        self.min_samples = _validate_min_samples(min_samples)

    def recompute_summary(
        self, frame_metrics: Sequence[FrameMovementMetrics]
    ) -> MovementSummary:
        """Recompute descriptive movement statistics from frame-level metrics.

        Missing values (``None``), ``NaN``, and infinite values are excluded from
        sample counts and summary calculations. Raises ``TypeError`` or
        ``ValueError`` if ``frame_metrics`` contains malformed elements.
        """
        if not isinstance(frame_metrics, Sequence) or isinstance(
            frame_metrics, (str, bytes, bytearray)
        ):
            raise TypeError(
                "frame_metrics must be a sequence of FrameMovementMetrics, "
                f"got {type(frame_metrics).__name__}."
            )

        collected: dict[str, list[float]] = {
            field_name: [] for field_name, _, _ in _METRIC_SPECS
        }
        frames_with_any = 0

        for idx, frame in enumerate(frame_metrics):
            if not isinstance(frame, FrameMovementMetrics):
                raise TypeError(
                    f"frame_metrics[{idx}] must be FrameMovementMetrics, "
                    f"got {type(frame).__name__}."
                )
            if not _is_int(frame.frame_idx) or frame.frame_idx < 0:
                raise ValueError(
                    f"frame_metrics[{idx}].frame_idx must be a non-negative "
                    f"integer, got {frame.frame_idx!r}."
                )
            if (
                not _is_int(frame.valid_metric_count)
                or frame.valid_metric_count < 0
                or frame.valid_metric_count > len(_METRIC_SPECS)
            ):
                raise ValueError(
                    f"frame_metrics[{idx}].valid_metric_count must be between "
                    f"0 and {len(_METRIC_SPECS)}, got {frame.valid_metric_count!r}."
                )

            frame_valid_count = 0
            for field_name, _, _ in _METRIC_SPECS:
                finite_val = _as_finite_float(getattr(frame, field_name))
                if finite_val is not None:
                    collected[field_name].append(finite_val)
                    frame_valid_count += 1

            if frame.valid_metric_count != frame_valid_count:
                raise ValueError(
                    f"frame_metrics[{idx}].valid_metric_count "
                    f"({frame.valid_metric_count}) does not match finite "
                    f"metric count ({frame_valid_count})."
                )

            if frame_valid_count > 0:
                frames_with_any += 1

        return MovementSummary(
            total_frames=len(frame_metrics),
            frames_with_any_metric=frames_with_any,
            left_knee_angle_deg=_summarize_finite(
                collected["left_knee_angle_deg"]
            ),
            right_knee_angle_deg=_summarize_finite(
                collected["right_knee_angle_deg"]
            ),
            left_hip_angle_deg=_summarize_finite(
                collected["left_hip_angle_deg"]
            ),
            right_hip_angle_deg=_summarize_finite(
                collected["right_hip_angle_deg"]
            ),
            trunk_inclination_deg=_summarize_finite(
                collected["trunk_inclination_deg"]
            ),
        )

    def validate_summary_consistency(
        self,
        summary: MovementSummary,
        frame_metrics: Sequence[FrameMovementMetrics],
        *,
        rel_tol: float = _DEFAULT_REL_TOL,
        abs_tol: float = _DEFAULT_ABS_TOL,
    ) -> MovementSummary:
        """Validate ``summary`` against statistics recomputed from ``frame_metrics``.

        Returns the recomputed ``MovementSummary`` when consistent, or raises
        ``TypeError`` / ``ValueError`` describing any mismatch.
        """
        if not isinstance(summary, MovementSummary):
            raise TypeError(
                "summary must be a MovementSummary instance, "
                f"got {type(summary).__name__}."
            )
        if not _is_int(summary.total_frames) or summary.total_frames < 0:
            raise ValueError(
                f"summary.total_frames must be a non-negative integer, "
                f"got {summary.total_frames!r}."
            )
        if (
            not _is_int(summary.frames_with_any_metric)
            or summary.frames_with_any_metric < 0
            or summary.frames_with_any_metric > summary.total_frames
        ):
            raise ValueError(
                f"summary.frames_with_any_metric ({summary.frames_with_any_metric!r}) "
                f"must be between 0 and total_frames ({summary.total_frames})."
            )

        for field_name, _, _ in _METRIC_SPECS:
            _validate_summary_stat(field_name, getattr(summary, field_name))

        recomputed = self.recompute_summary(frame_metrics)

        if summary.total_frames != recomputed.total_frames:
            raise ValueError(
                f"Inconsistent total_frames: summary has {summary.total_frames}, "
                f"but frame_metrics has {recomputed.total_frames}."
            )
        if summary.frames_with_any_metric != recomputed.frames_with_any_metric:
            raise ValueError(
                "Inconsistent frames_with_any_metric: summary has "
                f"{summary.frames_with_any_metric}, but recomputed count is "
                f"{recomputed.frames_with_any_metric}."
            )

        for field_name, _, _ in _METRIC_SPECS:
            given: MetricStats = getattr(summary, field_name)
            expected: MetricStats = getattr(recomputed, field_name)
            if given.valid_count != expected.valid_count:
                raise ValueError(
                    f"Inconsistent {field_name}.valid_count: summary has "
                    f"{given.valid_count}, recomputed {expected.valid_count}."
                )
            if expected.valid_count == 0:
                continue
            for stat_attr in ("min_deg", "max_deg", "mean_deg"):
                given_val = float(getattr(given, stat_attr))
                expected_val = float(getattr(expected, stat_attr))
                if not math.isclose(
                    given_val, expected_val, rel_tol=rel_tol, abs_tol=abs_tol
                ):
                    raise ValueError(
                        f"Inconsistent {field_name}.{stat_attr}: summary has "
                        f"{given_val}, recomputed {expected_val}."
                    )

        return recomputed

    def generate_feedback(
        self,
        summary: MovementSummary,
        frame_metrics: Sequence[FrameMovementMetrics],
        min_samples: int | None = None,
    ) -> FeedbackReport:
        """Validate inputs and produce a structured neutral ``FeedbackReport``.

        Args:
            summary: Aggregate movement statistics to validate against frames.
            frame_metrics: Sequence of per-frame movement measurements.
            min_samples: Optional override for the minimum valid sample count
                required on both sides for bilateral knee and hip comparisons.
        """
        threshold = (
            self.min_samples
            if min_samples is None
            else _validate_min_samples(min_samples)
        )
        recomputed = self.validate_summary_consistency(summary, frame_metrics)

        metric_reports: dict[str, MetricFeedback] = {}
        for field_name, report_attr, label in _METRIC_SPECS:
            stat: MetricStats = getattr(recomputed, field_name)
            metric_reports[report_attr] = self._build_metric_feedback(
                metric_key=field_name,
                label=label,
                stat=stat,
            )

        knee_comparison = self._build_bilateral_comparison(
            joint="knee",
            left_stat=recomputed.left_knee_angle_deg,
            right_stat=recomputed.right_knee_angle_deg,
            min_samples=threshold,
        )
        hip_comparison = self._build_bilateral_comparison(
            joint="hip",
            left_stat=recomputed.left_hip_angle_deg,
            right_stat=recomputed.right_hip_angle_deg,
            min_samples=threshold,
        )
        limitations = self._build_limitations(
            total_frames=recomputed.total_frames,
            frames_with_any_metric=recomputed.frames_with_any_metric,
            metric_reports=metric_reports,
        )

        return FeedbackReport(
            total_frames=recomputed.total_frames,
            frames_with_any_metric=recomputed.frames_with_any_metric,
            min_comparison_samples=threshold,
            left_knee=metric_reports["left_knee"],
            right_knee=metric_reports["right_knee"],
            left_hip=metric_reports["left_hip"],
            right_hip=metric_reports["right_hip"],
            trunk=metric_reports["trunk"],
            knee_comparison=knee_comparison,
            hip_comparison=hip_comparison,
            limitations=limitations,
        )

    @staticmethod
    def _build_metric_feedback(
        metric_key: str,
        label: str,
        stat: MetricStats,
    ) -> MetricFeedback:
        if stat.valid_count == 0:
            description = (
                f"{label}: 0 valid samples; mean, min, and max are unavailable."
            )
        else:
            description = (
                f"{label}: {stat.valid_count} valid sample(s); "
                f"mean {_format_deg(stat.mean_deg)}, "
                f"min {_format_deg(stat.min_deg)}, "
                f"max {_format_deg(stat.max_deg)}."
            )
        return MetricFeedback(
            metric_key=metric_key,
            label=label,
            valid_count=stat.valid_count,
            min_deg=stat.min_deg,
            max_deg=stat.max_deg,
            mean_deg=stat.mean_deg,
            description=description,
        )

    @staticmethod
    def _build_bilateral_comparison(
        joint: str,
        left_stat: MetricStats,
        right_stat: MetricStats,
        min_samples: int,
    ) -> BilateralComparison:
        comparable = (
            left_stat.valid_count >= min_samples
            and right_stat.valid_count >= min_samples
            and left_stat.mean_deg is not None
            and right_stat.mean_deg is not None
        )
        if not comparable:
            description = (
                f"{joint.capitalize()} left/right mean comparison not performed: "
                f"requires at least {min_samples} valid sample(s) per side "
                f"(left has {left_stat.valid_count}, right has "
                f"{right_stat.valid_count})."
            )
            return BilateralComparison(
                joint=joint,
                left_valid_count=left_stat.valid_count,
                right_valid_count=right_stat.valid_count,
                min_samples_required=min_samples,
                comparable=False,
                left_mean_deg=None,
                right_mean_deg=None,
                mean_difference_deg=None,
                abs_mean_difference_deg=None,
                description=description,
            )

        left_mean = float(left_stat.mean_deg)
        right_mean = float(right_stat.mean_deg)
        diff = left_mean - right_mean
        abs_diff = abs(diff)
        description = (
            f"{joint.capitalize()} left/right mean comparison "
            f"({left_stat.valid_count} left, {right_stat.valid_count} right; "
            f"minimum {min_samples} per side): "
            f"left mean {left_mean:.2f} deg, right mean {right_mean:.2f} deg, "
            f"difference (left - right) {diff:+.2f} deg "
            f"(absolute difference {abs_diff:.2f} deg)."
        )
        return BilateralComparison(
            joint=joint,
            left_valid_count=left_stat.valid_count,
            right_valid_count=right_stat.valid_count,
            min_samples_required=min_samples,
            comparable=True,
            left_mean_deg=left_mean,
            right_mean_deg=right_mean,
            mean_difference_deg=diff,
            abs_mean_difference_deg=abs_diff,
            description=description,
        )

    @staticmethod
    def _build_limitations(
        total_frames: int,
        frames_with_any_metric: int,
        metric_reports: dict[str, MetricFeedback],
    ) -> AnalysisLimitations:
        zero_count_labels = [
            report.label.lower()
            for report in metric_reports.values()
            if report.valid_count == 0
        ]
        missing_clause = (
            f" Metrics with 0 valid samples: {', '.join(zero_count_labels)}."
            if zero_count_labels
            else ""
        )

        return AnalysisLimitations(
            camera_angle_2d=(
                "2D camera angle: Angles are computed from 2D image-plane "
                "keypoints recorded from a single camera viewpoint; oblique "
                "camera orientation, perspective distortion, and out-of-plane "
                "limb motion can alter projected angles relative to 3D kinematics."
            ),
            movement_phase=(
                "Movement phase: Summary statistics aggregate all valid frames "
                "across the clip without segmenting movement phases (such as "
                "stance, swing, propulsion, or static frames), so mean, min, "
                "and max describe the full recorded sequence rather than a "
                "single phase."
            ),
            visibility=(
                "Visibility and keypoint confidence: Occlusion, frame-edge "
                "clipping, motion blur, or low-confidence keypoints cause "
                "affected metrics to be omitted rather than interpolated "
                f"(frames with >=1 valid metric: {frames_with_any_metric} of "
                f"{total_frames}).{missing_clause}"
            ),
        )
