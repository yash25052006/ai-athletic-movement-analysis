"""Athlete-friendly PDF performance report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime
from html import escape
from io import BytesIO
import math
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_NAME = "AI Athletic Movement Analysis"
_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")

# Palette aligned with the dashboard UI and optimized for A4 screen + print.
_NAVY = colors.HexColor("#0F172A")
_NAVY_MID = colors.HexColor("#1E293B")
_SKY = colors.HexColor("#0284C7")
_SKY_LIGHT = colors.HexColor("#38BDF8")
_SKY_SOFT = colors.HexColor("#F0F9FF")
_SKY_BORDER = colors.HexColor("#BAE6FD")
_EMERALD = colors.HexColor("#059669")
_EMERALD_SOFT = colors.HexColor("#ECFDF5")
_EMERALD_BORDER = colors.HexColor("#A7F3D0")
_AMBER = colors.HexColor("#B45309")
_AMBER_SOFT = colors.HexColor("#FFFBEB")
_AMBER_BORDER = colors.HexColor("#FDE68A")
_SLATE_TEXT = colors.HexColor("#1E293B")
_SLATE_SEC = colors.HexColor("#475569")
_SLATE_MUTED = colors.HexColor("#64748B")
_BORDER = colors.HexColor("#CBD5E1")
_BG_SUBTLE = colors.HexColor("#F8FAFC")
_WHITE = colors.white


class MetricStatsInput(BaseModel):
    """Descriptive statistics for a single kinematic angle metric."""

    model_config = ConfigDict(extra="ignore")

    valid_count: int = Field(ge=0)
    min_deg: float | None = None
    max_deg: float | None = None
    mean_deg: float | None = None


class MetricFeedbackInput(BaseModel):
    """Metric feedback entry matching FeedbackEngine output."""

    model_config = ConfigDict(extra="ignore")

    metric_key: str
    label: str
    valid_count: int = Field(ge=0)
    min_deg: float | None = None
    max_deg: float | None = None
    mean_deg: float | None = None
    description: str


class BilateralComparisonInput(BaseModel):
    """Left vs. right comparison summary for knee or hip."""

    model_config = ConfigDict(extra="ignore")

    joint: str
    left_valid_count: int = Field(ge=0)
    right_valid_count: int = Field(ge=0)
    min_samples_required: int = Field(ge=1)
    comparable: bool
    left_mean_deg: float | None = None
    right_mean_deg: float | None = None
    mean_difference_deg: float | None = None
    abs_mean_difference_deg: float | None = None
    description: str


class AnalysisLimitationsInput(BaseModel):
    """Explicit 2D video, phase, and visibility limitations."""

    model_config = ConfigDict(extra="ignore")

    camera_angle_2d: str
    movement_phase: str
    visibility: str


class VideoMetadataInput(BaseModel):
    """Video file and pipeline configuration metadata."""

    model_config = ConfigDict(extra="ignore")

    original_filename: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    strategy: str = "rightmost"
    confidence_threshold: float = 0.3
    min_comparison_samples: int = Field(default=3, ge=1)
    fps: float | None = None
    annotated_video_filename: str = ""
    annotated_video_path: str = ""
    annotated_video_url: str = ""


class TrackingMetricsInput(BaseModel):
    """Frame-by-frame athlete tracking summary."""

    model_config = ConfigDict(extra="ignore")

    total_frames: int = Field(ge=0)
    waiting_frames: int = Field(default=0, ge=0)
    tracked_frames: int = Field(ge=0)
    lost_frames: int = Field(default=0, ge=0)
    ordinary_lost_frames: int = Field(default=0, ge=0)
    likely_boundary_exit_frames: int = Field(default=0, ge=0)
    tracking_percentage: float = 0.0
    boundary_exit_note: str = ""
    fps: float | None = None


class MovementStatisticsInput(BaseModel):
    """Aggregate joint and trunk angle statistics."""

    model_config = ConfigDict(extra="ignore")

    total_frames: int = Field(ge=0)
    frames_with_any_metric: int = Field(ge=0)
    left_knee_angle_deg: MetricStatsInput
    right_knee_angle_deg: MetricStatsInput
    left_hip_angle_deg: MetricStatsInput
    right_hip_angle_deg: MetricStatsInput
    trunk_inclination_deg: MetricStatsInput


class FeedbackPayloadInput(BaseModel):
    """Structured neutral feedback output."""

    model_config = ConfigDict(extra="ignore")

    total_frames: int = Field(ge=0)
    frames_with_any_metric: int = Field(ge=0)
    min_comparison_samples: int = Field(default=3, ge=1)
    left_knee: MetricFeedbackInput
    right_knee: MetricFeedbackInput
    left_hip: MetricFeedbackInput
    right_hip: MetricFeedbackInput
    trunk: MetricFeedbackInput
    knee_comparison: BilateralComparisonInput
    hip_comparison: BilateralComparisonInput
    limitations: AnalysisLimitationsInput
    summary_text: str = ""


class ProcessingTelemetryInput(BaseModel):
    """Runtime execution timing and hardware details."""

    model_config = ConfigDict(extra="ignore")

    total_time_sec: float | None = None
    video_tracking_sec: float | None = None
    inference_sec: float | None = None
    kinematics_sec: float | None = None
    feedback_sec: float | None = None
    effective_fps: float | None = None
    det_calls: int | None = None
    pose_calls: int | None = None
    execution_device: str = "cpu"
    execution_provider: str = "CPUExecutionProvider"
    video_codec: str | None = None
    model_reused: bool | None = None


class PreviousSessionInput(BaseModel):
    """Compact summary of an earlier completed session for longitudinal comparison."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = ""
    analyzed_at: str = ""
    original_filename: str = ""
    total_frames: int = Field(default=0, ge=0)
    tracked_frames: int = Field(default=0, ge=0)
    frames_with_any_metric: int = Field(default=0, ge=0)
    tracking_percentage: float | None = None
    left_knee_mean_deg: float | None = None
    right_knee_mean_deg: float | None = None
    left_hip_mean_deg: float | None = None
    right_hip_mean_deg: float | None = None
    trunk_mean_deg: float | None = None


class AthleteReportRequest(BaseModel):
    """Payload accepted by POST /report/pdf (matches AnalyzeResponse + optional history)."""

    model_config = ConfigDict(extra="ignore")

    status: str = "completed"
    analyzed_at: str | None = None
    video: VideoMetadataInput
    tracking: TrackingMetricsInput
    movement_statistics: MovementStatisticsInput
    feedback: FeedbackPayloadInput
    processing: ProcessingTelemetryInput | None = None
    previous_sessions: list[PreviousSessionInput] = Field(default_factory=list)


def build_report_filename(original_filename: str) -> str:
    """Create a safe downloadable PDF filename derived from the source video name."""
    raw_stem = Path(original_filename).stem
    cleaned = _SAFE_STEM_PATTERN.sub("_", raw_stem).strip("_")
    stem = (cleaned or "athlete_session")[:56]
    return f"{stem}_performance_report.pdf"


def _is_finite(value: float | None) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def _fmt_deg(value: float | None) -> str:
    if not _is_finite(value):
        return "N/A"
    return f"{float(value):.2f}°"


def _fmt_signed_deg(value: float | None) -> str:
    if not _is_finite(value):
        return "N/A"
    val = float(value)
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}°"


def _fmt_pct(value: float | None) -> str:
    if not _is_finite(value):
        return "N/A"
    return f"{float(value):.2f}%"


def _fmt_fps(value: float | None) -> str:
    if not _is_finite(value) or float(value) <= 0.0:
        return "Unavailable"
    return f"{float(value):.2f} fps"


def _fmt_duration(total_frames: int, fps: float | None) -> str:
    if total_frames <= 0 or not _is_finite(fps) or float(fps) <= 0.0:
        return "Unavailable"
    seconds = float(total_frames) / float(fps)
    if seconds >= 60.0:
        mins = int(seconds // 60)
        rem = seconds - mins * 60
        return f"{seconds:.2f} s ({mins}m {rem:.1f}s)"
    return f"{seconds:.2f} s"


def _fmt_analysis_date(raw_iso: str | None) -> str:
    if raw_iso and raw_iso.strip():
        try:
            dt = datetime.fromisoformat(raw_iso.strip().replace("Z", "+00:00"))
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return raw_iso.strip()[:32]
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_device(processing: ProcessingTelemetryInput | None) -> str:
    if processing is None:
        return "Not reported"
    device = (processing.execution_device or "cpu").upper()
    provider = processing.execution_provider or "CPUExecutionProvider"
    return f"{device} ({provider})"


def _fmt_processing_time(processing: ProcessingTelemetryInput | None) -> str:
    if processing is None or not _is_finite(processing.total_time_sec):
        return "Not reported"
    base = f"{float(processing.total_time_sec):.2f} s"
    if _is_finite(processing.effective_fps) and float(processing.effective_fps) > 0:
        base += f" ({float(processing.effective_fps):.1f} eff. fps)"
    return base


def _trackable_frames(tracking: TrackingMetricsInput) -> int:
    return max(
        0,
        tracking.total_frames
        - tracking.waiting_frames
        - tracking.likely_boundary_exit_frames,
    )


def _metric_range_text(metric: MetricFeedbackInput) -> str:
    if metric.valid_count == 0 or not _is_finite(metric.min_deg) or not _is_finite(metric.max_deg):
        return "N/A"
    spread = float(metric.max_deg) - float(metric.min_deg)
    return f"{spread:.2f}°"


def _escape(text: str) -> str:
    return escape(str(text), quote=False)


class _NumberedCanvas(canvas.Canvas):
    """Canvas that stamps 'Page X of Y' onto content pages (pages 2..N)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for idx, state in enumerate(self._saved_page_states, start=1):
            self.__dict__.update(state)
            if idx > 1:
                self._draw_page_number(idx, total_pages)
            super().showPage()
        super().save()

    def _draw_page_number(self, page_num: int, total_pages: int) -> None:
        page_w, _ = A4
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(_SLATE_MUTED)
        self.drawRightString(
            page_w - 16 * mm,
            11.5 * mm,
            f"Page {page_num} of {total_pages}",
        )
        self.restoreState()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle(
            "CoverKicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=_SKY_LIGHT,
            spaceAfter=4,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=28,
            textColor=_WHITE,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "cover_subtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15.5,
            textColor=colors.HexColor("#CBD5E1"),
        ),
        "section_heading": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=_NAVY,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "subsection_heading": ParagraphStyle(
            "SubsectionHeading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=_SKY,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.8,
            textColor=_SLATE_TEXT,
            spaceAfter=5,
        ),
        "body_small": ParagraphStyle(
            "BodySmall",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.7,
            leading=12.4,
            textColor=_SLATE_SEC,
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.4,
            textColor=_SLATE_TEXT,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=4,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11,
            textColor=_WHITE,
        ),
        "table_header_right": ParagraphStyle(
            "TableHeaderRight",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11,
            textColor=_WHITE,
            alignment=TA_RIGHT,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.8,
            textColor=_SLATE_TEXT,
            splitLongWords=1,
        ),
        "table_cell_bold": ParagraphStyle(
            "TableCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.6,
            leading=11.8,
            textColor=_NAVY,
            splitLongWords=1,
        ),
        "table_cell_right": ParagraphStyle(
            "TableCellRight",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.8,
            textColor=_SLATE_TEXT,
            alignment=TA_RIGHT,
        ),
        "callout_title": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=_NAVY,
            spaceAfter=3,
        ),
        "callout_body": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.9,
            leading=12.8,
            textColor=_SLATE_TEXT,
        ),
    }


def _make_section_banner(
    title: str,
    styles: dict[str, ParagraphStyle],
    usable_width: float,
) -> Table:
    """Create a clean section header with a sky-blue accent bar."""
    tbl = Table(
        [[Paragraph(_escape(title), styles["section_heading"])]],
        colWidths=[usable_width],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 1.2, _SKY_BORDER),
            ]
        )
    )
    return tbl


def _make_callout_box(
    title: str,
    body_paragraphs: list[str],
    *,
    bg_color: colors.Color,
    border_color: colors.Color,
    accent_color: colors.Color,
    styles: dict[str, ParagraphStyle],
    usable_width: float,
) -> Table:
    """Render a bordered callout card that wraps cleanly without overflow."""
    inner: list[Any] = [Paragraph(_escape(title), styles["callout_title"])]
    for item in body_paragraphs:
        inner.append(Paragraph(item, styles["callout_body"]))
    tbl = Table([[inner]], colWidths=[usable_width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("BOX", (0, 0), (-1, -1), 0.75, border_color),
                ("LINEBEFORE", (0, 0), (0, -1), 3.2, accent_color),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _create_joint_range_chart(
    metrics: list[MetricFeedbackInput],
    width: float = 500.0,
) -> Drawing:
    """Create a crisp vector chart displaying Min-Max ranges and Mean markers (0-180 deg)."""
    height = 190.0
    drawing = Drawing(width, height)

    # Background card
    drawing.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=6,
            ry=6,
            fillColor=_BG_SUBTLE,
            strokeColor=_BORDER,
            strokeWidth=0.75,
        )
    )

    # Chart title & legend
    drawing.add(
        String(
            12,
            height - 18,
            "Joint & Trunk Angle Distribution (0°–180° Scale)",
            fontName="Helvetica-Bold",
            fontSize=9.5,
            fillColor=_NAVY,
        )
    )

    # Legend on top right
    drawing.add(
        Rect(width - 210, height - 20, 12, 7, rx=2, ry=2, fillColor=_SKY_BORDER, strokeColor=_SKY, strokeWidth=0.6)
    )
    drawing.add(
        String(width - 194, height - 19, "Min–Max Range", fontName="Helvetica", fontSize=7.5, fillColor=_SLATE_SEC)
    )
    drawing.add(Circle(width - 110, height - 16.5, 3.3, fillColor=_NAVY, strokeColor=_WHITE, strokeWidth=0.6))
    drawing.add(
        String(width - 103, height - 19, "Observed Mean", fontName="Helvetica", fontSize=7.5, fillColor=_SLATE_SEC)
    )

    label_x = 12.0
    plot_x0 = 112.0
    plot_x1 = width - 138.0
    plot_w = plot_x1 - plot_x0
    axis_y = 26.0
    top_row_y = height - 46.0
    row_step = 25.0

    # Vertical grid lines every 30 degrees
    for deg in (0, 30, 60, 90, 120, 150, 180):
        gx = plot_x0 + (deg / 180.0) * plot_w
        drawing.add(
            Line(
                gx,
                axis_y,
                gx,
                top_row_y + 10,
                strokeColor=colors.HexColor("#E2E8F0"),
                strokeWidth=0.7,
            )
        )
        drawing.add(
            String(
                gx - (4 if deg >= 100 else 3 if deg >= 10 else 2),
                axis_y - 11,
                f"{deg}°",
                fontName="Helvetica",
                fontSize=7.2,
                fillColor=_SLATE_MUTED,
            )
        )

    # Bottom axis baseline
    drawing.add(Line(plot_x0, axis_y, plot_x1, axis_y, strokeColor=_BORDER, strokeWidth=0.9))

    for idx, metric in enumerate(metrics):
        cy = top_row_y - idx * row_step
        drawing.add(
            String(
                label_x,
                cy - 3,
                metric.label,
                fontName="Helvetica-Bold",
                fontSize=8.2,
                fillColor=_SLATE_TEXT,
            )
        )

        # Base track
        drawing.add(
            Rect(
                plot_x0,
                cy - 4,
                plot_w,
                8,
                rx=4,
                ry=4,
                fillColor=colors.HexColor("#E2E8F0"),
                strokeColor=None,
            )
        )

        has_valid = (
            metric.valid_count > 0
            and _is_finite(metric.min_deg)
            and _is_finite(metric.max_deg)
            and _is_finite(metric.mean_deg)
        )

        if has_valid:
            min_v = max(0.0, min(180.0, float(metric.min_deg)))
            max_v = max(0.0, min(180.0, float(metric.max_deg)))
            mean_v = max(0.0, min(180.0, float(metric.mean_deg)))
            x_min = plot_x0 + (min_v / 180.0) * plot_w
            x_max = plot_x0 + (max_v / 180.0) * plot_w
            x_mean = plot_x0 + (mean_v / 180.0) * plot_w
            span_w = max(4.0, x_max - x_min)

            drawing.add(
                Rect(
                    x_min,
                    cy - 4,
                    span_w,
                    8,
                    rx=4,
                    ry=4,
                    fillColor=colors.HexColor("#7DD3FC"),
                    strokeColor=_SKY,
                    strokeWidth=0.75,
                )
            )
            drawing.add(
                Circle(
                    x_mean,
                    cy,
                    4.2,
                    fillColor=_NAVY,
                    strokeColor=_WHITE,
                    strokeWidth=0.9,
                )
            )
            summary_label = (
                f"Mean {mean_v:.1f}° ({min_v:.1f}°–{max_v:.1f}°, n={metric.valid_count})"
            )
            drawing.add(
                String(
                    plot_x1 + 8,
                    cy - 3,
                    summary_label,
                    fontName="Helvetica",
                    fontSize=7.5,
                    fillColor=_SLATE_TEXT,
                )
            )
        else:
            drawing.add(
                String(
                    plot_x1 + 8,
                    cy - 3,
                    "Unavailable (0 valid)",
                    fontName="Helvetica-Oblique",
                    fontSize=7.5,
                    fillColor=_SLATE_MUTED,
                )
            )

    return drawing


def _create_bilateral_comparison_chart(
    knee_comp: BilateralComparisonInput,
    hip_comp: BilateralComparisonInput,
    width: float = 500.0,
) -> Drawing:
    """Create a horizontal Left vs. Right mean comparison chart gated by sample counts."""
    height = 152.0
    drawing = Drawing(width, height)

    drawing.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=6,
            ry=6,
            fillColor=_BG_SUBTLE,
            strokeColor=_BORDER,
            strokeWidth=0.75,
        )
    )
    drawing.add(
        String(
            12,
            height - 18,
            "Left vs. Right Mean Angle Comparison",
            fontName="Helvetica-Bold",
            fontSize=9.5,
            fillColor=_NAVY,
        )
    )

    # Legend
    drawing.add(Rect(width - 155, height - 20, 10, 7, rx=2, ry=2, fillColor=_SKY, strokeColor=None))
    drawing.add(String(width - 141, height - 19, "Left Mean", fontName="Helvetica", fontSize=7.5, fillColor=_SLATE_SEC))
    drawing.add(Rect(width - 84, height - 20, 10, 7, rx=2, ry=2, fillColor=_SKY_LIGHT, strokeColor=None))
    drawing.add(String(width - 70, height - 19, "Right Mean", fontName="Helvetica", fontSize=7.5, fillColor=_SLATE_SEC))

    plot_x0 = 112.0
    plot_x1 = width - 138.0
    plot_w = plot_x1 - plot_x0
    axis_y = 24.0

    for deg in (0, 45, 90, 135, 180):
        gx = plot_x0 + (deg / 180.0) * plot_w
        drawing.add(
            Line(
                gx,
                axis_y,
                gx,
                height - 34,
                strokeColor=colors.HexColor("#E2E8F0"),
                strokeWidth=0.7,
            )
        )
        drawing.add(
            String(
                gx - (4 if deg >= 100 else 3 if deg >= 10 else 2),
                axis_y - 11,
                f"{deg}°",
                fontName="Helvetica",
                fontSize=7.2,
                fillColor=_SLATE_MUTED,
            )
        )

    drawing.add(Line(plot_x0, axis_y, plot_x1, axis_y, strokeColor=_BORDER, strokeWidth=0.9))

    groups = [
        ("Knee Joint", knee_comp, height - 52.0),
        ("Hip Joint", hip_comp, height - 102.0),
    ]

    for title, comp, top_y in groups:
        drawing.add(
            String(
                12,
                top_y - 7,
                title,
                fontName="Helvetica-Bold",
                fontSize=8.6,
                fillColor=_NAVY,
            )
        )
        drawing.add(
            String(
                12,
                top_y - 19,
                f"Samples: L={comp.left_valid_count}, R={comp.right_valid_count}",
                fontName="Helvetica",
                fontSize=7.2,
                fillColor=_SLATE_MUTED,
            )
        )

        if comp.comparable and _is_finite(comp.left_mean_deg) and _is_finite(comp.right_mean_deg):
            left_v = max(0.0, min(180.0, float(comp.left_mean_deg)))
            right_v = max(0.0, min(180.0, float(comp.right_mean_deg)))
            left_w = max(2.0, (left_v / 180.0) * plot_w)
            right_w = max(2.0, (right_v / 180.0) * plot_w)

            # Left bar
            drawing.add(Rect(plot_x0, top_y - 6, plot_w, 9, rx=3, ry=3, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None))
            drawing.add(Rect(plot_x0, top_y - 6, left_w, 9, rx=3, ry=3, fillColor=_SKY, strokeColor=None))
            drawing.add(String(plot_x1 + 8, top_y - 4.5, f"L: {left_v:.2f}°", fontName="Helvetica-Bold", fontSize=7.6, fillColor=_SLATE_TEXT))

            # Right bar
            drawing.add(Rect(plot_x0, top_y - 21, plot_w, 9, rx=3, ry=3, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None))
            drawing.add(Rect(plot_x0, top_y - 21, right_w, 9, rx=3, ry=3, fillColor=_SKY_LIGHT, strokeColor=None))
            drawing.add(String(plot_x1 + 8, top_y - 19.5, f"R: {right_v:.2f}°", fontName="Helvetica-Bold", fontSize=7.6, fillColor=_SLATE_TEXT))

            if _is_finite(comp.abs_mean_difference_deg):
                drawing.add(
                    String(
                        plot_x1 + 66,
                        top_y - 12,
                        f"|Δ| {float(comp.abs_mean_difference_deg):.2f}°",
                        fontName="Helvetica",
                        fontSize=7.5,
                        fillColor=_SKY,
                    )
                )
        else:
            drawing.add(
                Rect(
                    plot_x0,
                    top_y - 18,
                    plot_w,
                    18,
                    rx=4,
                    ry=4,
                    fillColor=colors.HexColor("#F1F5F9"),
                    strokeColor=_BORDER,
                    strokeWidth=0.6,
                    strokeDashArray=[3, 2],
                )
            )
            drawing.add(
                String(
                    plot_x0 + 8,
                    top_y - 12,
                    f"Comparison gated (requires >= {comp.min_samples_required} valid samples/side)",
                    fontName="Helvetica-Oblique",
                    fontSize=7.5,
                    fillColor=_SLATE_MUTED,
                )
            )
            drawing.add(
                String(
                    plot_x1 + 8,
                    top_y - 12,
                    "Not comparable",
                    fontName="Helvetica-Oblique",
                    fontSize=7.5,
                    fillColor=_SLATE_MUTED,
                )
            )

    return drawing


def _build_positive_observations(report: AthleteReportRequest) -> list[tuple[str, str]]:
    """Build strictly evidence-backed positive observations from measured values."""
    tracking = report.tracking
    feedback = report.feedback
    trackable = _trackable_frames(tracking)
    observations: list[tuple[str, str]] = []

    if tracking.tracked_frames > 0 and trackable > 0:
        if tracking.tracking_percentage >= 80.0:
            observations.append(
                (
                    "Consistent Target Athlete Tracking",
                    (
                        f"The system tracked the target athlete across {tracking.tracked_frames} of "
                        f"{trackable} trackable frames ({tracking.tracking_percentage:.2f}% in-frame coverage), "
                        "providing a reliable sequence of pose detections for angle extraction."
                    ),
                )
            )
        elif tracking.tracking_percentage >= 50.0:
            observations.append(
                (
                    "Usable Partial Tracking Sequence",
                    (
                        f"The target athlete was tracked in {tracking.tracked_frames} of {trackable} trackable "
                        f"frames ({tracking.tracking_percentage:.2f}%), capturing measurable movement segments "
                        "even with intermittent tracking gaps."
                    ),
                )
            )

    if feedback.frames_with_any_metric > 0:
        observations.append(
            (
                "Valid Joint & Trunk Angle Extraction",
                (
                    f"At least one confidence-filtered angle measurement was extracted in "
                    f"{feedback.frames_with_any_metric} of {feedback.total_frames} video frames "
                    f"(confidence threshold {report.video.confidence_threshold:.2f})."
                ),
            )
        )

    all_metrics = [
        feedback.left_knee,
        feedback.right_knee,
        feedback.left_hip,
        feedback.right_hip,
        feedback.trunk,
    ]
    min_req = feedback.min_comparison_samples
    if all(m.valid_count >= min_req for m in all_metrics):
        observations.append(
            (
                "Complete Five-Metric Sample Coverage",
                (
                    f"All five tracked measurements (left/right knee, left/right hip, and trunk inclination) "
                    f"met or exceeded the minimum {min_req}-sample threshold, allowing descriptive statistics "
                    "across the full lower-body and torso set."
                ),
            )
        )

    if (
        feedback.knee_comparison.comparable
        and _is_finite(feedback.knee_comparison.abs_mean_difference_deg)
        and float(feedback.knee_comparison.abs_mean_difference_deg) <= 5.0
    ):
        observations.append(
            (
                "Close Measured Left vs. Right Knee Averages",
                (
                    f"Average knee angles were closely aligned across the captured frames "
                    f"(Left mean {_fmt_deg(feedback.knee_comparison.left_mean_deg)}, "
                    f"Right mean {_fmt_deg(feedback.knee_comparison.right_mean_deg)}, "
                    f"absolute difference {_fmt_deg(feedback.knee_comparison.abs_mean_difference_deg)}). "
                    "This reflects average 2D readings across the recorded clip."
                ),
            )
        )

    if (
        feedback.hip_comparison.comparable
        and _is_finite(feedback.hip_comparison.abs_mean_difference_deg)
        and float(feedback.hip_comparison.abs_mean_difference_deg) <= 5.0
    ):
        observations.append(
            (
                "Close Measured Left vs. Right Hip Averages",
                (
                    f"Average hip angles showed a small left-right difference across captured frames "
                    f"(Left mean {_fmt_deg(feedback.hip_comparison.left_mean_deg)}, "
                    f"Right mean {_fmt_deg(feedback.hip_comparison.right_mean_deg)}, "
                    f"absolute difference {_fmt_deg(feedback.hip_comparison.abs_mean_difference_deg)})."
                ),
            )
        )

    if feedback.trunk.valid_count >= min_req and _is_finite(feedback.trunk.mean_deg):
        observations.append(
            (
                "Measurable Upper-Body Trunk Baseline",
                (
                    f"Trunk inclination was recorded across {feedback.trunk.valid_count} valid frames "
                    f"(mean {_fmt_deg(feedback.trunk.mean_deg)}, range {_fmt_deg(feedback.trunk.min_deg)} to "
                    f"{_fmt_deg(feedback.trunk.max_deg)}), giving a clear 2D reference for torso lean in this session."
                ),
            )
        )

    if not observations:
        observations.append(
            (
                "Pipeline Execution Completed",
                (
                    "The uploaded video was successfully decoded and processed without errors, though "
                    "tracked frames or confidence-filtered keypoints were too limited in this recording to "
                    "confirm positive movement patterns."
                ),
            )
        )

    return observations


def _build_attention_items(report: AthleteReportRequest) -> list[tuple[str, str]]:
    """Explain bilateral knee/hip readings, trunk inclination, and visibility gaps neutrally."""
    tracking = report.tracking
    feedback = report.feedback
    items: list[tuple[str, str]] = []

    # 1. Knee left/right explanation
    kc = feedback.knee_comparison
    if kc.comparable and _is_finite(kc.abs_mean_difference_deg):
        abs_diff = float(kc.abs_mean_difference_deg)
        diff_note = (
            f"Left knee mean was {_fmt_deg(kc.left_mean_deg)} and right knee mean was "
            f"{_fmt_deg(kc.right_mean_deg)}, giving an absolute difference of {abs_diff:.2f}° "
            f"(Left − Right: {_fmt_signed_deg(kc.mean_difference_deg)})."
        )
        if abs_diff > 5.0:
            items.append(
                (
                    "Measured Left/Right Knee Difference (Observation, Not Confirmed Technique Fault)",
                    (
                        f"{diff_note} In simple terms, one knee appeared more bent on average than the other "
                        "during the recorded frames. Because this tool aggregates all frames without separating "
                        "ground-contact from swing phases, and 2D camera angle can affect the far leg, this "
                        "measurement is an observation to review on video rather than a confirmed technique flaw."
                    ),
                )
            )
        else:
            items.append(
                (
                    "Left/Right Knee Measurements",
                    (
                        f"{diff_note} The average difference between sides was small ({abs_diff:.2f}°) across "
                        f"{kc.left_valid_count} left and {kc.right_valid_count} right valid samples."
                    ),
                )
            )
    else:
        items.append(
            (
                "Left/Right Knee Comparison Unavailable",
                (
                    f"Knee side-to-side comparison was not computed because at least one side had fewer than "
                    f"{kc.min_samples_required} valid samples (Left: {kc.left_valid_count}, Right: "
                    f"{kc.right_valid_count}). In side-view running clips, the leg farther from the camera is "
                    "often partially hidden by the near leg."
                ),
            )
        )

    # 2. Hip left/right explanation
    hc = feedback.hip_comparison
    if hc.comparable and _is_finite(hc.abs_mean_difference_deg):
        abs_diff = float(hc.abs_mean_difference_deg)
        diff_note = (
            f"Left hip mean was {_fmt_deg(hc.left_mean_deg)} and right hip mean was "
            f"{_fmt_deg(hc.right_mean_deg)}, with an absolute difference of {abs_diff:.2f}° "
            f"(Left − Right: {_fmt_signed_deg(hc.mean_difference_deg)})."
        )
        if abs_diff > 5.0:
            items.append(
                (
                    "Measured Left/Right Hip Difference (Observation, Not Confirmed Technique Fault)",
                    (
                        f"{diff_note} This indicates a measurable difference in average thigh-to-torso angle "
                        "across the captured frames. Different frame counts per stride phase or side-camera "
                        "occlusion can cause apparent differences, so check the annotated video before treating "
                        "this as a mechanical asymmetry."
                    ),
                )
            )
        else:
            items.append(
                (
                    "Left/Right Hip Measurements",
                    (
                        f"{diff_note} Both sides showed close average hip angles across "
                        f"{hc.left_valid_count} left and {hc.right_valid_count} right valid samples."
                    ),
                )
            )
    else:
        items.append(
            (
                "Left/Right Hip Comparison Unavailable",
                (
                    f"Hip side-to-side comparison was gated because it requires at least "
                    f"{hc.min_samples_required} valid samples per side (Left: {hc.left_valid_count}, "
                    f"Right: {hc.right_valid_count}). Improving shoulder, hip, or knee visibility on the far "
                    "side can unlock this comparison in future clips."
                ),
            )
        )

    # 3. Trunk inclination explanation
    trunk = feedback.trunk
    if trunk.valid_count > 0 and _is_finite(trunk.mean_deg):
        spread = float(trunk.max_deg) - float(trunk.min_deg)
        trunk_text = (
            f"Trunk inclination averaged {_fmt_deg(trunk.mean_deg)} across {trunk.valid_count} valid samples "
            f"(ranging from {_fmt_deg(trunk.min_deg)} to {_fmt_deg(trunk.max_deg)}, spread {spread:.2f}°), "
            "where 0° represents a completely vertical torso in the 2D image. "
        )
        if spread >= 15.0:
            trunk_text += (
                "The relatively wide min-to-max spread shows noticeable variation in apparent torso angle "
                "across the clip, which can reflect acceleration, stride oscillation, or camera perspective "
                "rather than a confirmed posture issue."
            )
        else:
            trunk_text += (
                "Remember that 2D trunk readings reflect both actual torso lean and camera tilt or oblique "
                "viewing angles, so interpret this alongside the video replay."
            )
        items.append(("Trunk Inclination Observation", trunk_text))
    else:
        items.append(
            (
                "Trunk Inclination Unavailable",
                (
                    "No valid trunk inclination samples met the confidence threshold. Ensure the runner's "
                    "shoulders and hips remain clearly visible within the frame."
                ),
            )
        )

    # 4. Coverage / tracking loss gaps
    trackable = _trackable_frames(tracking)
    if tracking.ordinary_lost_frames > 0 or (trackable > 0 and tracking.tracking_percentage < 80.0):
        items.append(
            (
                "Tracking & Visibility Gaps",
                (
                    f"{tracking.ordinary_lost_frames} ordinary lost frame(s) occurred during the trackable "
                    f"window (in-frame coverage: {tracking.tracking_percentage:.2f}%). "
                    f"{tracking.boundary_exit_note}"
                ).strip(),
            )
        )

    return items


def _build_personalized_suggestions(
    report: AthleteReportRequest,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return (measurement_specific_items, general_advice_items) as (title, action, why)."""
    feedback = report.feedback
    tracking = report.tracking
    specific: list[tuple[str, str, str]] = []

    kc = feedback.knee_comparison
    hc = feedback.hip_comparison

    if (
        (kc.comparable and _is_finite(kc.abs_mean_difference_deg) and float(kc.abs_mean_difference_deg) > 5.0)
        or (hc.comparable and _is_finite(hc.abs_mean_difference_deg) and float(hc.abs_mean_difference_deg) > 5.0)
    ):
        specific.append(
            (
                "Observation-Linked Coordination & Single-Leg Control",
                (
                    "Include controlled unilateral drills such as A-marches, single-leg balance holds (20–30 s), "
                    "and bodyweight split squats or step-ups, and film one clip from the left side and one from "
                    "the right side."
                ),
                (
                    "Why this may help: Because your measured left and right average joint angles differed by more "
                    "than 5° in this 2D clip, filming both sides verifies whether the difference is consistent "
                    "across strides, while single-leg exercises support even left/right coordination."
                ),
            )
        )

    trackable = _trackable_frames(tracking)
    if (
        not kc.comparable
        or not hc.comparable
        or (trackable > 0 and feedback.frames_with_any_metric < max(3, trackable // 2))
        or tracking.tracking_percentage < 80.0
    ):
        specific.append(
            (
                "Camera Framing & Visibility Improvement for Future Clips",
                (
                    "Record from a steady tripod positioned perpendicular (90°) to the running lane in bright, "
                    "even lighting, leaving full-body margin at both edges of the frame."
                ),
                (
                    "Why this may help: One or more metrics or bilateral comparisons had limited valid samples "
                    "in this session. Clearer side-profile framing keeps far-side landmarks visible and "
                    "increases valid measurement counts."
                ),
            )
        )

    non_active_frames = tracking.waiting_frames + tracking.likely_boundary_exit_frames
    if tracking.total_frames > 0 and non_active_frames > tracking.total_frames * 0.4:
        specific.append(
            (
                "Clip Timing & Active-Pass Framing",
                (
                    "Trim future recordings closer to when the runner enters and crosses the central camera view, "
                    "or step the camera slightly farther back to capture more complete strides."
                ),
                (
                    f"Why this may help: {tracking.waiting_frames} pre-entry waiting frame(s) and "
                    f"{tracking.likely_boundary_exit_frames} boundary-exit frame(s) occurred outside the active "
                    "tracking window; capturing more full in-frame strides increases the sample size."
                ),
            )
        )

    if feedback.trunk.valid_count > 0 and _is_finite(feedback.trunk.mean_deg):
        mean_trunk = float(feedback.trunk.mean_deg)
        spread = float(feedback.trunk.max_deg) - float(feedback.trunk.min_deg)
        if spread >= 15.0 or mean_trunk >= 15.0 or mean_trunk <= 3.0:
            specific.append(
                (
                    "Posture-Awareness & Core Stability Practice",
                    (
                        "Practice wall-march posture drills (maintaining a straight line from ankle through hip "
                        "to shoulder) along with front planks and dead-bug exercises."
                    ),
                    (
                        f"Why this may help: Your measured trunk inclination averaged {mean_trunk:.2f}° with a "
                        f"{spread:.2f}° range across frames. Core stability helps runners maintain steady torso "
                        "control across strides when interpreted alongside video review."
                    ),
                )
            )

    if not specific:
        specific.append(
            (
                "Maintain Consistent Capture Setup for Repeat Comparison",
                (
                    "Keep the same camera height, distance, and perpendicular lane angle when recording "
                    "your next session so new measurements stay directly comparable to today's baseline."
                ),
                (
                    "Why this may help: Your current clip achieved solid coverage across tracked metrics; "
                    "standardizing recording conditions lets future sessions highlight genuine changes in your "
                    "movement averages."
                ),
            )
        )

    general: list[tuple[str, str, str]] = [
        (
            "Running Drills (Technique Practice)",
            "A-marches, A-skips, ankling (light quick foot contacts), and 2–3 relaxed 40–60 m stride pickups.",
            "Why it helps: Reinforces upright posture, rhythmic knee drive, and smooth ground contact timing without high fatigue.",
        ),
        (
            "Lower-Body & Core Strength",
            "Bodyweight squats, reverse lunges or split squats, glute bridges, single-leg calf raises, and side planks (2x/week).",
            "Why it helps: Builds general muscular endurance and stability around the ankles, knees, hips, and trunk.",
        ),
        (
            "Mobility Exercises",
            "Dynamic leg swings (front-to-back and side-to-side), kneeling hip-flexor stretches, and ankle knee-to-wall rocks.",
            "Why it helps: Supports comfortable hip extension and ankle range of motion before and after running sessions.",
        ),
    ]

    return specific, general


def _build_progress_section(
    report: AthleteReportRequest,
    styles: dict[str, ParagraphStyle],
    usable_width: float,
) -> list[Any]:
    """Render Section 8 comparing current session against actual prior sessions (or baseline note)."""
    elements: list[Any] = [
        _make_section_banner("8. Progress Tracking", styles, usable_width),
        Spacer(1, 5),
    ]

    current_id = report.video.annotated_video_filename or ""
    prior = [
        s
        for s in report.previous_sessions
        if not (current_id and s.session_id and s.session_id == current_id)
    ]

    if not prior:
        elements.append(
            _make_callout_box(
                "Baseline Report — No Previous Session Data Available",
                [
                    (
                        "No previous completed session records were available for comparison. This document "
                        "serves as your <b>baseline report</b>."
                    ),
                    (
                        "When you upload and analyze future videos in this application, measurable changes in "
                        "tracking coverage and joint/trunk averages can be compared directly against these "
                        "baseline measurements."
                    ),
                ],
                bg_color=_SKY_SOFT,
                border_color=_SKY_BORDER,
                accent_color=_SKY,
                styles=styles,
                usable_width=usable_width,
            )
        )
        return elements

    latest_prev = prior[-1]
    elements.append(
        Paragraph(
            (
                f"Found <b>{len(prior)}</b> prior recorded session(s). The table below compares your "
                f"most recent previous session (<i>{_escape(latest_prev.original_filename or 'Previous video')}</i>, "
                f"recorded {_escape(_fmt_analysis_date(latest_prev.analyzed_at))}) with the current session. "
                "Changes reflect measured 2D averages and may also be influenced by camera angle, speed, or lighting."
            ),
            styles["body"],
        )
    )

    fb = report.feedback
    rows: list[list[Any]] = [
        [
            Paragraph("Metric", styles["table_header"]),
            Paragraph("Previous Session", styles["table_header_right"]),
            Paragraph("Current Session", styles["table_header_right"]),
            Paragraph("Measured Change", styles["table_header_right"]),
        ]
    ]

    def _delta_str(curr: float | None, prev: float | None, unit: str = "°") -> str:
        if not _is_finite(curr) or not _is_finite(prev):
            return "N/A"
        delta = float(curr) - float(prev)
        sign = "+" if delta > 0 else ""
        return f"{sign}{delta:.2f}{unit}"

    compare_specs: list[tuple[str, str, str, str]] = [
        (
            "In-Frame Coverage",
            _fmt_pct(latest_prev.tracking_percentage),
            _fmt_pct(report.tracking.tracking_percentage),
            _delta_str(report.tracking.tracking_percentage, latest_prev.tracking_percentage, " pp"),
        ),
        (
            "Left Knee Mean",
            _fmt_deg(latest_prev.left_knee_mean_deg),
            _fmt_deg(fb.left_knee.mean_deg),
            _delta_str(fb.left_knee.mean_deg, latest_prev.left_knee_mean_deg),
        ),
        (
            "Right Knee Mean",
            _fmt_deg(latest_prev.right_knee_mean_deg),
            _fmt_deg(fb.right_knee.mean_deg),
            _delta_str(fb.right_knee.mean_deg, latest_prev.right_knee_mean_deg),
        ),
        (
            "Left Hip Mean",
            _fmt_deg(latest_prev.left_hip_mean_deg),
            _fmt_deg(fb.left_hip.mean_deg),
            _delta_str(fb.left_hip.mean_deg, latest_prev.left_hip_mean_deg),
        ),
        (
            "Right Hip Mean",
            _fmt_deg(latest_prev.right_hip_mean_deg),
            _fmt_deg(fb.right_hip.mean_deg),
            _delta_str(fb.right_hip.mean_deg, latest_prev.right_hip_mean_deg),
        ),
        (
            "Trunk Inclination Mean",
            _fmt_deg(latest_prev.trunk_mean_deg),
            _fmt_deg(fb.trunk.mean_deg),
            _delta_str(fb.trunk.mean_deg, latest_prev.trunk_mean_deg),
        ),
    ]

    for label, prev_txt, curr_txt, delta_txt in compare_specs:
        rows.append(
            [
                Paragraph(_escape(label), styles["table_cell_bold"]),
                Paragraph(_escape(prev_txt), styles["table_cell_right"]),
                Paragraph(_escape(curr_txt), styles["table_cell_right"]),
                Paragraph(_escape(delta_txt), styles["table_cell_right"]),
            ]
        )

    col_widths = [usable_width * 0.34, usable_width * 0.22, usable_width * 0.22, usable_width * 0.22]
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, _BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(table)
    return elements


def generate_athlete_pdf_report(
    payload: AthleteReportRequest | dict[str, Any],
) -> bytes:
    """Generate an athlete-friendly A4 PDF performance report from an analysis result."""
    report = (
        payload
        if isinstance(payload, AthleteReportRequest)
        else AthleteReportRequest.model_validate(payload)
    )

    buffer = BytesIO()
    page_w, page_h = A4
    margin_lr = 16 * mm
    margin_top = 20 * mm
    margin_bottom = 18 * mm
    usable_width = page_w - 2 * margin_lr

    styles = _build_styles()
    analyzed_display = _fmt_analysis_date(report.analyzed_at)
    fps_value = (
        report.tracking.fps
        if _is_finite(report.tracking.fps) and float(report.tracking.fps) > 0
        else report.video.fps
    )
    duration_display = _fmt_duration(report.tracking.total_frames, fps_value)
    fps_display = _fmt_fps(fps_value)
    trackable = _trackable_frames(report.tracking)

    def _draw_cover_bg(c: canvas.Canvas, _doc: BaseDocTemplate) -> None:
        c.saveState()
        # Top navy hero band
        c.setFillColor(_NAVY)
        c.rect(0, page_h - 68 * mm, page_w, 68 * mm, stroke=0, fill=1)
        # Sky accent stripe
        c.setFillColor(_SKY)
        c.rect(0, page_h - 71 * mm, page_w, 3 * mm, stroke=0, fill=1)
        # Cover bottom disclaimer bar
        c.setStrokeColor(_BORDER)
        c.setLineWidth(0.6)
        c.line(margin_lr, 18 * mm, page_w - margin_lr, 18 * mm)
        c.setFont("Helvetica", 8)
        c.setFillColor(_SLATE_MUTED)
        c.drawString(
            margin_lr,
            12 * mm,
            f"{PROJECT_NAME} — Educational & Coaching-Support Prototype (Not a Medical Diagnostic System)",
        )
        c.restoreState()

    def _draw_content_chrome(c: canvas.Canvas, _doc: BaseDocTemplate) -> None:
        c.saveState()
        # Header line & text
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(_NAVY)
        c.drawString(margin_lr, page_h - 13 * mm, PROJECT_NAME)
        c.setFont("Helvetica", 8.0)
        c.setFillColor(_SLATE_MUTED)
        short_name = report.video.original_filename
        if len(short_name) > 42:
            short_name = short_name[:39] + "..."
        c.drawRightString(
            page_w - margin_lr,
            page_h - 13 * mm,
            f"Athlete Performance Report | {short_name}",
        )
        c.setStrokeColor(_BORDER)
        c.setLineWidth(0.6)
        c.line(margin_lr, page_h - 15.5 * mm, page_w - margin_lr, page_h - 15.5 * mm)

        # Footer line & text (Page X of Y stamped by _NumberedCanvas)
        c.line(margin_lr, 16 * mm, page_w - margin_lr, 16 * mm)
        c.setFont("Helvetica", 7.8)
        c.setFillColor(_SLATE_MUTED)
        c.drawString(
            margin_lr,
            11.5 * mm,
            "Educational & Coaching-Support Prototype — Not a Medical Diagnostic System",
        )
        c.restoreState()

    cover_frame = Frame(
        margin_lr,
        22 * mm,
        usable_width,
        page_h - 32 * mm,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    content_frame = Frame(
        margin_lr,
        margin_bottom,
        usable_width,
        page_h - margin_top - margin_bottom,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    doc = BaseDocTemplate(
        buffer,
        pagesize=A4,
        title=f"{PROJECT_NAME} - Athlete Performance Report",
        author=PROJECT_NAME,
        subject=f"Movement analysis report for {report.video.original_filename}",
    )
    doc.addPageTemplates(
        [
            PageTemplate(id="Cover", frames=[cover_frame], onPage=_draw_cover_bg),
            PageTemplate(id="Report", frames=[content_frame], onPage=_draw_content_chrome),
        ]
    )

    story: list[Any] = []

    # ------------------------------------------------------------------
    # COVER PAGE
    # ------------------------------------------------------------------
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("ATHLETE PERFORMANCE &amp; MOVEMENT REPORT", styles["cover_kicker"]))
    story.append(Paragraph(PROJECT_NAME, styles["cover_title"]))
    story.append(
        Paragraph(
            "A clear, athlete-friendly summary of 2D pose tracking, joint and trunk angle measurements, "
            "practical movement insights, and evidence-grounded training guidance.",
            styles["cover_subtitle"],
        )
    )
    story.append(Spacer(1, 24 * mm))

    cover_meta_rows = [
        [
            Paragraph("Session Field", styles["table_header"]),
            Paragraph("Recorded Value", styles["table_header"]),
        ],
        [
            Paragraph("Video Filename", styles["table_cell_bold"]),
            Paragraph(_escape(report.video.original_filename), styles["table_cell"]),
        ],
        [
            Paragraph("Analysis Date", styles["table_cell_bold"]),
            Paragraph(_escape(analyzed_display), styles["table_cell"]),
        ],
        [
            Paragraph("Video Duration &amp; Frame Rate", styles["table_cell_bold"]),
            Paragraph(_escape(f"{duration_display} at {fps_display}"), styles["table_cell"]),
        ],
        [
            Paragraph("Frame Tracking Summary", styles["table_cell_bold"]),
            Paragraph(
                _escape(
                    f"{report.tracking.tracked_frames} tracked of {report.tracking.total_frames} total frames "
                    f"({report.tracking.tracking_percentage:.2f}% in-frame coverage across {trackable} trackable frames)"
                ),
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Frames With Valid Angles", styles["table_cell_bold"]),
            Paragraph(
                _escape(
                    f"{report.movement_statistics.frames_with_any_metric} of "
                    f"{report.movement_statistics.total_frames} frames"
                ),
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Processing Time &amp; Device", styles["table_cell_bold"]),
            Paragraph(
                _escape(f"{_fmt_processing_time(report.processing)} | {_fmt_device(report.processing)}"),
                styles["table_cell"],
            ),
        ],
    ]
    cover_meta_table = Table(
        cover_meta_rows,
        colWidths=[usable_width * 0.36, usable_width * 0.64],
    )
    cover_meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, _BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(cover_meta_table)
    story.append(Spacer(1, 10 * mm))

    story.append(
        _make_callout_box(
            "How to Read This Report",
            [
                (
                    "<b>1. Measured Facts vs. Ideas:</b> All angles (degrees), sample counts, and percentages "
                    "come directly from your uploaded video. Missing or low-confidence frames are omitted, never guessed."
                ),
                (
                    "<b>2. Simple Angle Guide:</b> <b>Knee &amp; Hip angles</b> near 180° mean a straighter limb, "
                    "while smaller angles show deeper bending. <b>Trunk inclination</b> measures forward/backward "
                    "lean relative to straight upright (0°)."
                ),
                (
                    "<b>3. Scope &amp; Safety:</b> This report supports general running awareness and coaching "
                    "conversations. It is an educational prototype and does not diagnose injuries or provide medical advice."
                ),
            ],
            bg_color=_SKY_SOFT,
            border_color=_SKY_BORDER,
            accent_color=_SKY,
            styles=styles,
            usable_width=usable_width,
        )
    )

    story.append(NextPageTemplate("Report"))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # SECTION 1: ATHLETE SESSION OVERVIEW
    # ------------------------------------------------------------------
    story.append(_make_section_banner("1. Athlete Session Overview", styles, usable_width))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "This overview records the technical conditions of your analyzed video clip so you know how "
            "much usable footage was captured and under what settings the measurements were computed.",
            styles["body"],
        )
    )

    overview_rows = [
        [
            Paragraph("Session Parameter", styles["table_header"]),
            Paragraph("Observed Value", styles["table_header"]),
            Paragraph("Session Parameter", styles["table_header"]),
            Paragraph("Observed Value", styles["table_header"]),
        ],
        [
            Paragraph("Analysis Date", styles["table_cell_bold"]),
            Paragraph(_escape(analyzed_display), styles["table_cell"]),
            Paragraph("Video Filename", styles["table_cell_bold"]),
            Paragraph(_escape(report.video.original_filename), styles["table_cell"]),
        ],
        [
            Paragraph("Video Duration", styles["table_cell_bold"]),
            Paragraph(_escape(duration_display), styles["table_cell"]),
            Paragraph("Frame Rate (FPS)", styles["table_cell_bold"]),
            Paragraph(_escape(fps_display), styles["table_cell"]),
        ],
        [
            Paragraph("Total Frames", styles["table_cell_bold"]),
            Paragraph(str(report.tracking.total_frames), styles["table_cell"]),
            Paragraph("Tracked Frames", styles["table_cell_bold"]),
            Paragraph(
                _escape(f"{report.tracking.tracked_frames} ({report.tracking.tracking_percentage:.2f}% in-frame)"),
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Waiting / Boundary Exit", styles["table_cell_bold"]),
            Paragraph(
                _escape(
                    f"{report.tracking.waiting_frames} waiting / "
                    f"{report.tracking.likely_boundary_exit_frames} exit"
                ),
                styles["table_cell"],
            ),
            Paragraph("Frames With Angles", styles["table_cell_bold"]),
            Paragraph(
                _escape(
                    f"{report.movement_statistics.frames_with_any_metric} / "
                    f"{report.movement_statistics.total_frames}"
                ),
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Processing Time", styles["table_cell_bold"]),
            Paragraph(_escape(_fmt_processing_time(report.processing)), styles["table_cell"]),
            Paragraph("Execution Device", styles["table_cell_bold"]),
            Paragraph(_escape(_fmt_device(report.processing)), styles["table_cell"]),
        ],
        [
            Paragraph("Target Strategy", styles["table_cell_bold"]),
            Paragraph(_escape(report.video.strategy), styles["table_cell"]),
            Paragraph("Confidence / Min Samples", styles["table_cell_bold"]),
            Paragraph(
                _escape(
                    f"{report.video.confidence_threshold:.2f} / "
                    f"{report.video.min_comparison_samples} per side"
                ),
                styles["table_cell"],
            ),
        ],
    ]
    overview_table = Table(
        overview_rows,
        colWidths=[usable_width * 0.21, usable_width * 0.29, usable_width * 0.21, usable_width * 0.29],
        repeatRows=1,
    )
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, _BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(overview_table)
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 2: OVERALL ANALYSIS SUMMARY
    # ------------------------------------------------------------------
    story.append(_make_section_banner("2. Overall Analysis Summary", styles, usable_width))
    story.append(Spacer(1, 4))

    fb = report.feedback
    metric_list = [fb.left_knee, fb.right_knee, fb.left_hip, fb.right_hip, fb.trunk]
    low_sample_names = [
        m.label for m in metric_list if m.valid_count < fb.min_comparison_samples
    ]
    if report.tracking.tracked_frames == 0:
        coverage_summary = (
            "The system did not acquire a clear target athlete detection meeting the initial quality gate, "
            "so no tracked movement sequence was extracted."
        )
    else:
        coverage_summary = (
            f"The pose tracking pipeline detected and followed the target athlete (using the "
            f"<b>{_escape(report.video.strategy)}</b> selection strategy) across "
            f"<b>{report.tracking.tracked_frames}</b> of <b>{trackable}</b> trackable frames "
            f"(<b>{report.tracking.tracking_percentage:.2f}%</b> in-frame coverage out of "
            f"{report.tracking.total_frames} total video frames). Valid joint or trunk angles above the "
            f"{report.video.confidence_threshold:.2f} keypoint confidence gate were obtained in "
            f"<b>{fb.frames_with_any_metric}</b> frame(s)."
        )

    story.append(Paragraph(f"<b>What was detected:</b> {coverage_summary}", styles["body"]))

    if low_sample_names:
        quality_note = (
            f"Measurement coverage was partial: the following metrics had fewer than "
            f"{fb.min_comparison_samples} valid sample(s) and should be interpreted cautiously or treated as "
            f"unavailable where count is 0: <b>{_escape(', '.join(low_sample_names))}</b>."
        )
    else:
        quality_note = (
            f"All five movement metrics met the minimum {fb.min_comparison_samples}-sample threshold, "
            f"and bilateral comparisons were {'enabled for both knee and hip' if (fb.knee_comparison.comparable and fb.hip_comparison.comparable) else 'partially gated'}."
        )
    if report.tracking.boundary_exit_note:
        quality_note += f" Tracking note: {_escape(report.tracking.boundary_exit_note)}"

    story.append(Paragraph(f"<b>Measurement quality &amp; coverage:</b> {quality_note}", styles["body"]))

    story.append(
        _make_callout_box(
            "What Can and Cannot Be Concluded From This Video",
            [
                (
                    "<b>What can be observed:</b> 2D average, minimum, and maximum angles for visible joints "
                    "across the clip, valid sample counts per metric, and side-to-side mean differences when both "
                    "sides reach the minimum sample requirement."
                ),
                (
                    "<b>What cannot be concluded:</b> Exact 3D joint rotations or forces, stride-phase timing "
                    "(ground contact vs. swing are combined), injury risk, medical diagnoses, or definitive "
                    "technique grading without considering camera angle and phase context."
                ),
            ],
            bg_color=_BG_SUBTLE,
            border_color=_BORDER,
            accent_color=_NAVY,
            styles=styles,
            usable_width=usable_width,
        )
    )
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 3: POSITIVE OBSERVATIONS
    # ------------------------------------------------------------------
    story.append(_make_section_banner("3. Positive Observations", styles, usable_width))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "The points below highlight strictly evidence-backed observations directly supported by the "
            "measurements recorded in this session.",
            styles["body"],
        )
    )

    for title, desc in _build_positive_observations(report):
        story.append(
            KeepTogether(
                [
                    _make_callout_box(
                        title,
                        [_escape(desc)],
                        bg_color=_EMERALD_SOFT,
                        border_color=_EMERALD_BORDER,
                        accent_color=_EMERALD,
                        styles=styles,
                        usable_width=usable_width,
                    ),
                    Spacer(1, 5),
                ]
            )
        )

    # ------------------------------------------------------------------
    # SECTION 4: AREAS THAT MAY NEED ATTENTION
    # ------------------------------------------------------------------
    story.append(_make_section_banner("4. Areas That May Need Attention", styles, usable_width))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "The notes below explain your knee, hip, and trunk measurements in everyday language. "
            "Measured differences in a single 2D video are descriptive observations—not confirmed technique problems.",
            styles["body"],
        )
    )

    for title, desc in _build_attention_items(report):
        story.append(
            KeepTogether(
                [
                    _make_callout_box(
                        title,
                        [_escape(desc)],
                        bg_color=_AMBER_SOFT,
                        border_color=_AMBER_BORDER,
                        accent_color=_AMBER,
                        styles=styles,
                        usable_width=usable_width,
                    ),
                    Spacer(1, 5),
                ]
            )
        )

    # ------------------------------------------------------------------
    # SECTION 5: MOVEMENT MEASUREMENT DETAILS
    # ------------------------------------------------------------------
    story.append(_make_section_banner("5. Movement Measurement Details", styles, usable_width))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "All values below match your live analysis dashboard. Measurements use confidence-filtered "
            "2D keypoints (minimum threshold "
            f"{report.video.confidence_threshold:.2f}); frames with occluded or low-confidence joints are excluded.",
            styles["body"],
        )
    )

    # Metrics Table
    metric_rows: list[list[Any]] = [
        [
            Paragraph("Measurement", styles["table_header"]),
            Paragraph("Valid Samples", styles["table_header_right"]),
            Paragraph("Mean", styles["table_header_right"]),
            Paragraph("Min", styles["table_header_right"]),
            Paragraph("Max", styles["table_header_right"]),
            Paragraph("Range Spread", styles["table_header_right"]),
        ]
    ]
    for m in metric_list:
        metric_rows.append(
            [
                Paragraph(_escape(m.label), styles["table_cell_bold"]),
                Paragraph(str(m.valid_count), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(m.mean_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(m.min_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(m.max_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_metric_range_text(m)), styles["table_cell_right"]),
            ]
        )

    metrics_table = Table(
        metric_rows,
        colWidths=[
            usable_width * 0.28,
            usable_width * 0.14,
            usable_width * 0.14,
            usable_width * 0.14,
            usable_width * 0.14,
            usable_width * 0.16,
        ],
        repeatRows=1,
    )
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, _BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(metrics_table)
    story.append(Spacer(1, 8))

    # Chart 1: Joint & Trunk Range Chart
    story.append(KeepTogether([_create_joint_range_chart(metric_list, width=usable_width), Spacer(1, 8)]))

    # Bilateral Comparison Table
    story.append(Paragraph("Left vs. Right Bilateral Comparison", styles["subsection_heading"]))
    comp_rows: list[list[Any]] = [
        [
            Paragraph("Joint", styles["table_header"]),
            Paragraph("L / R Samples", styles["table_header_right"]),
            Paragraph("Left Mean", styles["table_header_right"]),
            Paragraph("Right Mean", styles["table_header_right"]),
            Paragraph("Diff (L − R)", styles["table_header_right"]),
            Paragraph("Abs Diff", styles["table_header_right"]),
            Paragraph("Status", styles["table_header"]),
        ]
    ]
    for comp in (fb.knee_comparison, fb.hip_comparison):
        status_txt = (
            "Comparable"
            if comp.comparable
            else f"Gated (needs >= {comp.min_samples_required}/side)"
        )
        comp_rows.append(
            [
                Paragraph(_escape(f"{comp.joint.capitalize()} angle"), styles["table_cell_bold"]),
                Paragraph(f"{comp.left_valid_count} / {comp.right_valid_count}", styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(comp.left_mean_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(comp.right_mean_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_signed_deg(comp.mean_difference_deg)), styles["table_cell_right"]),
                Paragraph(_escape(_fmt_deg(comp.abs_mean_difference_deg)), styles["table_cell_right"]),
                Paragraph(_escape(status_txt), styles["table_cell"]),
            ]
        )
    comp_table = Table(
        comp_rows,
        colWidths=[
            usable_width * 0.15,
            usable_width * 0.13,
            usable_width * 0.13,
            usable_width * 0.13,
            usable_width * 0.13,
            usable_width * 0.12,
            usable_width * 0.21,
        ],
        repeatRows=1,
    )
    comp_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, _BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(comp_table)
    story.append(Spacer(1, 8))

    # Chart 2: Bilateral Comparison Chart
    story.append(
        KeepTogether(
            [
                _create_bilateral_comparison_chart(
                    fb.knee_comparison, fb.hip_comparison, width=usable_width
                ),
                Spacer(1, 8),
            ]
        )
    )

    # Simple explanations of what each measurement represents
    story.append(Paragraph("What Each Measurement Means in Plain Language", styles["subsection_heading"]))
    explain_rows = [
        [
            Paragraph("Left &amp; Right Knee Angle", styles["table_cell_bold"]),
            Paragraph(
                "Measured at the knee joint between hip, knee, and ankle. Values near 180° mean a nearly "
                "straight leg (common at push-off or landing), while smaller angles show knee bending during "
                "swing recovery or shock absorption.",
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Left &amp; Right Hip Angle", styles["table_cell_bold"]),
            Paragraph(
                "Measured at the hip joint between shoulder, hip, and knee. Smaller angles reflect forward "
                "thigh lift (knee drive), while larger angles approaching 180° occur as the leg extends behind "
                "the body.",
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("Trunk Inclination", styles["table_cell_bold"]),
            Paragraph(
                "Measures torso tilt relative to straight vertical (0° = completely upright torso). Higher "
                "values indicate more visible forward or backward torso lean in the 2D camera view.",
                styles["table_cell"],
            ),
        ],
    ]
    explain_table = Table(
        explain_rows,
        colWidths=[usable_width * 0.28, usable_width * 0.72],
    )
    explain_table.setStyle(
        TableStyle(
            [
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [_BG_SUBTLE, _WHITE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(explain_table)
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 6: PERSONALIZED IMPROVEMENT SUGGESTIONS
    # ------------------------------------------------------------------
    specific_items, general_items = _build_personalized_suggestions(report)

    first_specific_title, first_specific_action, first_specific_why = specific_items[0]
    story.append(
        KeepTogether(
            [
                _make_section_banner("6. Personalized Improvement Suggestions", styles, usable_width),
                Spacer(1, 4),
                Paragraph("Measurement-Specific Suggestions (Based on This Session)", styles["subsection_heading"]),
                _make_callout_box(
                    first_specific_title,
                    [
                        f"<b>Suggested Focus:</b> {_escape(first_specific_action)}",
                        _escape(first_specific_why),
                    ],
                    bg_color=_SKY_SOFT,
                    border_color=_SKY_BORDER,
                    accent_color=_SKY,
                    styles=styles,
                    usable_width=usable_width,
                ),
                Spacer(1, 5),
            ]
        )
    )
    for title, action, why in specific_items[1:]:
        story.append(
            KeepTogether(
                [
                    _make_callout_box(
                        title,
                        [
                            f"<b>Suggested Focus:</b> {_escape(action)}",
                            _escape(why),
                        ],
                        bg_color=_SKY_SOFT,
                        border_color=_SKY_BORDER,
                        accent_color=_SKY,
                        styles=styles,
                        usable_width=usable_width,
                    ),
                    Spacer(1, 5),
                ]
            )
        )

    story.append(
        Paragraph(
            "General Running Advice (Educational Drills, Strength &amp; Mobility — Not Diagnosis-Specific)",
            styles["subsection_heading"],
        )
    )
    for title, action, why in general_items:
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        f"<b>&bull; {_escape(title)}:</b> {_escape(action)} <i>{_escape(why)}</i>",
                        styles["bullet"],
                    )
                ]
            )
        )
    story.append(Spacer(1, 4))

    # ------------------------------------------------------------------
    # SECTION 7: RUNNER DEVELOPMENT GUIDE
    # ------------------------------------------------------------------
    story.append(_make_section_banner("7. Runner Development Guide", styles, usable_width))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Consistent athletic progress depends on well-rounded daily habits beyond any single video clip. "
            "Use this quick reference alongside your coaching plan.",
            styles["body"],
        )
    )

    guide_items = [
        (
            "Warm-Up",
            "Spend 5–10 minutes raising body temperature with easy walking/jogging, dynamic leg swings, ankle circles, and light skips before faster running.",
        ),
        (
            "Cool-Down",
            "Finish harder sessions with 5 minutes of easy jogging or walking followed by gentle static stretches once breathing settles.",
        ),
        (
            "Running Endurance",
            "Build aerobic fitness gradually using conversational-pace runs and avoid sudden week-to-week jumps in total mileage or speed.",
        ),
        (
            "Lower-Body Strength",
            "Include 1–2 short strength sessions per week targeting calves, quads, hamstrings, glutes, and trunk stability (e.g., squats, lunges, bridges).",
        ),
        (
            "Mobility & Flexibility",
            "Practice brief hip-flexor, hamstring, and ankle mobility routines regularly to help maintain smooth, comfortable stride motion.",
        ),
        (
            "Recovery & Rest",
            "Pair demanding running days with easy days or full rest, and prioritize consistent sleep so tissues adapt between workouts.",
        ),
        (
            "Training Consistency",
            "Steady, repeatable weekly routines over several months produce stronger, safer adaptation than occasional intense efforts.",
        ),
        (
            "Hydration & Basic Nutrition",
            "Drink fluids regularly across the day and fuel sessions with balanced carbohydrates, protein, fruits, and vegetables suited to your activity level.",
        ),
    ]

    guide_rows: list[list[Any]] = []
    for idx in range(0, len(guide_items), 2):
        left_title, left_body = guide_items[idx]
        right_title, right_body = guide_items[idx + 1]
        guide_rows.append(
            [
                [
                    Paragraph(_escape(left_title), styles["table_cell_bold"]),
                    Paragraph(_escape(left_body), styles["body_small"]),
                ],
                [
                    Paragraph(_escape(right_title), styles["table_cell_bold"]),
                    Paragraph(_escape(right_body), styles["body_small"]),
                ],
            ]
        )

    guide_table = Table(
        guide_rows,
        colWidths=[usable_width * 0.5, usable_width * 0.5],
    )
    guide_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BG_SUBTLE),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(guide_table)
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 8: PROGRESS TRACKING
    # ------------------------------------------------------------------
    progress_elements = _build_progress_section(report, styles, usable_width)
    story.append(KeepTogether(progress_elements))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 9: LIMITATIONS AND SAFETY
    # ------------------------------------------------------------------
    limitations_items = [
        f"<b>2D Video-Based Pose Estimation:</b> Angles are computed from 2D image-plane keypoints from a single camera rather than 3D laboratory motion capture. ({_escape(fb.limitations.camera_angle_2d)})",
        "<b>Camera Angle &amp; Perspective:</b> Oblique camera viewpoints, camera tilt, lens distortion, and distance changes alter projected joint angles.",
        f"<b>Occlusion &amp; Keypoint Confidence:</b> Overlapping limbs, motion blur, lighting, or edge clipping reduce confidence; omitted frames are excluded rather than fabricated. ({_escape(fb.limitations.visibility)})",
        f"<b>No Movement Phase Segmentation:</b> Ground-contact (stance), flight/swing, and static frames are combined into clip-wide summaries. ({_escape(fb.limitations.movement_phase)})",
        "<b>Coaching-Support &amp; Educational Prototype:</b> This software is an academic and coaching-support prototype—not a medical diagnostic system or validated clinical assessment.",
        "<b>No Injury Prediction or Medical Replacement:</b> It does not predict injuries, screen for injury risk, or replace a qualified running coach, physiotherapist, or healthcare professional.",
    ]
    story.append(
        KeepTogether(
            [
                _make_section_banner("9. Limitations and Safety", styles, usable_width),
                Spacer(1, 4),
                _make_callout_box(
                    "Important Methodological & Safety Notice",
                    limitations_items,
                    bg_color=_AMBER_SOFT,
                    border_color=_AMBER_BORDER,
                    accent_color=_AMBER,
                    styles=styles,
                    usable_width=usable_width,
                ),
            ]
        )
    )
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # SECTION 10: CONCLUSION AND NEXT STEPS
    # ------------------------------------------------------------------
    has_prior = any(
        not (
            report.video.annotated_video_filename
            and s.session_id
            and s.session_id == report.video.annotated_video_filename
        )
        for s in report.previous_sessions
    )
    conclusion_para = (
        f"This session analyzed <b>{_escape(report.video.original_filename)}</b> across "
        f"{report.tracking.total_frames} total frame(s), capturing {report.tracking.tracked_frames} tracked "
        f"frame(s) and {fb.frames_with_any_metric} frame(s) with valid joint or trunk angle readings. "
        + (
            "Measured comparisons against your previous recorded session are documented in Section 8."
            if has_prior
            else "Because no prior session data was available, this report serves as your baseline reference."
        )
    )
    next_steps = [
        "<b>Save this PDF</b> alongside your annotated tracking video so you can track future sessions under similar camera conditions.",
        "<b>Review the annotated video replay</b> together with Section 5 to see how each joint angle behaved across different parts of your stride.",
        "<b>Record future clips consistently</b> (steady side-on camera, good lighting, full body in frame—optionally one left-facing and one right-facing pass).",
        "<b>Apply general drills, strength, and recovery habits gradually</b>, and consult a qualified coach or healthcare professional for personalized technical or medical guidance.",
    ]
    story.append(
        KeepTogether(
            [
                _make_section_banner("10. Conclusion and Next Steps", styles, usable_width),
                Spacer(1, 4),
                Paragraph(conclusion_para, styles["body"]),
                *[Paragraph(f"&bull; {step}", styles["bullet"]) for step in next_steps],
            ]
        )
    )

    doc.build(story, canvasmaker=_NumberedCanvas)
    return buffer.getvalue()
