"""Translate complete motion intervals into Protect's basic motion confirmations."""

import logging
from bisect import insort_right
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from uuid import uuid4

from PIL import Image, ImageOps

from . import aiport_detector

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MotionSample:
    jpeg: bytes
    wall_ms: int
    stream_ms: int
    period_ms: float


@dataclass
class _Preview:
    fields: dict[str, Any]
    files: dict[str, bytes]


def _preview(sample: MotionSample) -> _Preview:
    # A binary motion alarm has no object box. Protect uses a centered square
    # for Find Anything and a separate image for the original field of view.
    with Image.open(BytesIO(sample.jpeg)) as source:
        view = source.convert("RGB")
    view.thumbnail((640, 640), Image.Resampling.LANCZOS)
    side = min(360, view.width, view.height)
    tile = ImageOps.fit(view, (side, side), method=Image.Resampling.LANCZOS)
    stem = f"motionsnap_{uuid4().hex}"
    cropped, full = stem + ".jpg", stem + "_fullfov.jpg"
    files = {}
    for name, image in ((cropped, tile), (full, view)):
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
        files[name] = buf.getvalue()
    return _Preview({
        "motionSnapshot": cropped, "motionSnapshotWidth": side, "motionSnapshotHeight": side,
        "motionSnapshotFullFoV": full, "motionSnapshotFullFoVWidth": view.width,
        "motionSnapshotFullFoVHeight": view.height,
        "clockBestWall": sample.wall_ms, "clockBestMonotonic": sample.stream_ms,
    }, files)


@dataclass(frozen=True)
class BasicMotionPolicy:
    zone_ids: tuple[int, ...]
    start_ms: int = 0
    stop_ms: int = 0
    polygons: tuple[aiport_detector.SmartZone, ...] = ()

    @classmethod
    def from_settings(cls, payload: dict[str, Any], zone_ids: tuple[int, ...] | None = None) -> "BasicMotionPolicy | None":
        polygons = ()
        if zone_ids is None:
            polygons = tuple(zone for zone in aiport_detector.parse_protect_zones(payload.get("zones"))
                             if _valid_motion_polygon(zone.polygon))
            zone_ids = tuple(zone.zone_id for zone in polygons)
        if payload.get("enable") is not True or not zone_ids:
            return None
        start = payload.get("lingerEventStartMSec", 0)
        stop = payload.get("lingerEventStopMSec", 0)
        if type(start) is not int or type(stop) is not int or min(start, stop) < 0:
            return None
        return cls(tuple(sorted(set(zone_ids))), start, stop, polygons)


def _valid_motion_polygon(points: list[tuple[float, float]]) -> bool:
    if points and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or len(set(points)) != len(points) or any(not (0 <= x <= 1000 and 0 <= y <= 1000) for x, y in points):
        return False
    edges = list(zip(points, points[1:] + points[:1], strict=True))
    return bool(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in edges)) and not any(
        aiport_detector.segments_intersect(*edge, *other) for i, edge in enumerate(edges)
        for j, other in enumerate(edges[i + 2:], i + 2) if i != 0 or j != len(edges) - 1
    )


def _confirmation(edge: dict[str, Any], delay_ms: int, zones: tuple[int, ...], has_stream: bool) -> dict[str, Any]:
    payload = {**edge, "levels": {str(zone): 1 for zone in zones}}
    keys = ("clockWall", "clockBestWall")
    if has_stream:
        keys += ("clockStream", "clockMonotonic", "clockBestMonotonic")
    for key in keys:
        payload[key] += delay_ms
    return payload


class BasicMotionDelivery:
    """One camera's unpublished pairs. The analyzer drains them as its frame clocks advance."""

    def __init__(self) -> None:
        self._started_under: BasicMotionPolicy | None = None
        self._recent: deque[MotionSample] = deque(maxlen=8)  # Short backlog of already sampled camera JPEGs.
        self._first: MotionSample | None = None
        self._local: dict[int, tuple[MotionSample, MotionSample, bool]] = {}
        self._pending: deque[tuple[dict[str, Any], dict[str, Any], _Preview | None]] = deque()

    def observe(self, sample: MotionSample) -> None:
        self._recent.append(sample)
        if self._started_under is not None and self._first is None:
            self._first = sample

    def observe_local(self, sample: MotionSample, policy: BasicMotionPolicy, motion: dict[int, bool] | None,
                      tracker: aiport_detector.SmartDetectTracker, *, smart: bool, basic_motion_events: str) -> None:
        if basic_motion_events == "never" or motion is None:
            self.clear_local()
            return
        for zone_id, active in motion.items():
            first, last, smart_seen = self._local.get(zone_id, (sample, sample, False))
            if sample.wall_ms < last.wall_ms or sample.stream_ms < last.stream_ms:
                continue  # Ignore minor timestamp jitter; epoch changes reset the delivery state.
            if not active and zone_id not in self._local:
                continue
            if active or min(sample.wall_ms - last.wall_ms, sample.stream_ms - last.stream_ms) < policy.stop_ms:
                self._local[zone_id] = (first, sample if active else last, smart_seen or smart)
                continue
            del self._local[zone_id]
            if basic_motion_events == "always" or not (smart_seen or smart):
                start = tracker.motion_edge("start", first.wall_ms, first.stream_ms)
                stop = tracker.motion_edge("stop", last.wall_ms, last.stream_ms)
                self._enqueue(start, stop, BasicMotionPolicy((zone_id,), policy.start_ms, policy.stop_ms), first, sample)

    def clear_local(self) -> None:
        self._local.clear()

    def begin(self, policy: BasicMotionPolicy | None) -> None:
        self._started_under = policy
        self._first = None

    def clear(self) -> None:
        self.begin(None)
        self.clear_local()
        self._recent.clear()
        self._pending.clear()

    def discard_unconfirmed(self, wall_ms: int, stream_ms: int) -> None:
        """Subscription loss invalidates open motion and pairs still waiting for confirmation."""
        self.begin(None)
        self._recent.clear()
        self._pending = deque(pair for pair in self._pending
                              if pair[1]["clockWall"] <= wall_ms and pair[1]["clockStream"] <= stream_ms)

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def enqueue(
        self, start: dict[str, Any], stop: dict[str, Any], policy: BasicMotionPolicy | None,
        current: MotionSample | None = None,
    ) -> None:
        started_under, first = self._started_under, self._first
        self.begin(None)
        if policy is None or not policy.zone_ids or started_under != policy:
            return
        self._enqueue(start, stop, policy, first, current)

    def _enqueue(self, start: dict[str, Any], stop: dict[str, Any], policy: BasicMotionPolicy,
                 first: MotionSample | None, current: MotionSample | None) -> None:
        if stop["clockWall"] - start["clockWall"] < policy.start_ms:
            return  # The sensor cleared before Protect's minimum sustained motion.
        # A completed interval can precede the first media packet after pairing.
        has_stream = bool(start["clockStream"] or stop["clockStream"])
        confirmed_start = _confirmation(start, policy.start_ms, policy.zone_ids, has_stream)
        confirmed_stop = _confirmation(stop, policy.stop_ms, policy.zone_ids, has_stream)
        if confirmed_start["clockStream"] > confirmed_stop["clockStream"]:
            return
        if len(self._pending) >= 64:
            return
        lo, hi = start["clockWall"], stop["clockWall"]
        sample = next((f for f in (first, *self._recent, current) if f and lo <= f.wall_ms <= hi), None)
        # For a pulse entirely between samples, the first scene just after its
        # clear is useful only on the same uninterrupted stream and policy.
        if sample is None and current and 0 <= current.wall_ms - hi <= current.period_ms:
            sample = current
        preview = None
        if sample is not None:
            try:
                preview = _preview(sample)
            except (OSError, ValueError):
                LOG.warning("Could not encode basic motion preview")
        insort_right(self._pending, (confirmed_start, confirmed_stop, preview),
                     key=lambda pair: (pair[1]["clockWall"], pair[1]["clockStream"]))

    def ready(
        self, wall_ms: int, stream_ms: int, put_snapshot: Callable[[str, bytes], None] | None = None,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        while self._pending:
            start, stop, preview = self._pending[0]
            if wall_ms < stop["clockWall"] or stream_ms < stop["clockStream"]:
                break
            self._pending.popleft()
            if preview and put_snapshot:
                for name, data in preview.files.items():
                    put_snapshot(name, data)
                # Both edges describe the same captured image. The event clocks
                # still carry the separate confirmation delays requested by Protect.
                start.update(preview.fields)
                stop.update(preview.fields)
            yield start, stop
