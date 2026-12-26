"""Capture job output and structured events with shared redaction before persistence."""

import hashlib
import json
import logging
import math
import re
from datetime import UTC, datetime

import sqlalchemy as sa

from tributo.data.refs import _credential_paths

from .attempt_events import entry, events, read_page, state_entry
from .tributo_platform_worker.events import MESSAGES, PREFIX, STAGES

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_MARKER = re.compile(
    re.escape(PREFIX)
    + r"([0-9:.+T-]{20,40}) (DEBUG|INFO|WARNING|ERROR|CRITICAL) ([a-z_]+) (\d{1,15})"
)
_BOOST_METRIC = r"(?:train|validation|val)[-_](?:logloss|binary_logloss|multi_logloss|auc|aucpr|rmse|mae|error|merror|mlogloss|l1|l2|accuracy)"
_ROUND = re.compile(
    rf"Optimization round (\d{{1,7}}) (loss|inertia|gradient_norm|{_BOOST_METRIC})=([-+.0-9eE]{{1,28}})"
)
_BOOST_VALUE = re.compile(rf"(?:^|\s)({_BOOST_METRIC}):\s*([-+.0-9eE]{{1,28}})(?=\s|$)")
_PHASES = {
    "Timed out waiting 1800000ms for recv operation": (
        "ERROR",
        "Distributed synchronization timed out after 30 minutes.",
    ),
    "Repartitioning Torch training rows after a mixed empty shard": (
        "WARNING",
        "Empty training shard detected. Repartitioning rows.",
    ),
    "Started training worker group of size": ("INFO", "Training workers started"),
    "Wrapping provided model in DistributedDataParallel": (
        "INFO",
        "Preparing distributed model",
    ),
    "execution finished in ": ("DEBUG", "Dataset execution finished"),
    "Starting execution of Dataset": ("DEBUG", "Reading dataset"),
    "Tributo training: Executing SDK training.": ("INFO", "Executing SDK training"),
    "Tributo training: Publishing execution result.": ("INFO", "Publishing result"),
}


def safe_lines(raw: str) -> list[str]:
    lines = []
    for raw_line in raw.splitlines():
        line = _ANSI.sub("", raw_line[:2048])
        marker = _MARKER.fullmatch(line)
        if marker:
            timestamp, level, code, count = marker.groups()
            if code in MESSAGES:
                suffix = (
                    f" · {count}"
                    if count != "0" or code in ("rows", "fragments")
                    else ""
                )
                lines.append(f"{timestamp} {level} {MESSAGES[code]}{suffix}")
            continue
        if line.startswith("TRIBUTO_PLATFORM_"):
            continue
        for fragment, (level, message) in _PHASES.items():
            if fragment in line:
                lines.append(f"{level} {message}")
                break
        else:
            step = _ROUND.search(line)
            if step:
                try:
                    value = float(step[3])
                except ValueError:
                    continue
                if math.isfinite(value):
                    lines.append(f"INFO Round {step[1]} {step[2]}={value:g}")
            epoch = re.search(r"Torch epoch (\d{1,7}) of (\d{1,7})", line)
            if epoch:
                lines.append(f"INFO Epoch {epoch[1]}/{epoch[2]}")
            match = re.search(r"\[(\d{1,7})\]\s+(?:train|validation|val)[-_]", line)
            if match:
                number = int(match[1]) + 1
                scores = []
                for key, text in _BOOST_VALUE.findall(line[match.start() :]):
                    try:
                        score = float(text)
                    except ValueError:
                        continue
                    if math.isfinite(score):
                        scores.append(f"INFO Round {number} {key}={score:.12g}")
                lines.extend(scores or [f"INFO Round {number}"])
    return list(lines)


_LEVEL = re.compile(
    r"^(?:(\d{4}-\d\d-\d\dT[\d:.+Z-]+)\s+)?(DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL)\s*[:|\-]?\s+(.+)$"
)
_WORKER = re.compile(r"^\([^()\n]{0,100}pid=\d+[^()\n]{0,100}\)\s*")
_FRAME = re.compile(r'^\s*File "[^"]*?([\w.-]+\.py)", line (\d+), in ([\w<>]+)')
_PRIVATE = re.compile(
    r"(?i)(?:authorization|bearer\s|secret|credential|passwd|password|token|access[_.-]?key|api[_.-]?key|private[_.-]?key|signature|TRIBUTO_|AKIA[0-9A-Z]{16}|://[^/\s]*@|\?[^\s]*=|-----BEGIN|[a-zA-Z0-9+/=_-]{48,}|[{}])"
)
_PHASE_BY_CODE = {
    "loaded": "loading",
    "features": "loading",
    "training_rows": "training",
    "train": "preparing",
    "workers": "preparing",
    "inputs": "loading",
    "transforms": "preprocessing",
    "preprocess": "preprocessing",
    "tune": "tuning",
    "starting_trial": "tuning",
    "trial": "tuning",
    "best": "tuning",
    "fit": "training",
    "fit_done": "training",
    "bundle": "exporting",
    "published": "publishing",
    "predict": "preparing",
    "actors": "preparing",
    "batch": "inference",
    "rows": "writing",
    "fragments": "writing",
    "evaluation": "evaluation",
    "skipped": "evaluation",
    "failure": "failed",
    "scores": "evaluation",
    "write": "writing",
    "external": "writing",
    "delivered": "writing",
}
_PHASE_BY_MESSAGE = {MESSAGES[k]: v for k, v in _PHASE_BY_CODE.items() if k in MESSAGES}


def _stamp(text):
    if text:
        try:
            at = datetime.fromisoformat(text)
            if at.tzinfo:
                return at.astimezone(UTC)
        except (ValueError, OverflowError):
            pass
    return None


def _decode(line, component="Driver"):
    match = _LEVEL.fullmatch(line)
    if not match:
        return entry("running", line, component=component, observed=True)
    stamp, level, message = match.groups()
    at = _stamp(stamp)
    phase = _PHASE_BY_MESSAGE.get(message.split(" · ")[0], "running")
    if message.startswith(("Round ", "Epoch ")):
        phase = "training"
        if component == "Driver":
            component = "SDK"
    elif message in ("Reading dataset", "Dataset execution finished"):
        phase = "loading"
    elif message in ("Training workers started", "Preparing distributed model"):
        phase = "preparing"
    return entry(
        phase,
        message,
        component=component,
        level="WARNING" if level == "WARN" else level,
        at=at,
        observed=at is None,
    )


def _sanitize(value):
    try:
        if _PRIVATE.search(value) or _credential_paths(value):
            return "[redacted]"
    except ValueError:
        return "[redacted]"
    return "".join(c for c in value if c.isprintable())[:4096]


def _sdk_record(line, worker):
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not str(data.get("logger", "")).startswith(
        "tributo"
    ):
        return None
    level = data.get("level")
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        return None
    text = data.get("event") or data.get("message")
    if not isinstance(text, str):
        return None
    fields = " ".join(
        f"{key}={data[key]}"
        for key in (
            "phase",
            "status",
            "provider_id",
            "rank",
            "world_size",
            "duration_ms",
            "error_type",
        )
        if key in data and isinstance(data[key], (str, int, float))
    )
    phase = {
        "ingestion": "loading",
        "preprocessing": "preprocessing",
        "training": "training",
        "inference": "inference",
        "evaluation": "evaluation",
        "export": "exporting",
        "writing": "writing",
    }.get(str(data.get("phase")), "running")
    at = _stamp(str(data.get("timestamp", "")))
    return entry(
        phase,
        _sanitize((text + " " + fields).strip()),
        at=at,
        observed=at is None,
        level=level,
        component="Worker" if worker else "SDK",
    )


def _parse(raw, level):
    for raw_line in raw.splitlines():
        line = _ANSI.sub("", raw_line).strip()
        worker = _WORKER.match(line)
        if worker:
            line = line[worker.end() :]
        if not line or "TRIBUTO_PLATFORM_" in line:
            continue
        component = "Worker" if worker else "Driver"
        sdk = _sdk_record(line, worker) if line.startswith("{") else None
        marker = _MARKER.fullmatch(line)
        if not sdk and not marker and line.startswith("{"):
            continue
        known = safe_lines(sdk["message"] if sdk else line)
        if known:
            for safe in known:
                event = _decode(safe, component)
                if sdk:
                    event.update(
                        component=sdk["component"],
                        at=sdk["at"],
                        observed=sdk["observed"],
                    )
                if (marker and marker[3] in STAGES) or logging.getLevelName(
                    event["level"]
                ) >= level:
                    yield event
            continue
        if sdk:
            if logging.getLevelName(sdk["level"]) >= level:
                yield sdk
            continue
        if level > logging.ERROR and not _LEVEL.fullmatch(line):
            continue
        frame = _FRAME.match(line)
        if frame:
            filename, number, func = frame.groups()
            yield entry(
                "diagnostic",
                f"{filename}:{number} · {func}",
                level="ERROR",
                component=component,
                observed=True,
            )
            continue
        if line.startswith("Traceback (most recent call last)"):
            yield entry(
                "diagnostic",
                "Traceback",
                component=component,
                level="ERROR",
                observed=True,
            )
            continue
        failure = re.fullmatch(r"([\w.]+(?:Error|Exception|Interrupt))(?::.*)?", line)
        if failure:
            yield entry(
                "diagnostic",
                failure[1],
                component=component,
                level="ERROR",
                observed=True,
            )
            continue
        # Only accept labelled log records. Do not expose arbitrary stdout, env or receipts.
        match = _LEVEL.fullmatch(line)
        if match and logging.getLevelName(match[2]) >= level:
            event = _decode(line, component)
            event["message"] = _sanitize(event["message"])
            yield event


def _delta(raw, previous):
    # Ray Jobs returns the cumulative stream. Store only a boundary fingerprint and offset.
    offset = previous.get("offset", 0)
    signature = previous.get("tail")

    def fingerprint(end):
        return hashlib.sha256(
            raw[max(0, end - 1024) : end].encode("utf-8", "replace")
        ).hexdigest()

    if offset and (len(raw) < offset or fingerprint(offset) != signature):
        offset = 0
    return raw[offset:], {"offset": len(raw), "tail": fingerprint(len(raw))}


# Preserve transport text independently of the metric/event parser. Never persist
# undecided tail bytes: they may contain the first half of a credential.
_RAW_SECRET = re.compile(
    r"(?i)(?:\b(?:authorization|proxy-authorization|cookie|set-cookie)[\"']?\s*[:=]|bearer\s+\S+|"
    r"(?:password|passwd|secret|token|access[_-]?key(?:[_-]?id)?|api[_-]?key|private[_-]?key|"
    r"signature|credential)[\w.-]*[\"']?\s*[:=]\s*[\"']?(?![,\s}]|null\b)|"
    r"TRIBUTO_(?:PLATFORM_CREDENTIAL|STORAGE_PROFILE|PLATFORM_\w+_REQUEST)|"
    r"AKIA[0-9A-Z]{16}|://[^/\s]*@|[?&](?:sig|key|auth)=|"
    r"\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{14,}|\beyJ[\w-]+\.[\w-]+\.[\w-]+)"
)
_KEY_START = re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----")
_KEY_END = re.compile(r"-----END [^-]*PRIVATE KEY-----")
_RAW_LEVEL = re.compile(r"\b(DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL)\b")


def _capture(raw, previous, done, level):
    end = len(raw) if done else raw.rfind("\n") + 1
    text = raw[:end]
    delta, cursor = _delta(text, previous)
    if not text:
        return [], previous
    rotated = bool(previous.get("offset") and delta == text)
    private = previous.get("private", False)
    entries = []
    if rotated:
        entries.append(
            entry("diagnostic", "Source log restarted or rotated", level="WARNING")
        )
    for part in delta.splitlines(keepends=True):
        body = part.rstrip("\r\n")
        ending = part[len(body) :]
        plain = _ANSI.sub("", body)
        private = private or bool(_KEY_START.search(plain))
        redact = private or bool(_RAW_SECRET.search(plain))
        parsed = [] if private else list(_parse(part, level))
        if redact:
            # Preserve phase and severity, but never copy sensitive text to the journal or monitor.
            for event in parsed:
                event["message"] = "[redacted]"
            part = "[redacted]" + ending
        if _KEY_END.search(plain):
            private = False
        meta = parsed[0] if parsed else {}
        detected = _RAW_LEVEL.search(plain)
        severity = meta.get("level") or (detected[1] if detected else "STDOUT")
        component = meta.get("component") or (
            "Worker" if _WORKER.match(plain) else "Driver"
        )
        entries.extend(parsed)
        entries.append(
            entry(
                "raw",
                part.replace("\x00", "\\0"),
                level=severity,
                component=component,
                at=meta.get("at"),
                observed=meta.get("observed", True),
            )
        )
    return entries, {**cursor, "private": private}


def _line(event):
    return f"{event['level']} {event['message']}"


def snapshot(client, execution, claim, info):
    previous = claim.get("monitor") or {}
    now = datetime.now(UTC).isoformat()
    cursor = previous.get("cursor", {})
    entries = []
    failed = False
    try:
        raw = client.get_job_logs(execution.submission_id)
        done = info.status.value not in ("PENDING", "RUNNING")
        threshold = logging.getLevelName(execution.log_level)
        entries, cursor = _capture(raw, cursor, done, threshold)
    except Exception:
        failed = True
        if not previous.get("unavailable"):
            entries = [
                entry("diagnostic", "Job log temporarily unavailable", level="WARNING")
            ]
    lines = [
        *previous.get("lines", []),
        *(_line(e) for e in entries if e["phase"] != "raw"),
    ]
    # A complete platform marker has a fixed grammar even before its final newline.
    if not failed and not done and raw and not raw.endswith("\n"):
        tail = raw[raw.rfind("\n") + 1 :]
        if _MARKER.fullmatch(tail):
            lines.extend(_line(e) for e in _parse(tail, threshold))
    stage = info.status.value
    changed = bool(entries) or previous.get("stage") != stage
    # The rolling monitor feeds live indicators. All captured events go to the journal.
    return {
        "lines": lines[-128:],
        "long_history": previous.get("long_history", False) or len(lines) > 128,
        "cursor": cursor,
        "unavailable": failed,
        "stage": stage,
        "_entries": entries,
        "last_progress": now if changed else previous.get("last_progress", now),
        "started_ms": getattr(info, "start_time", None) or previous.get("started_ms"),
        "ended_ms": getattr(info, "end_time", None) or previous.get("ended_ms"),
    }


def metric_history(platform, attempt_id, monitor):
    """Keep the live cache small without truncating a long run's charts."""
    if not monitor or not monitor.get("long_history"):
        return monitor
    with platform.engine.connect() as db:
        rows = db.execute(
            sa.select(events.c.level, events.c.message)
            .where(
                events.c.project == platform.project,
                events.c.attempt_id == attempt_id,
                events.c.phase != "raw",
                sa.or_(
                    events.c.message.like("Round %"),
                    events.c.message.like("Trial started%"),
                    events.c.message.like("Executing SDK training%"),
                ),
            )
            .order_by(events.c.id)
        )
        return {"lines": [f"{level} {message}" for level, message in rows]}


def recorded_points(monitor):
    series = {}
    # A new trial starts its own sequence. Do not join unrelated rounds.
    for line in (monitor or {}).get("lines", []):
        if "Executing SDK training" in line or "Trial started" in line:
            series.clear()
        step = _ROUND.fullmatch(line.replace("INFO Round ", "Optimization round ", 1))
        if step:
            points = series.setdefault(step[2], {})
            points[int(step[1])] = float(step[3])
    return {name: sorted(points.items()) for name, points in series.items() if points}


def recorded_series(monitor):
    return {
        name: [value for _, value in points]
        for name, points in recorded_points(monitor).items()
        if len(points) > 1
    }


def _legacy(run, row):
    monitor = row.get("monitor") or {}
    records = []
    for state in row["stages"]:
        if state not in ("pending_submission", "submitting", "queued", "running"):
            continue
        value = state_entry(state)
        value["at"] = (
            run["created_at"]
            if row["number"] == 1 and state == "pending_submission"
            else None
        )
        if state == "running" and monitor.get("started_ms"):
            value["at"] = datetime.fromtimestamp(monitor["started_ms"] / 1000, UTC)
        records.append(value)
    for line in monitor.get("lines", []):
        value = _decode(line)
        if value["observed"]:
            value["at"] = None
        records.append(value)
    if monitor.get("ended_ms"):
        records.append(
            entry(
                "confirming",
                "Ray job ended",
                at=datetime.fromtimestamp(monitor["ended_ms"] / 1000, UTC),
            )
        )
    if "confirming" in row["stages"] and row["state"] != "confirming":
        records.append({**state_entry("confirming"), "at": None})
    if row["cancel_requested_at"]:
        records.append(
            entry(
                "cancelling",
                "Cancellation requested",
                level="WARNING",
                at=row["cancel_requested_at"],
            )
        )
    if row["diagnostic"]:
        records.append(
            {
                **entry(
                    "diagnostic",
                    row["diagnostic"],
                    level="ERROR" if row["state"] == "failed" else "WARNING",
                ),
                "at": None,
            }
        )
    if row["state"] not in ("pending_submission", "submitting", "queued", "running"):
        records.append(
            {
                **state_entry(row["state"]),
                "at": row["check_after"] if row["state"] == "succeeded" else None,
            }
        )
    return [dict(event, id=i + 1) for i, event in enumerate(records)]


def attempt_logs(store, run_id, attempt_id, after=0, limit=500):
    from .tributo_platform_worker.contracts import PlatformError

    run, history = store.read(run_id)
    row = next((item for item in history if item["id"] == attempt_id), None)
    if not row:
        raise PlatformError("Attempt not found.", 404)
    monitor = row.get("monitor") or {}
    entries = read_page(store.engine, store.project, attempt_id, after, limit)
    legacy = not entries and after == 0
    if legacy:
        entries = _legacy(run, row)
    more = not legacy and len(entries) > limit
    if more:
        entries = entries[:limit]
    return {
        "entries": entries,
        "lines": [_line(e) for e in entries if e["phase"] != "raw"],
        "available": bool(entries),
        "last_progress": monitor.get("last_progress"),
        "legacy": legacy,
        "more": more,
        "cursor": entries[-1]["id"] if entries else after,
        "log_level": row["execution"].get("log_level", "INFO"),
    }
