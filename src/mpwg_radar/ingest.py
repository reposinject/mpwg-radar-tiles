"""Fetch NOAA MRMS GRIB2 (NCEP HTTP, AWS Open Data fallback)."""

from __future__ import annotations

import gzip
import logging
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from mpwg_radar.config import CookerConfig

log = logging.getLogger(__name__)


class IngestError(RuntimeError):
    pass


class TruncatedMrmsError(IngestError):
    """The downloaded MRMS object is truncated or not a complete GRIB2 gzip."""


_MIN_MRMS_BYTES = 1000


def validate_mrms_payload(payload: bytes, *, source: str = "MRMS") -> None:
    """Reject truncated or corrupt GRIB2 / gzip payloads before they are saved.

    A complete gzip must fully decompress and contain a GRIB2 message. A
    bare GRIB2 payload is also accepted. Short or mid-stream files raise
    TruncatedMrmsError so the caller can re-download or skip.
    """
    if len(payload) < _MIN_MRMS_BYTES:
        raise TruncatedMrmsError(f"{source} response too small ({len(payload)} bytes)")
    raw: bytes
    if len(payload) >= 2 and payload[0] == 0x1F and payload[1] == 0x8B:
        try:
            raw = gzip.decompress(payload)
        except (EOFError, gzip.BadGzipFile, OSError, zlib.error) as exc:
            raise TruncatedMrmsError(
                f"{source} gzip is truncated or corrupt ({exc})"
            ) from exc
    elif payload.startswith(b"GRIB"):
        raw = payload
    else:
        raise TruncatedMrmsError(f"{source} is not a GRIB2 or gzipped GRIB2 file")
    if not raw.startswith(b"GRIB"):
        raise TruncatedMrmsError(f"{source} gzip did not contain a GRIB2 message")


def _request(url: str, timeout: int, user_agent: str) -> bytes:
    req = Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    with urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
        length = resp.headers.get("Content-Length")
        if length:
            try:
                expected = int(length)
            except ValueError:
                expected = 0
            if expected > 0 and len(payload) < expected:
                raise TruncatedMrmsError(
                    f"short read: got {len(payload)} bytes, Content-Length {expected}"
                )
        return payload


def _download_validated(
    url: str,
    dest: Path,
    timeout: int,
    user_agent: str,
    *,
    source: str,
    attempts: int = 2,
) -> Path:
    """GET url, validate the payload, write dest. Re-download once on truncations."""
    last: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            payload = _request(url, timeout, user_agent)
            validate_mrms_payload(payload, source=source)
            dest.write_bytes(payload)
            log.info("Saved %s (%d bytes)", dest, dest.stat().st_size)
            return dest
        except TruncatedMrmsError as exc:
            last = exc
            log.warning(
                "MRMS input truncated or corrupt (%s) attempt=%d/%d",
                exc,
                attempt,
                attempts,
            )
            if dest.exists():
                dest.unlink()
            if attempt < attempts:
                log.info("Re-downloading once from %s", url)
    raise TruncatedMrmsError(
        f"MRMS input still truncated or corrupt after {attempts} downloads: {last}"
    ) from last


def download_latest_mrms(cfg: CookerConfig, dest_dir: Path) -> Path:
    """Download the latest CONUS field for cfg.product_id and return the gzip path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    try:
        return _download_ncep(cfg, dest_dir)
    except Exception as exc:  # noqa: BLE001 — fall back to S3
        errors.append(f"NCEP: {exc}")
        log.warning("NCEP latest failed (%s); trying NOAA MRMS on AWS S3", exc)
    try:
        return _download_s3_latest(cfg, dest_dir)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"S3: {exc}")
        raise IngestError(
            "Could not ingest NOAA MRMS from NCEP or AWS Open Data: "
            + " | ".join(errors)
        ) from exc


def _download_ncep(cfg: CookerConfig, dest_dir: Path) -> Path:
    url = cfg.mrms_latest_url
    log.info("Downloading MRMS %s latest from NCEP %s", cfg.product_id, url)
    dest = dest_dir / f"MRMS_{cfg.product.mrms_name}.latest.grib2.gz"
    return _download_validated(
        url,
        dest,
        cfg.mrms_timeout_seconds,
        cfg.user_agent,
        source="NCEP",
    )


@dataclass(frozen=True)
class MrmsScan:
    """One real MRMS object. `valid_time` comes from the filename, not a guess."""

    valid_time: datetime
    key: str


def download_ncep_latest(cfg: CookerConfig, dest_dir: Path) -> Path:
    """Download the NCEP `.latest` object for cfg.product."""
    return _download_ncep(cfg, dest_dir)


def download_s3_key(cfg: CookerConfig, key: str, dest_dir: Path) -> Path:
    """Download one noaa-mrms-pds object and return the local gzip path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://{cfg.mrms_s3_bucket}.s3.amazonaws.com/{key}"
    log.info("Downloading MRMS from AWS Open Data %s", url)
    dest = dest_dir / Path(key).name
    return _download_validated(
        url,
        dest,
        cfg.mrms_timeout_seconds,
        cfg.user_agent,
        source="S3",
    )


def list_recent_s3_scans(
    cfg: CookerConfig,
    *,
    max_age: timedelta,
    now: Optional[datetime] = None,
) -> list[MrmsScan]:
    """Real S3 scans whose filename time falls inside the rolling window.

    Newest first. Files without a ``YYYYMMDD-HHMMSS`` stamp are ignored.
    Listings are paginated so a full day is not truncated to the first page
    (S3 returns keys in lexicographic order, so the latest file is last).
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    cutoff = moment - max_age
    future = moment + timedelta(minutes=10)
    found: dict[datetime, str] = {}
    for day in (moment, moment - timedelta(days=1)):
        prefix = f"{cfg.mrms_s3_prefix}/{day.strftime('%Y%m%d')}/"
        for key in _list_s3_grib_keys(cfg, prefix):
            when = parse_filename_time(Path(key))
            if when is None or when < cutoff or when > future:
                continue
            found.setdefault(when, key)
    scans = [MrmsScan(when, key) for when, key in found.items()]
    scans.sort(key=lambda scan: scan.valid_time, reverse=True)
    return scans


def _download_s3_latest(cfg: CookerConfig, dest_dir: Path) -> Path:
    now = datetime.now(timezone.utc)
    key = None
    for day in (now, now - timedelta(days=1)):
        prefix = f"{cfg.mrms_s3_prefix}/{day.strftime('%Y%m%d')}/"
        keys = _list_s3_grib_keys(cfg, prefix)
        if keys:
            key = sorted(keys)[-1]
            break
    if not key:
        raise IngestError("No recent MRMS objects in noaa-mrms-pds")
    return download_s3_key(cfg, key, dest_dir)


def _list_s3_grib_keys(cfg: CookerConfig, prefix: str) -> list[str]:
    keys: list[str] = []
    token: Optional[str] = None
    seen_tokens: set[str] = set()
    for _page in range(20):
        url = (
            f"https://{cfg.mrms_s3_bucket}.s3.amazonaws.com/"
            f"?list-type=2&prefix={prefix}"
        )
        if token:
            url += f"&continuation-token={quote(token, safe='')}"
        xml = _request(url, cfg.mrms_timeout_seconds, cfg.user_agent)
        root = ET.fromstring(xml)
        for key in _xml_values(root, "Key"):
            if key.endswith(".grib2.gz"):
                keys.append(key)
        truncated = _xml_values(root, "IsTruncated")
        if not truncated or truncated[0].lower() != "true":
            break
        nxt = _xml_values(root, "NextContinuationToken")
        if not nxt or nxt[0] in seen_tokens:
            break
        token = nxt[0]
        seen_tokens.add(token)
    return keys


def _xml_values(root: ET.Element, local: str) -> list[str]:
    suffix = "}" + local
    values: list[str] = []
    for node in root.iter():
        if node.tag == local or node.tag.endswith(suffix):
            if node.text and node.text.strip():
                values.append(node.text.strip())
    return values


_TIME_RE = re.compile(r"(\d{8})-(\d{6})")


def parse_filename_time(path: Path):
    match = _TIME_RE.search(path.name)
    if not match:
        return None
    return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    )
