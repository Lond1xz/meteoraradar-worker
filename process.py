#!/usr/bin/env python3
"""Build and publish a regional SEVIRI IR+VIS satellite composite.

Input: EUMETSAT EO:EUM:DAT:MSG:HRSEVIRI native (.nat) products.
Output: transparent Web-Mercator PNGs and a one-hour manifest in Supabase Storage.

The IR palette is a project-owned LUT stored in config/irvis_palette.yaml.  The
visible cloud mask is intentionally conservative and heuristic: HRV alone is
not a scientific cloud mask, so bright snow/ice or bright land can occasionally
be mistaken for cloud.  A dedicated NWC SAF cloud-mask product would be needed
for a fully physical cloud/clear-sky separation.
"""
from __future__ import annotations

import argparse
import bz2
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import eumdac
import numpy as np
import yaml
from PIL import Image
from pyproj import CRS, Transformer
from pyresample.geometry import AreaDefinition
from scipy.ndimage import gaussian_filter, map_coordinates
from satpy import Scene
from botocore.config import Config

LOG = logging.getLogger("irvis-worker")
COLLECTION_ID = "EO:EUM:DAT:MSG:HRSEVIRI"  # полный диск, раз в 15 минут (запасной)
RSS_COLLECTION_ID = "EO:EUM:DAT:MSG:MSG15-RSS"  # Rapid Scan, раз в 5 минут
STYLE = 3  # увеличить при смене раскраски: старые кадры пересоберутся
HISTORY_MINUTES = 60
STEP_MINUTES = 10
TIME_BUDGET_S = 22 * 60
REGION = {"west": 21.0, "south": 43.0, "east": 55.0, "north": 62.0}
OUTPUT_RESOLUTION_M = 1000
TEMP_STEP_PX = 4  # сетка температур для клика: 4 км
S3_PREFIX = "irvis"
MANIFEST_KEY = f"{S3_PREFIX}/manifest.json"
FRAME_PREFIX = f"{S3_PREFIX}/frames/"
FRAME_RETENTION_MINUTES = 90
MANIFEST_WINDOW_MINUTES = 65
MAX_PRODUCT_AGE_MINUTES = 180


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def env_required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_palette(path: Path) -> list[tuple[float, tuple[int, int, int]]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    stops = raw.get("stops") if isinstance(raw, dict) else None
    if not isinstance(stops, list) or len(stops) < 2:
        raise ValueError(f"Invalid palette file: {path}")
    palette: list[tuple[float, tuple[int, int, int]]] = []
    for stop in stops:
        temp = float(stop["temperature_c"])
        colour = str(stop["color"]).strip().lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", colour):
            raise ValueError(f"Invalid colour in palette: {stop!r}")
        rgb = tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))
        palette.append((temp, rgb))
    palette.sort(key=lambda item: item[0], reverse=True)
    if palette[0][0] != -20.0 or palette[-1][0] != -80.0:
        raise ValueError("The palette must start at -20°C and end at -80°C")
    return palette


def palette_rgb(temp_c: np.ndarray, palette: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate the configured LUT; result is uint8 RGB."""
    # np.interp expects ascending input temperatures.
    temps = np.asarray([p[0] for p in palette][::-1], dtype=np.float32)
    cols = np.asarray([p[1] for p in palette][::-1], dtype=np.float32)
    safe = np.nan_to_num(temp_c, nan=-20.0, posinf=-20.0, neginf=-100.0)
    channels = [np.interp(safe, temps, cols[:, channel]) for channel in range(3)]
    return np.stack(channels, axis=-1).clip(0, 255).astype(np.uint8)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def normalise_hrv_reflectance(hrv: np.ndarray) -> np.ndarray:
    """Return HRV reflectance in percent, regardless of Satpy's unit scale."""
    result = np.asarray(hrv, dtype=np.float32)
    finite = result[np.isfinite(result)]
    if finite.size and np.nanpercentile(finite, 99) <= 1.5:
        result = result * 100.0
    return np.clip(result, 0.0, 100.0)


def estimate_cloud_alpha(hrv_percent: np.ndarray, bt_kelvin: np.ndarray) -> np.ndarray:
    """Estimate cloud coverage from HRV brightness, texture and IR temperature.

    This is a visual mask, not a replacement for an operational cloud-mask
    retrieval.  It favours bright cloud features and cold cloud tops while
    keeping low-texture, warm surfaces transparent wherever possible.
    """
    hrv = np.nan_to_num(hrv_percent, nan=0.0, posinf=0.0, neginf=0.0)
    bt = np.asarray(bt_kelvin, dtype=np.float32)
    bt = np.nan_to_num(bt, nan=310.0, posinf=310.0, neginf=180.0)

    background = gaussian_filter(hrv, sigma=3.0)
    texture = np.abs(hrv - background)
    bright_cloud = _sigmoid((hrv - 25.0) / 5.5)
    textured_cloud = _sigmoid((texture - 1.35) / 0.8)
    cold_cloud = _sigmoid((273.15 - bt) / 7.0) * _sigmoid((hrv - 8.0) / 7.0)

    # Warm low cloud can still be retained in greyscale when HRV is bright.
    cloud_probability = np.maximum(
        bright_cloud * (0.78 + 0.22 * textured_cloud),
        cold_cloud * 0.96,
    )
    alpha = np.clip((cloud_probability - 0.30) / 0.62, 0.0, 1.0)
    # Remove tiny isolated noisy specks without blurring the actual cloud edge.
    alpha = np.clip(gaussian_filter(alpha, sigma=0.55), 0.0, 1.0)
    return alpha


def make_composite(
    hrv: np.ndarray | None,
    bt_kelvin: np.ndarray,
    is_day: bool,
    palette: list[tuple[float, tuple[int, int, int]]],
) -> np.ndarray:
    """Цвет = строго по легенде, структура облаков = яркость (рельеф поверх цвета)."""
    bt_c = np.asarray(bt_kelvin, dtype=np.float32) - 273.15
    valid = np.isfinite(bt_c) & (bt_c >= -110.0) & (bt_c <= 60.0)
    bt_f = np.where(valid, bt_c, 10.0).astype(np.float32)

    # Подсветка с северо-запада по «высоте» облаков.
    gy, gx = np.gradient(gaussian_filter(bt_f, sigma=1.8))
    relief = np.clip(-(gx + gy) * 0.17, -0.22, 0.14)

    if is_day and hrv is not None:
        vis = normalise_hrv_reflectance(np.nan_to_num(hrv, nan=0.0))
        # Зимой солнце низко: растягиваем яркость по самым светлым облакам.
        top = float(np.clip(np.percentile(vis[::4, ::4], 99), 25.0, 70.0))
        norm = np.clip((vis - 2.0) / (top - 2.0), 0.0, 1.0)
        detail = norm - gaussian_filter(norm, sigma=6.0)
        detail = detail + (norm - gaussian_filter(norm, sigma=1.5)) * 0.8  # мелкая фактура HRV
        gray = np.clip(norm ** 0.85 + detail * 0.9, 0.0, 1.0) * 235.0 + 10.0
        alpha = estimate_cloud_alpha(np.clip(vis * 64.0 / top, 0.0, 100.0), bt_kelvin) * 0.97
    else:
        detail = (gaussian_filter(bt_f, sigma=6.0) - bt_f) / 14.0
        gray = np.clip((10.0 - bt_f) / 55.0 + detail * 0.8 + relief * 0.6, 0.0, 1.0) * 215.0 + 25.0
        alpha = np.clip((-8.0 - bt_f) / 12.0, 0.0, 1.0) * 0.9

    # Тени и гребни меняют только яркость, оттенок остаётся как в легенде.
    shade = np.clip(1.0 + relief + detail * 1.3, 0.62, 1.10)[..., None]
    mix = (np.clip((-20.0 - bt_f) / 6.0, 0.0, 1.0) * 0.92)[..., None]
    color = palette_rgb(bt_f, palette).astype(np.float32) * shade
    rgb = gray[..., None] * (1.0 - mix) + color * mix
    alpha = np.maximum(alpha, mix[..., 0] * 1.02) * valid

    rgba = np.zeros((*bt_c.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 250.0, 0, 250).astype(np.uint8)
    return rgba


def solar_elevation_grid(lons: np.ndarray, lats: np.ndarray, when: datetime) -> np.ndarray:
    """Vectorised NOAA-style solar elevation estimate (degrees)."""
    when = as_utc(when)
    day = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60.0 + when.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (day - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )
    true_solar_minutes = (hour * 60.0 + eqtime + 4.0 * lons) % 1440.0
    hour_angle = np.deg2rad(true_solar_minutes / 4.0 - 180.0)
    lat_rad = np.deg2rad(lats)
    cos_zenith = (np.sin(lat_rad) * math.sin(decl) +
                  np.cos(lat_rad) * math.cos(decl) * np.cos(hour_angle))
    return 90.0 - np.rad2deg(np.arccos(np.clip(cos_zenith, -1.0, 1.0)))


def region_is_day(when: datetime) -> bool:
    """Use a coarse grid to switch to IR-only only when the region is dark."""
    lon = np.linspace(REGION["west"], REGION["east"], 31, dtype=np.float32)
    lat = np.linspace(REGION["south"], REGION["north"], 25, dtype=np.float32)
    lons, lats = np.meshgrid(lon, lat)
    elevation = solar_elevation_grid(lons, lats, when)
    lit_fraction = float(np.mean(elevation > 2.0))
    return lit_fraction >= 0.12


def web_mercator_area() -> tuple[AreaDefinition, list[float], int, int]:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    min_x, min_y = transformer.transform(REGION["west"], REGION["south"])
    max_x, max_y = transformer.transform(REGION["east"], REGION["north"])
    extent = [float(min_x), float(min_y), float(max_x), float(max_y)]
    width = int(math.ceil((max_x - min_x) / OUTPUT_RESOLUTION_M))
    height = int(math.ceil((max_y - min_y) / OUTPUT_RESOLUTION_M))
    area = AreaDefinition(
        "irvis_europe_web_mercator",
        "IR+VIS Super HD · Europe sector",
        "irvis_europe_web_mercator",
        CRS.from_epsg(3857).to_dict(),
        width,
        height,
        extent,
    )
    return area, extent, width, height


def product_sensing_time(product: Any) -> datetime | None:
    for attr in ("sensing_start", "sensing_end", "created"):
        try:
            value = getattr(product, attr, None)
        except Exception:
            value = None
        if isinstance(value, datetime):
            return as_utc(value)
    return None


def nominal_time(value: datetime) -> datetime:
    value = value + timedelta(seconds=90)
    return value.replace(minute=value.minute - value.minute % 5, second=0, microsecond=0)


def find_products(datastore: Any, collection_id: str, step: int | None) -> dict[datetime, Any]:
    """Снимки за последний час от самого свежего доступного: {время: product}."""
    now = utc_now()
    found = datastore.get_collection(collection_id).search(
        dtstart=(now - timedelta(hours=4)).replace(tzinfo=None),
        dtend=now.replace(tzinfo=None),
    )
    slots: dict[datetime, Any] = {}
    for product in found:
        sensed = product_sensing_time(product)
        if not sensed:
            continue
        slot = nominal_time(sensed)
        if (step and slot.minute % step) or (now - slot).total_seconds() > MAX_PRODUCT_AGE_MINUTES * 60:
            continue
        slots[slot] = product
    if not slots:
        return {}
    start = max(slots) - timedelta(minutes=HISTORY_MINUTES)
    return {t: p for t, p in slots.items() if t >= start}


def download_native_file(product: Any, workdir: Path) -> Path:
    archive_path = workdir / "product.zip"
    LOG.info("Downloading full product archive: %s", product)
    with product.open() as source, archive_path.open("wb") as destination:
        shutil.copyfileobj(source, destination)

    if not archive_path.is_file() or archive_path.stat().st_size < 1024:
        raise RuntimeError("The downloaded product archive is empty or incomplete")

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(workdir)
        archive_path.unlink(missing_ok=True)
    else:
        # На случай если EUMETSAT отдал напрямую несжатый .nat
        direct_nat = workdir / "hrseviri.nat"
        archive_path.rename(direct_nat)

    # Распаковываем .nat.bz2, если внутри архива файл был дополнительно сжат
    for bz2_file in workdir.rglob("*.nat.bz2"):
        unpacked = bz2_file.with_suffix("")
        with bz2.open(bz2_file, "rb") as source, unpacked.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        bz2_file.unlink(missing_ok=True)

    nat_files = list(workdir.rglob("*.nat"))
    if not nat_files:
        raise RuntimeError("No .nat file found after extracting the product archive")

    final_path = nat_files[0]
    if final_path.stat().st_size < 1024:
        raise RuntimeError("The extracted native SEVIRI file is empty or incomplete")

    LOG.info("Extracted native file: %s (%.1f MiB)", final_path.name, final_path.stat().st_size / (1024 * 1024))
    return final_path



def temp_grid_path(frame: Path) -> Path:
    return frame.with_name(frame.stem + "_t.png")


def sample_to_grid(data: Any, extent: list[float], width: int, height: int) -> np.ndarray:
    """Билинейная выборка на сетку карты. Из файла читается только нужный кусок снимка."""
    area = data.attrs["area"]
    parts = getattr(area, "defs", None) or [area]  # HRV полного диска состоит из двух окон
    min_x, min_y, max_x, max_y = extent
    xs = min_x + (np.arange(width) + 0.5) * (max_x - min_x) / width
    ys = max_y - (np.arange(height) + 0.5) * (max_y - min_y) / height
    out = np.full((height, width), np.nan, dtype=np.float32)
    first_row = 0
    for part in parts:
        rows_n, cols_n = part.shape
        to_sat = Transformer.from_crs("EPSG:3857", part.crs, always_xy=True)
        x0, y0, x1, y1 = part.area_extent
        for top in range(0, height, 512):  # полосами, чтобы не расходовать память
            gx, gy = np.meshgrid(xs, ys[top:top + 512])
            px, py = to_sat.transform(gx, gy)
            col = ((px - x0) / (x1 - x0) * cols_n - 0.5).astype(np.float32)
            row = ((y1 - py) / (y1 - y0) * rows_n - 0.5).astype(np.float32)
            inside = (col >= 0) & (col <= cols_n - 1) & (row >= 0) & (row <= rows_n - 1)
            if not inside.any():
                continue
            c, r = col[inside], row[inside]
            c0, c1 = int(c.min()), min(int(c.max()) + 2, cols_n)
            r0, r1 = int(r.min()), min(int(r.max()) + 2, rows_n)
            block = np.asarray(data[first_row + r0:first_row + r1, c0:c1].values, dtype=np.float32)
            out[top:top + 512][inside] = map_coordinates(block, [r - r0, c - c0], order=1, mode="nearest")
        first_row += rows_n
    return out


def render_scan(native_file: Path, scan_time: datetime, palette: list[tuple[float, tuple[int, int, int]]], output: Path) -> tuple[list[float], int, int, bool]:
    is_day = region_is_day(scan_time)
    area, extent, width, height = web_mercator_area()
    LOG.info("Rendering %s scan; daylight=%s; target=%dx%d", scan_time.isoformat(), is_day, width, height)

    scene = Scene(
        filenames=[str(native_file)],
        reader="seviri_l1b_native",
    )
    channels = ["IR_108"] + (["HRV"] if is_day else [])
    scene.load(channels, upper_right_corner="NE")
    bt = sample_to_grid(scene["IR_108"], extent, width, height)
    hrv = sample_to_grid(scene["HRV"], extent, width, height) if is_day else None
    if bt.ndim != 2 or bt.shape != (height, width):
        raise RuntimeError(f"Unexpected IR_108 shape after resampling: {bt.shape}; expected {(height, width)}")
    if hrv is not None and hrv.shape != bt.shape:
        raise RuntimeError(f"HRV and IR_108 grids do not match: {hrv.shape} vs {bt.shape}")

    rgba = make_composite(hrv, bt, is_day, palette)
    Image.fromarray(rgba, mode="RGBA").save(output, format="WEBP", quality=92, method=4)
    # Серый PNG: значение = °C + 120, 0 = нет данных.
    sample = bt[::TEMP_STEP_PX, ::TEMP_STEP_PX] - 273.15
    coded = np.where(np.isfinite(sample), np.clip(np.rint(sample) + 120, 1, 255), 0)
    Image.fromarray(coded.astype(np.uint8), mode="L").save(temp_grid_path(output), optimize=True)
    LOG.info("Saved %s (%.1f MiB)", output, output.stat().st_size / (1024 * 1024))
    return extent, width, height, is_day


def make_s3_client() -> tuple[Any, str, str]:
    endpoint = env_required("S3_ENDPOINT").rstrip("/")
    region = env_required("S3_REGION")  # Supabase requires the configured project region.
    access_key = env_required("S3_ACCESS_KEY")
    secret_key = env_required("S3_SECRET_KEY")
    bucket = env_required("S3_BUCKET")
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    return client, bucket, endpoint


def public_base_from_endpoint(endpoint: str, bucket: str) -> str | None:
    """Derive the public Storage URL from a standard Supabase S3 endpoint."""
    parsed = urlparse(endpoint)
    host = parsed.hostname or ""
    ref = None
    if host.endswith(".storage.supabase.co"):
        ref = host[: -len(".storage.supabase.co")]
    elif host.endswith(".supabase.co"):
        ref = host[: -len(".supabase.co")]
    if not ref:
        return None
    scheme = parsed.scheme or "https"
    return f"{scheme}://{ref}.supabase.co/storage/v1/object/public/{bucket}/{S3_PREFIX}"


def frame_time_from_key(key: str) -> datetime | None:
    name = Path(key).name
    match = re.fullmatch(r"irvis_(\d{8}T\d{4}Z)\.webp", name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def upload_frame(client: Any, bucket: str, key: str, local_file: Path, scan_time: datetime, is_day: bool) -> None:
    with local_file.open("rb") as stream:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentType="image/webp",
            CacheControl="public, max-age=3600, immutable",
            Metadata={"scan-time": as_utc(scan_time).isoformat(), "mode": "day" if is_day else "night"},
        )


def cleanup_old_frames(client: Any, bucket: str, now: datetime) -> None:
    cutoff = now - timedelta(minutes=FRAME_RETENTION_MINUTES)
    paginator = client.get_paginator("list_objects_v2")
    delete_batch: list[dict[str, str]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=FRAME_PREFIX):
        for item in page.get("Contents", []):
            modified = item.get("LastModified")
            if modified and as_utc(modified) < cutoff:
                delete_batch.append({"Key": item["Key"]})
                if len(delete_batch) >= 500:
                    client.delete_objects(Bucket=bucket, Delete={"Objects": delete_batch, "Quiet": True})
                    delete_batch = []
    if delete_batch:
        client.delete_objects(Bucket=bucket, Delete={"Objects": delete_batch, "Quiet": True})


def update_manifest(client: Any, bucket: str, endpoint: str, extent: list[float], width: int, height: int, now: datetime) -> None:
    cutoff = now - timedelta(minutes=MANIFEST_WINDOW_MINUTES)
    frames: list[dict[str, Any]] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=FRAME_PREFIX):
        for item in page.get("Contents", []):
            key = item["Key"]
            scan_time = frame_time_from_key(key)
            if not key.endswith(".webp"):
                continue
            if scan_time is None:
                # LastModified keeps older frames discoverable if the key format changes.
                modified = item.get("LastModified")
                scan_time = as_utc(modified) if modified else None
            if scan_time is None or scan_time < cutoff:
                continue
            mode = None
            try:
                metadata = client.head_object(Bucket=bucket, Key=key).get("Metadata", {})
                mode = metadata.get("mode")
            except Exception as exc:
                LOG.warning("Could not read frame metadata for %s: %s", key, exc)
            frame = {
                "file": key[len(S3_PREFIX) + 1:],
                "time": scan_time.isoformat().replace("+00:00", "Z"),
                "timestamp": int(scan_time.timestamp()),
            }
            if mode in ("day", "night"):
                frame["mode"] = mode
            frames.append(frame)
    frames.sort(key=lambda frame: frame["timestamp"])
    manifest: dict[str, Any] = {
        "product": COLLECTION_ID,
        "updated_at": now.isoformat().replace("+00:00", "Z"),
        "projection": "EPSG:3857",
        "bounds": REGION,
        "extent_3857": extent,
        "width": width,
        "height": height,
        "frames": frames,
        "frame_count": len(frames),
    }
    public_base = public_base_from_endpoint(endpoint, bucket)
    if public_base:
        manifest["public_base_url"] = public_base
    body = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    client.put_object(
        Bucket=bucket,
        Key=MANIFEST_KEY,
        Body=body,
        ContentType="application/json; charset=utf-8",
        CacheControl="no-cache, no-store, must-revalidate",
    )
    LOG.info("Updated %s with %d frames", MANIFEST_KEY, len(frames))


def local_publish(out_dir: Path, png: Path | None, is_day: bool, extent: list[float], width: int, height: int, now: datetime) -> None:
    """Кладёт кадр в OUTPUT_DIR, оставляет последний час и пишет manifest.json."""
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    known = read_local_frames(out_dir)
    if png is not None:
        shutil.copy2(png, frames_dir / png.name)
        shutil.copy2(temp_grid_path(png), frames_dir / temp_grid_path(png).name)
        known[f"frames/{png.name}"] = "day" if is_day else "night"
    times = {f"frames/{f.name}": frame_time_from_key(f.name) for f in frames_dir.glob("irvis_*.webp")}
    newest = max((t for r, t in times.items() if t and r in known), default=now)
    frames: list[dict[str, Any]] = []
    for rel, scan_time in sorted(times.items()):
        if scan_time is None or rel not in known or scan_time < newest - timedelta(minutes=MANIFEST_WINDOW_MINUTES):
            (out_dir / rel).unlink()
            temp_grid_path(out_dir / rel).unlink(missing_ok=True)
            continue
        frames.append({
            "file": rel,
            "time": scan_time.isoformat().replace("+00:00", "Z"),
            "timestamp": int(scan_time.timestamp()),
            "mode": known[rel],
        })
    keep = {f["file"] for f in frames}
    keep |= {temp_grid_path(Path(f)).as_posix() for f in keep}
    for file in frames_dir.glob("irvis_*"):
        if f"frames/{file.name}" not in keep:
            file.unlink()
    manifest: dict[str, Any] = {
        "style": STYLE,
        "updated_at": now.isoformat().replace("+00:00", "Z"),
        "projection": "EPSG:3857",
        "bounds": REGION,
        "extent_3857": extent,
        "width": width,
        "height": height,
        "frames": frames,
        "frame_count": len(frames),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    LOG.info("Manifest: %d frames", len(frames))


def read_local_frames(out_dir: Path) -> dict[str, str]:
    """Уже готовые кадры в текущей раскраске: {файл: day/night}."""
    try:
        data = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        if data.get("style") != STYLE:
            return {}
        return {f["file"]: f.get("mode", "day") for f in data["frames"] if (out_dir / f["file"]).is_file()}
    except Exception as exc:
        LOG.warning("No usable previous manifest: %s", exc)
        return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--palette", default="config/irvis_palette.yaml", help="Path to the custom IR LUT YAML")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep the downloaded native file and rendered PNG")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    palette = load_palette(Path(args.palette))
    user = env_required("EUMETSAT_USER")
    password = env_required("EUMETSAT_PASS")
    out_env = os.getenv("OUTPUT_DIR", "").strip()
    out_dir = Path(out_env) if out_env else None
    if out_dir is None:
        client, bucket, endpoint = make_s3_client()
    else:
        client = bucket = endpoint = None  # режим «папка»: S3 не нужен

    area, extent, width, height = web_mercator_area()
    datastore = eumdac.DataStore(eumdac.AccessToken((user, password)))
    started = time.monotonic()
    have: set[str] = set()
    if out_dir is not None:
        have = {Path(name).name for name in read_local_frames(out_dir)}
    else:
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=FRAME_PREFIX):
            have.update(Path(item["Key"]).name for item in page.get("Contents", []))

    def process(slots: dict[datetime, Any]) -> int:
        """Достраивает недостающие кадры, свежие первыми. Возвращает число доступных."""
        ok = 0
        for scan_time in sorted(slots, reverse=True):
            name = f"irvis_{scan_time:%Y%m%dT%H%MZ}.webp"
            if name in have:
                ok += 1
                continue
            if time.monotonic() - started > TIME_BUDGET_S:
                break
            try:
                with tempfile.TemporaryDirectory(prefix="irvis-") as temp_dir:
                    workdir = Path(temp_dir)
                    native = download_native_file(slots[scan_time], workdir)
                    png = workdir / name
                    _, _, _, is_day = render_scan(native, scan_time, palette, png)
                    if out_dir is not None:
                        local_publish(out_dir, png, is_day, extent, width, height, utc_now())
                    else:
                        upload_frame(client, bucket, FRAME_PREFIX + name, png, scan_time, is_day)
                        grid = temp_grid_path(png)
                        client.upload_file(str(grid), bucket, FRAME_PREFIX + grid.name, ExtraArgs={"ContentType": "image/png"})
                have.add(name)
                ok += 1
            except Exception as exc:
                LOG.warning("Scan %s failed: %s", scan_time, exc)
                if ok == 0:
                    break  # источник, похоже, недоступен: переходим к запасному
        return ok

    try:
        rss = find_products(datastore, RSS_COLLECTION_ID, STEP_MINUTES)
    except Exception as exc:
        LOG.warning("Rapid Scan unavailable: %s", exc)
        rss = {}
    rss_ok = process(rss)
    # Rapid Scan на паузе или нет доступа: берём полный диск (шаг 15 минут).
    stale = not rss or (utc_now() - max(rss)).total_seconds() > 45 * 60
    if not rss_ok or stale:
        process(find_products(datastore, COLLECTION_ID, None))

    if out_dir is not None:
        local_publish(out_dir, None, False, extent, width, height, utc_now())
    else:
        cleanup_old_frames(client, bucket, utc_now())
        update_manifest(client, bucket, endpoint, extent, width, height, utc_now())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
