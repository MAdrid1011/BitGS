#!/usr/bin/env python3
"""Download and verify only the BitGS dataset members required by the AE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import urllib.error
import urllib.request
import zlib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = REPOSITORY_ROOT / "datasets" / "cache"
CHECKPOINT_MANIFEST = REPOSITORY_ROOT / "datasets" / "manifests" / "checkpoints.json"
GROUND_TRUTH_MANIFEST = REPOSITORY_ROOT / "datasets" / "manifests" / "ground_truth.json"
ZIP_LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
ZIP_LOCAL_HEADER_SIGNATURE = 0x04034B50
ZIP_STORED = 0
ZIP_DEFLATED = 8
TRANSFER_CHUNK_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 120


class PreparationError(RuntimeError):
    pass


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise PreparationError(f"manifest root is not an object: {path}")
    return value


def _contained_path(relative: str) -> Path:
    path = (CACHE_ROOT / relative).resolve()
    if path != CACHE_ROOT and CACHE_ROOT not in path.parents:
        raise PreparationError(f"dataset path escapes the cache: {relative}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(TRANSFER_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected_bytes
        and _sha256(path) == expected_sha256
    )


def _range_response(
    url: str,
    start: int,
    end: int,
    timeout_seconds: int,
):
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "BitGS-AE/1.0",
            "Accept-Encoding": "identity",
        },
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout_seconds)
    except urllib.error.URLError as error:
        raise PreparationError(f"range request failed for {url}: {error}") from error
    content_range = response.headers.get("Content-Range", "")
    expected_prefix = f"bytes {start}-{end}/"
    if response.status != 206 or not content_range.startswith(expected_prefix):
        response.close()
        raise PreparationError(
            f"server did not honor byte range {start}-{end} for {url}; "
            f"status={response.status}, Content-Range={content_range!r}"
        )
    return response


def _read_exact_range(
    url: str,
    start: int,
    length: int,
    timeout_seconds: int,
) -> bytes:
    if length == 0:
        return b""
    with _range_response(url, start, start + length - 1, timeout_seconds) as response:
        value = response.read(length + 1)
    if len(value) != length:
        raise PreparationError(
            f"short byte range for {url}: expected {length}, received {len(value)}"
        )
    return value


def _zip_payload(
    url: str,
    entry_name: str,
    local_header_offset: int,
    timeout_seconds: int,
) -> tuple[int, int]:
    fixed = _read_exact_range(
        url, local_header_offset, ZIP_LOCAL_HEADER.size, timeout_seconds
    )
    (
        signature,
        _version,
        flags,
        compression,
        _time,
        _date,
        _crc32,
        _compressed_size,
        _uncompressed_size,
        name_bytes,
        extra_bytes,
    ) = ZIP_LOCAL_HEADER.unpack(fixed)
    if signature != ZIP_LOCAL_HEADER_SIGNATURE:
        raise PreparationError(f"invalid ZIP local header for {entry_name}")
    if flags & 0x1:
        raise PreparationError(f"encrypted ZIP member is unsupported: {entry_name}")
    metadata = _read_exact_range(
        url,
        local_header_offset + ZIP_LOCAL_HEADER.size,
        name_bytes + extra_bytes,
        timeout_seconds,
    )
    observed_name = metadata[:name_bytes].decode("utf-8")
    if observed_name != entry_name:
        raise PreparationError(
            f"ZIP member mismatch at offset {local_header_offset}: "
            f"{observed_name!r} != {entry_name!r}"
        )
    payload_offset = local_header_offset + ZIP_LOCAL_HEADER.size + name_bytes + extra_bytes
    return compression, payload_offset


def _download_member(
    url: str,
    record: dict,
    destination: Path,
    timeout_seconds: int,
) -> None:
    entry_name = str(record["archive_entry"])
    compressed_bytes = int(record["compressed_bytes"])
    expected_bytes = int(record.get("expected_bytes", record.get("uncompressed_bytes")))
    expected_sha256 = str(record.get("expected_sha256", record.get("sha256")))
    expected_crc32 = int(str(record.get("expected_crc32", record.get("crc32"))), 16)
    compression, payload_offset = _zip_payload(
        url, entry_name, int(record["local_header_offset"]), timeout_seconds
    )
    if compression not in (ZIP_STORED, ZIP_DEFLATED):
        raise PreparationError(
            f"unsupported ZIP compression method {compression}: {entry_name}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    crc32 = 0
    output_bytes = 0
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if compression == ZIP_DEFLATED else None
    payload_end = payload_offset + compressed_bytes - 1
    try:
        with _range_response(url, payload_offset, payload_end, timeout_seconds) as response:
            with temporary.open("wb") as output:
                remaining = compressed_bytes
                while remaining:
                    chunk = response.read(min(TRANSFER_CHUNK_BYTES, remaining))
                    if not chunk:
                        raise PreparationError(f"short ZIP payload for {entry_name}")
                    remaining -= len(chunk)
                    decoded = decompressor.decompress(chunk) if decompressor else chunk
                    if decoded:
                        output.write(decoded)
                        digest.update(decoded)
                        crc32 = zlib.crc32(decoded, crc32)
                        output_bytes += len(decoded)
                tail = decompressor.flush() if decompressor else b""
                if tail:
                    output.write(tail)
                    digest.update(tail)
                    crc32 = zlib.crc32(tail, crc32)
                    output_bytes += len(tail)
                output.flush()
                os.fsync(output.fileno())
        if decompressor is not None and not decompressor.eof:
            raise PreparationError(f"incomplete deflate stream for {entry_name}")
        if output_bytes != expected_bytes:
            raise PreparationError(
                f"size mismatch for {entry_name}: {output_bytes} != {expected_bytes}"
            )
        if digest.hexdigest() != expected_sha256:
            raise PreparationError(f"SHA-256 mismatch for {entry_name}")
        if crc32 & 0xFFFFFFFF != expected_crc32:
            raise PreparationError(f"CRC32 mismatch for {entry_name}")
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _records(components: set[str]) -> tuple[dict[str, list[tuple[str, dict, Path]]], set[str]]:
    checkpoint = _load_json(CHECKPOINT_MANIFEST)
    ground_truth = _load_json(GROUND_TRUTH_MANIFEST)
    records: dict[str, list[tuple[str, dict, Path]]] = {}
    scene_names: set[str] = set()
    if "models" in components:
        model_url = str(checkpoint["source_url"])
        for scene in checkpoint["scenes"]:
            name = str(scene["name"])
            scene_names.add(name)
            destination_root = _contained_path(f"data/{name}")
            records.setdefault(name, []).extend(
                (model_url, file_record, destination_root / str(file_record["filename"]))
                for file_record in scene["files"]
            )
    if "ground-truth" in components:
        for scene in ground_truth["scenes"]:
            name = str(scene["name"])
            scene_names.add(name)
            records.setdefault(name, []).extend(
                (
                    str(scene["url"]),
                    image_record,
                    _contained_path(str(image_record["path"])),
                )
                for image_record in scene["images"]
            )
    return records, scene_names


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare repository-local BitGS models and ground-truth images"
    )
    parser.add_argument("--scenes", nargs="+", help="scene IDs; default: all six scenes")
    parser.add_argument(
        "--components",
        nargs="+",
        choices=("models", "ground-truth"),
        default=("models", "ground-truth"),
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")

    records, available = _records(set(args.components))
    selected = available if args.scenes is None else set(args.scenes)
    unknown = selected - available
    if unknown:
        parser.error(f"unknown scenes: {sorted(unknown)}")

    failures: list[str] = []
    verified = 0
    downloaded = 0
    for scene_name in sorted(selected):
        for url, record, destination in records[scene_name]:
            expected_bytes = int(
                record.get("expected_bytes", record.get("uncompressed_bytes"))
            )
            expected_sha256 = str(record.get("expected_sha256", record.get("sha256")))
            label = destination.relative_to(CACHE_ROOT)
            if _verified(destination, expected_bytes, expected_sha256):
                verified += 1
                print(f"verified  {label}")
                continue
            if args.verify_only:
                failures.append(str(label))
                print(f"missing   {label}")
                continue
            print(f"download  {label}", flush=True)
            _download_member(url, record, destination, args.timeout_seconds)
            downloaded += 1
            print(f"ready     {label}")

    print(
        f"dataset preparation complete: verified={verified}, "
        f"downloaded={downloaded}, missing={len(failures)}"
    )
    if failures:
        print("missing or invalid files:", file=sys.stderr)
        for name in failures:
            print(f"  {name}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
