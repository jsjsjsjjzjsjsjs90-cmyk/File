#!/usr/bin/env python3
"""Verify one BitChord playback flow through EOF and full audio decode.

Flow per run: one manifest request, one search request, one stream request, and
one unbounded media GET. The media URL is never printed. This is intentionally
not a Range stress test; it verifies that one playable rendition can be read
and decoded from start to EOF.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

USER_AGENT = "BitChord/v1.10"
CHUNK_SIZE = 256 * 1024


def fail(message: str, base: str | None = None) -> int:
    prefix = f"[{base}] " if base else ""
    print(f"FAIL: {prefix}{message}", file=sys.stderr)
    return 1


def get_json(base: str, path: str, timeout: float) -> tuple[int, dict[str, str], Any]:
    request = Request(
        base.rstrip("/") + path,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
        return response.status, dict(response.headers.items()), json.loads(body.decode("utf-8"))


def safe_stream_fields(stream: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "format", "codec", "container", "quality", "sampleRate", "bitDepth",
        "manifest", "encrypted", "source", "provider",
    )
    return {key: stream.get(key) for key in allowed if key in stream}


def decode_id_payload(track_id: str) -> dict[str, Any]:
    """Strip any qobuz_ prefix and decode the Base64 segment before the suffix."""
    match = re.search(r"(?:^|::|_)qobuz_([A-Za-z0-9\-]+?)(?:_([A-Za-z0-9\-_]+))?$", track_id)
    if not match:
        return {"rawAfterPrefix": None, "base64": None, "decoded": None, "suffix": None}

    b64_part, suffix = match.group(1), match.group(2)
    raw_after_prefix = f"{b64_part}_{suffix}" if suffix else b64_part
    decoded_text = None
    try:
        padded = b64_part + "=" * (-len(b64_part) % 4)
        decoded_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        candidate = decoded_bytes.decode("utf-8")
        if candidate.isprintable():
            decoded_text = candidate
    except Exception:
        decoded_text = None

    return {
        "rawAfterPrefix": raw_after_prefix,
        "base64": b64_part,
        "decoded": decoded_text,
        "suffix": f"_{suffix}" if suffix else None,
    }

def resolve_source_info(
    base: str,
    manifest: dict[str, Any],
    track: dict[str, Any],
    track_id: str,
    stream: dict[str, Any],
    media_url: str,
) -> dict[str, Any]:
    """Identify the active upstream/addon source without exposing signed media URLs."""
    payload = decode_id_payload(track_id)
    decoded_value = payload.get("decoded")

    explicit_source = (
        stream.get("source")
        or stream.get("provider")
        or track.get("source")
        or track.get("provider")
    )

    decoded_prefix = decoded_value.split(":", 1)[0] if isinstance(decoded_value, str) and ":" in decoded_value else None
    addon_name = manifest.get("name") if isinstance(manifest.get("name"), str) else None
    media_host = urlparse(media_url).netloc or None

    active_source = (
        str(explicit_source)
        if isinstance(explicit_source, str) and explicit_source.strip()
        else (decoded_prefix or addon_name or urlparse(base).netloc)
    )
    return {
        "active": active_source,
        "decoded": decoded_value,
        "rawAfterPrefix": payload.get("rawAfterPrefix"),
        "suffix": payload.get("suffix"),
        "addonBase": base,
        "addonName": addon_name,
        "mediaHost": media_host,
    }


def run_ffprobe(path: str, timeout: float) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError("ffprobe rejected the completed media file")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("ffprobe returned invalid metadata") from error
    streams = data.get("streams")
    if not isinstance(streams, list) or not any(item.get("codec_type") == "audio" for item in streams if isinstance(item, dict)):
        raise RuntimeError("decoded file has no audio stream")
    return data


def run_ffmpeg_decode(path: str, timeout: float) -> None:
    command = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "null", "-"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg reported a decode error at or before EOF")


def run(args: argparse.Namespace) -> int:
    base = args.base.rstrip("/")
    started = time.perf_counter()

    try:
        manifest_started = time.perf_counter()
        manifest_status, _, manifest = get_json(base, "/manifest.json", args.timeout)
        manifest_ms = (time.perf_counter() - manifest_started) * 1000
        if manifest_status != 200 or not isinstance(manifest, dict):
            return fail(f"manifest HTTP {manifest_status}", base=base)
        resources = {str(value).lower() for value in manifest.get("resources", [])}
        if not {"search", "stream"}.issubset(resources):
            return fail("manifest does not advertise search and stream", base=base)

        query = urlencode({"q": args.title, "quality": args.quality, "atmos": args.atmos})
        search_started = time.perf_counter()
        search_status, _, search = get_json(base, "/search?" + query, args.timeout)
        search_ms = (time.perf_counter() - search_started) * 1000
        tracks = search.get("tracks", []) if isinstance(search, dict) else []
        if search_status != 200 or not isinstance(tracks, list) or not tracks:
            return fail(f"search HTTP {search_status} returned no tracks", base=base)

        track = next((item for item in tracks if isinstance(item, dict)), None)
        track_id = track.get("id") if isinstance(track, dict) else None
        if not isinstance(track_id, str) or not track_id:
            return fail("search result has no usable track id", base=base)

        stream_path = "/stream/" + quote(track_id, safe="") + "?" + urlencode({
            "quality": args.quality,
            "atmos": args.atmos,
        })
        stream_started = time.perf_counter()
        stream_status, _, stream = get_json(base, stream_path, args.timeout)
        stream_ms = (time.perf_counter() - stream_started) * 1000
        if stream_status != 200 or not isinstance(stream, dict):
            return fail(f"stream HTTP {stream_status}", base=base)
        media_url = stream.get("url")
        if not isinstance(media_url, str) or not media_url.startswith("https://"):
            return fail("stream response has no HTTPS media URL", base=base)
        if stream.get("encrypted") is True:
            return fail("stream response is marked encrypted", base=base)

        source_info = resolve_source_info(base, manifest, track, track_id, stream, media_url)
        decoded_label = f" | decoded={source_info['decoded']}" if source_info.get("decoded") else ""
        print(f"INFO: [{base}] active source -> {source_info['active']}{decoded_label}", file=sys.stderr)

        with tempfile.NamedTemporaryFile(prefix="emika-playback-", suffix=".media", delete=False) as output:
            path = output.name
            media_request = Request(media_url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "audio/*,*/*;q=0.8",
            })
            media_started = time.perf_counter()
            with urlopen(media_request, timeout=args.timeout) as response:
                media_headers_ms = (time.perf_counter() - media_started) * 1000
                status = response.status
                if status != 200:
                    return fail(f"single media GET returned HTTP {status}; expected 200 without Range", base=base)
                content_type = response.headers.get("content-type", "")
                content_length_raw = response.headers.get("content-length")
                expected = int(content_length_raw) if content_length_raw and content_length_raw.isdigit() else None
                total = 0
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > args.max_bytes:
                        return fail(f"media exceeded safety limit of {args.max_bytes} bytes", base=base)
                    output.write(chunk)
            media_elapsed_ms = (time.perf_counter() - media_started) * 1000

        if total <= 0:
            return fail("media GET reached EOF with zero bytes", base=base)
        if expected is not None and total != expected:
            return fail(f"media reached EOF at {total} bytes, Content-Length was {expected}", base=base)

        metadata = run_ffprobe(path, args.timeout)
        run_ffmpeg_decode(path, args.timeout)
        duration = metadata.get("format", {}).get("duration") if isinstance(metadata.get("format"), dict) else None
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        media_seconds = media_elapsed_ms / 1000
        throughput_mbps = (total * 8 / 1_000_000 / media_seconds) if media_seconds > 0 else 0
        print(json.dumps({
            "ok": True,
            "base": base,
            "source": source_info,
            "flow": {"manifest": 1, "search": 1, "stream": 1, "mediaGet": 1},
            "requestLatency": {
                "manifestMs": round(manifest_ms, 1),
                "searchMs": round(search_ms, 1),
                "streamMs": round(stream_ms, 1),
                "totalMs": round(manifest_ms + search_ms + stream_ms, 1),
            },
            "track": {"id": track_id, "title": track.get("title"), "artist": track.get("artist"), "duration": track.get("duration")},
            "stream": safe_stream_fields(stream),
            "media": {
                "status": 200,
                "contentType": content_type,
                "bytesRead": total,
                "contentLength": expected,
                "eof": True,
                "decoded": True,
                "durationSeconds": duration,
                "ttfbMs": round(media_headers_ms),
                "downloadMs": round(media_elapsed_ms),
                "throughputMBps": round(total / 1_000_000 / media_seconds, 3) if media_seconds > 0 else 0,
                "throughputMbps": round(throughput_mbps, 3),
            },
            "elapsedMs": elapsed_ms,
        }, ensure_ascii=False, indent=2))
        return 0
    except HTTPError as error:
        return fail(f"HTTP {error.code} during single-call playback flow", base=base)
    except (URLError, TimeoutError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return fail(str(error), base=base)
    finally:
        if "path" in locals() and os.path.exists(path):
            os.unlink(path)


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0 or number > 900:
        raise argparse.ArgumentTypeError("must be between 0 and 900 seconds")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", nargs="+", default=["https://emikawaii.dpdns.org"],
        help="one or more BitChord addon base URLs to check, space-separated",
    )
    parser.add_argument("--title", default="Pink Blush (Remix)", help="song title to search")
    parser.add_argument("--artist", default="Dolly Babe", help="artist to include in the query")
    parser.add_argument("--quality", default="hi_res", help="BitChord quality value")
    parser.add_argument("--atmos", default="off", help="BitChord atmos value")
    parser.add_argument("--timeout", type=positive_float, default=180.0, help="timeout per request/tool")
    parser.add_argument("--max-bytes", type=int, default=512 * 1024 * 1024, help="safety limit for one media body")
    args = parser.parse_args()
    if args.artist:
        args.title = f"{args.title} {args.artist}"

    overall_rc = 0
    for base in args.base:
        run_args = argparse.Namespace(**vars(args))
        run_args.base = base
        rc = run(run_args)
        if rc != 0:
            overall_rc = rc
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())

