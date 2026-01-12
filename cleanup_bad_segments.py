import csv
import subprocess
from pathlib import Path

DIRS = [
    "/root/ai-music-detection/my_audio/segments_30s",
    "/root/ai-music-detection/my_audio/segments_15s",
    "/root/ai-music-detection/my_audio/segments_5s",
]

MIN_DURATION_S = 0.20
MIN_SIZE_BYTES = 10_000

def run(cmd):
    return subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8", errors="replace").strip()

def ffprobe_duration(path: Path) -> float:
    try:
        out = run([
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path)
        ])
        return float(out) if out else 0.0
    except Exception:
        return 0.0

def ffprobe_has_audio_stream(path: Path) -> bool:
    try:
        out = run([
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path)
        ])
        return "audio" in out.lower()
    except Exception:
        return False

def ffmpeg_decode_smoke_test(path: Path) -> bool:
    try:
        subprocess.check_output([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", "0", "-t", "0.5",
            "-i", str(path),
            "-f", "null", "-"
        ], stderr=subprocess.STDOUT)
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    all_bad = []
    total = 0

    for d in DIRS:
        folder = Path(d)
        if not folder.exists():
            continue

        bad_dir = folder / "bad_segments"
        bad_dir.mkdir(parents=True, exist_ok=True)

        for f in sorted(folder.glob("*.mp3")):
            total += 1
            size = f.stat().st_size
            dur = ffprobe_duration(f)
            has_audio = ffprobe_has_audio_stream(f)

            reasons = []
            if size < MIN_SIZE_BYTES:
                reasons.append(f"size<{MIN_SIZE_BYTES}B({size})")
            if dur < MIN_DURATION_S:
                reasons.append(f"dur<{MIN_DURATION_S}s({dur:.3f})")
            if not has_audio:
                reasons.append("no_audio_stream")

            decode_ok = True
            if reasons:
                decode_ok = ffmpeg_decode_smoke_test(f)
                if not decode_ok:
                    reasons.append("ffmpeg_decode_fail")

            if reasons:
                new_path = bad_dir / f.name
                f.rename(new_path)
                all_bad.append({
                    "folder": str(folder),
                    "file": f.name,
                    "moved_to": str(new_path),
                    "duration_s": round(dur, 3),
                    "size_bytes": size,
                    "has_audio_stream": has_audio,
                    "decode_ok": decode_ok,
                    "reasons": ",".join(reasons),
                })

    out_csv = Path("/root/ai-music-detection/bad_segments.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as w:
        writer = csv.DictWriter(w, fieldnames=[
            "folder","file","moved_to","duration_s","size_bytes",
            "has_audio_stream","decode_ok","reasons"
        ])
        writer.writeheader()
        writer.writerows(all_bad)

    print("✅ Nettoyage terminé")
    print(f"Total analysés : {total}")
    print(f"Segments déplacés : {len(all_bad)}")
    print(f"CSV : {out_csv}")

if __name__ == "__main__":
    main()
