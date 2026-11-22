import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

PROJECT_DIR = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mts", ".webm"}
MAX_FRAMES = 1000


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return str(Path(executable).resolve())

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError(
            "FFmpeg was not found on PATH. Install the project's requirements.txt."
        ) from exc

    return str(Path(get_ffmpeg_exe()).resolve())


def find_video() -> Path:
    videos = [
        path for path in (PROJECT_DIR / "import").glob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if len(videos) != 1:
        raise ValueError("Expected one video in import/. Pass a video path explicitly.")
    return videos[0]


def seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite, non-negative number")
    return number


def extract_frames(
    video: Path, output: Path, fps: float, start: float, end: float | None
) -> int:
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    command = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror"]
    if start:
        command.extend(["-ss", str(start)])
    if end is not None:
        command.extend(["-t", str(end - start)])
    command.extend(["-i", str(video), "-map", "0:V:0"])

    probe = subprocess.run(
        command + [
            "-vf", f"fps={fps}:eof_action=pass",
            "-nostats", "-progress", "pipe:1", "-f", "null", "-",
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    frame_counts = [int(line[6:]) for line in probe.stdout.splitlines() if line.startswith("frame=")]
    if not frame_counts or frame_counts[-1] == 0:
        raise RuntimeError("No frames extracted. Check the video and time range.")

    fps *= min(1, MAX_FRAMES / frame_counts[-1])
    print(f"Extracting {video.name} at {fps:g} frames per second...", flush=True)
    command.extend([
        "-vf", f"fps={fps}:eof_action=pass",
        "-frames:v", str(MAX_FRAMES),
        "-q:v", "2",
        "-start_number", "1",
        "frame_%06d.jpg",
    ])

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".frames-", dir=output.parent) as temp_dir:
        images = Path(temp_dir) / "images"
        images.mkdir()
        subprocess.run(command, cwd=images, check=True)
        count = sum(1 for _ in images.glob("frame_*.jpg"))
        if not count:
            raise RuntimeError("No frames extracted. Check the video and time range.")
        images.rename(output)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Extract up to {MAX_FRAMES} JPEG frames for COLMAP.")
    parser.add_argument("video", nargs="?", type=Path, help="input video (default: the only video in import/)")
    parser.add_argument("--fps", type=seconds, default=10.0, help="maximum frames per second (default: %(default)g)")
    parser.add_argument("--start", type=seconds, default=0.0, help="start time in seconds (default: 0)")
    parser.add_argument("--end", type=seconds, help="end time in seconds from the beginning of the video")
    parser.add_argument("--output", type=Path, help="new image directory (default: output/<video name>/images)")
    parser.add_argument("--new-output", action="store_true", help="use a numbered default output directory if needed")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    if args.end is not None and args.end <= args.start:
        parser.error("--end must be greater than --start")

    try:
        video = (args.video or find_video()).resolve()
        if not video.is_file():
            raise FileNotFoundError(f"Video file not found: {video}")
        output = (args.output or PROJECT_DIR / "output" / video.stem / "images").resolve()
        if args.new_output and args.output is None:
            number = 2
            while output.exists():
                output = PROJECT_DIR / "output" / f"{video.stem}_{number}" / "images"
                number += 1
        print(f"Checking frame count for {video.name}...", flush=True)
        count = extract_frames(video, output, args.fps, args.start, args.end)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"FFmpeg failed with exit code {exc.returncode}.\n")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved {count} JPEG frames to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
