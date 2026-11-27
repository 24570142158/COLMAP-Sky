"""把视频抽取成 COLMAP 可用的 JPEG 图片序列。

本脚本是截图模块的程序文件，不保存项目成品：输出目录由调用方（点云 GUI）
指定为项目根目录下的 Screenshot/<项目名>/，或在本脚本单独使用时默认为
Screenshot/<视频文件名>/。

只依赖标准库；FFmpeg 优先取 PATH 中的可执行文件，其次使用 imageio-ffmpeg
自带的二进制。
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parent
SCREENSHOT_ROOT = ROOT / "Screenshot"
VIDEO_EXTENSIONS = (".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mts", ".webm")
MAX_FRAMES = 1000
IMAGE_PATTERN = "frame_%06d.jpg"


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return str(Path(executable).resolve())

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError(
            "找不到 FFmpeg。请把 FFmpeg 放到 PATH，或安装 video_frames/requirements.txt 中的 imageio-ffmpeg。"
        ) from exc

    return str(Path(get_ffmpeg_exe()).resolve())


def seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要一个数字") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("需要一个有限的非负数")
    return number


def prepare_output(output: Path) -> None:
    """输出目录不存在则创建；已存在且非空则拒绝，绝不覆盖或混入旧图。"""

    if output.exists():
        if not output.is_dir():
            raise RuntimeError(f"输出路径已存在且不是目录：{output}")
        if any(output.iterdir()):
            raise RuntimeError(f"输出目录已存在且非空，不会覆盖或追加：{output}")
        return
    output.mkdir(parents=True)


def video_input(video: Path, start: float, end: float | None) -> list[str]:
    command = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror"]
    if start:
        command.extend(["-ss", str(start)])
    if end is not None:
        command.extend(["-t", str(end - start)])
    command.extend(["-i", str(video), "-map", "0:V:0"])

    return command


def frame_probe_command(command, fps):
    return command + ["-vf", f"fps={fps}:eof_action=pass", "-nostats", "-progress", "pipe:1", "-f", "null", "-"]


def frame_render_command(command, output, fps, detected):
    if detected <= 0:
        raise RuntimeError("没有抽取到任何帧，请检查视频内容和时间范围。")
    effective_fps = fps * min(1.0, MAX_FRAMES / detected)
    return command + [
        "-vf", f"fps={effective_fps}:eof_action=pass",
        "-frames:v", str(MAX_FRAMES),
        "-q:v", "2",
        "-start_number", "1",
        "-nostats",
        "-progress", "pipe:1",
        str(output.resolve() / IMAGE_PATTERN),
    ]


def extract_frames(video: Path, output: Path, fps: float, start: float, end: float | None) -> int:
    command = video_input(video, start, end)
    print(f"checking frame count of {video.name} ...", flush=True)
    probe = subprocess.run(frame_probe_command(command, fps), stdout=subprocess.PIPE, text=True, check=True)
    counts = [int(line[6:]) for line in probe.stdout.splitlines() if line.startswith("frame=")]
    output.mkdir(parents=True, exist_ok=True)
    render = frame_render_command(command, output, fps, counts[-1] if counts else 0)
    process = subprocess.Popen(
        render,
        cwd=str(output),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is not None:
        for raw in process.stdout:
            line = raw.strip()
            if line.startswith("frame="):
                print(line, flush=True)
    code = process.wait()
    if code != 0:
        raise RuntimeError(f"FFmpeg 抽取失败，退出代码 {code}。")

    count = sum(1 for _ in output.glob("frame_*.jpg"))
    if count == 0:
        raise RuntimeError("没有抽取到任何帧，请检查视频内容和时间范围。")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=f"从视频抽取最多 {MAX_FRAMES} 张 JPEG 图片供 COLMAP 使用。")
    parser.add_argument("video", type=Path, help="输入视频")
    parser.add_argument("--fps", type=seconds, default=10.0, help="抽取帧率，默认 %(default)g")
    parser.add_argument("--start", type=seconds, default=0.0, help="开始时间（秒），默认 0")
    parser.add_argument("--end", type=seconds, help="结束时间（秒，可选）")
    parser.add_argument("--output", type=Path, help="输出目录，默认 Screenshot/<视频文件名>/")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps 必须大于 0")
    if args.end is not None and args.end <= args.start:
        parser.error("--end 必须大于 --start")

    try:
        video = args.video.expanduser().resolve()
        if not video.is_file():
            raise FileNotFoundError(f"视频文件不存在：{video}")
        if video.suffix.lower() not in VIDEO_EXTENSIONS:
            raise RuntimeError(f"不支持的视频扩展名：{video.suffix}")
        output = (args.output or (SCREENSHOT_ROOT / video.stem)).expanduser().resolve()
        prepare_output(output)
        count = extract_frames(video, output, args.fps, args.start, args.end)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"FFmpeg 执行失败，退出代码 {exc.returncode}。\n")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"错误：{exc}\n")

    print(f"saved {count} JPEG frames to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
