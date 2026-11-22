# 视频抽帧工具

`extract_frames.py` 可从视频中最多提取 1,000 张 JPEG 图像，供 COLMAP 使用。它会优先从 `PATH` 中查找 FFmpeg；也可以通过 `imageio-ffmpeg` 使用其提供的 FFmpeg 程序。

```powershell
conda run -n COLMAP python video_frames\extract_frames.py path\to\video.mp4 --fps 10
```

在仓库根目录执行上述命令。默认输出目录为 `video_frames/output/<视频文件名>/images`。使用 `--output` 可以指定其他目录；如果目标目录已存在，脚本不会覆盖。依照根目录 README 安装依赖，也可以单独安装 FFmpeg。
