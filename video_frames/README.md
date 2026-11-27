# video_frames — 视频抽帧模块

本目录是截图模块的**程序目录**，不存放任何项目截图成品。生成的图片一律写入项目
根目录的 `Screenshot/<项目名>/`，由点云 GUI 统一管理项目清单（`project.json`）。

## 在点云 GUI 中使用（推荐）

打开 `run_point_cloud_gui.bat` → “视频截取”页：

1. 填写“项目名称”（必填，会成为 `Screenshot/<项目名>/`）。
2. 选择输入视频，设置帧率与可选的起止时间。
3. 点击“开始截取”。输出目录已存在时程序会拒绝开始，不会覆盖或追加旧图。

截取成功后 GUI 会写入 `project.json` 清单，并自动刷新“点云重建”页的项目列表。

## 单独使用

```bat
conda run -n COLMAP python video_frames\extract_frames.py D:\videos\room.mp4 --fps 10 --output "Screenshot\room_a"
```

也可以把视频文件直接拖到 `extract_frames.bat` 上，输出目录为 `Screenshot\<视频文件名>\`。

参数：

| 参数 | 说明 |
| --- | --- |
| `video` | 输入视频（支持 .mp4/.mov/.mkv/.avi/.m4v/.mts/.webm） |
| `--fps` | 抽取帧率，默认 10 |
| `--start` | 开始时间（秒），默认 0 |
| `--end` | 结束时间（秒），可选 |
| `--output` | 输出目录，默认 `Screenshot/<视频文件名>/` |

单次最多生成 1,000 张 JPEG；超过时脚本自动降低实际帧率。

## 依赖

FFmpeg 优先取 `PATH` 中的可执行文件；没有时使用 `imageio-ffmpeg` 提供的二进制：

```bat
conda run -n COLMAP python -m pip install -r video_frames\requirements.txt
```
