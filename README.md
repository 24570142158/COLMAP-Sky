# COLMAP 点云项目

Windows 下的点云项目工具：视频截取 → COLMAP 稀疏/稠密重建 → 未完成项目续接。

产品主流程只包含点云项目功能；HLoc 定位、相机实时跟踪不在本程序的流程或运行依赖内。

## 1. 安装 COLMAP

从 [COLMAP 官方 Releases](https://github.com/colmap/colmap/releases) 下载 Windows 发行包，
解压后把发行包中的 **`bin` 和 `plugins` 两个文件夹完整**放到本目录：

```text
COLMAP_new/bin/colmap.exe
COLMAP_new/plugins/...
```

程序只认 `bin/colmap.exe` 这一个位置，不会回退到系统 PATH、Conda 环境或其他未知版本。
缺失时程序会在显示主窗口前弹出下载地址与预期位置，然后退出；不会自动下载或覆盖 COLMAP。
找到 COLMAP 后，程序会自动创建 `video_frames/`、`models/`、`Screenshot/`、`Map/` 和 `logs/`。
重建设置默认启用项目目录中的 `camera-mask-ui-1920x1080.png`，也可在页面中更换。

需要回环检测时，下载 [vocab_tree_faiss_flickr100K_words256K.bin](https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin)，
放到项目根目录的 `models/` 文件夹中。没有该模型时，请关闭“回环检测”后再开始重建。

## 2. 安装 Python 环境

项目 Python 程序统一使用 Conda 环境 `COLMAP`。首次安装时创建环境并安装依赖：

```bat
conda create -n COLMAP python=3.11
conda run -n COLMAP python -m pip install -r requirements.txt
```

GUI 启动器和拖拽抽帧入口都固定使用 `conda run -n COLMAP`。抽帧所需的 FFmpeg 可由
`requirements.txt` 中的 `imageio-ffmpeg` 提供；如果系统 `PATH` 中已有 `ffmpeg`，也可以不装。

## 3. 使用流程

双击 `run_point_cloud_gui.bat`。主窗口有固定三页，默认停在“点云重建”。

### 3.1 视频截取

1. 填写“项目名称”（必填）。截图固定写入 `Screenshot/<项目名>/`。
2. 选择输入视频，设置帧率与可选的起止时间。
3. 点击“开始截取”。

单次最多 1,000 张 JPEG。目标目录已存在时程序拒绝开始，不会覆盖或追加旧图。
截取成功后写入 `project.json` 清单，并自动刷新重建页的项目列表；失败或中断时保留
已生成的图片并显示状态。

已经有照片时不需要这一步：把照片直接放进 `Screenshot/<项目名>/`，然后在重建页
选择该项目即可。

### 3.2 点云重建

1. 在“截图项目”下拉框里选择项目。下拉框只列出 `Screenshot` 下含至少两张受支持图片
   的目录，按名称不区分大小写排序。
2. 工作区自动绑定为 `Map/<同名项目>`，不可编辑；不存在时自动创建。
3. 按需调整重建设置，然后：
   - **开始重建**：只在 `Map/<项目名>` 不存在或为空时可用。
   - **继续重建**：只对存在检查点的未完成项目可用；点击时仍会重新执行全部校验。

运行中可点“中断并保留”停止当前阶段，已完成的阶段和文件都会保留。

### 3.3 点云查看

页面只列出 `Map` 下含可读且非空 `fused.ply` 的项目，并显示 `fused.ply` 的完整路径。

选择项目并点击“打开稠密点云”。在查看窗口中拖动旋转、滚轮缩放、双击恢复初始方向。
初始视角沿用重建相机的图像方向。仅有 PLY 时以世界 +Z 朝上、+X 朝右显示。
大型点云最多抽样显示 60,000 个点，原始 PLY 保持完整。

## 4. 项目身份与续接

`Screenshot/<项目名>/project.json` 与 `Map/<项目名>/project.json` 各保存一份清单：

```json
{
  "schema_version": 1,
  "project_id": "UUID",
  "project_name": "room_a",
  "images": [
    { "relative_path": "frame_000001.jpg", "size_bytes": 123456, "sha256": "…" }
  ]
}
```

常规续接要求：两份清单一致、实际图片的路径/大小/SHA-256 与清单完全一致、`database.db`
的 `images` 表与清单集合完全相等、`sparse/0` 通过 `model_analyzer` 确认已注册图像且
点云非空、检查点状态未完成且 `completed_stage >= 3`。中断发生在特征提取、图像匹配或稀疏建图
阶段时不支持续接。其它校验失败会拒绝续接并保持 GUI 打开。

阶段索引固定为 0 特征提取、1 图像匹配、2 稀疏建图、3 图像去畸变、4 稠密深度、
5 点云融合。`completed_stage = 3` 表示前三个阶段已完成，续接从索引 3 开始，不会再调用
`feature_extractor`、matcher 或 `mapper`。

## 5. 交接他人未完成的项目

把对方的 `Screenshot/<项目名>/` 和 `Map/<项目名>/` 原样放到本机对应位置，选择同名项目
续接即可。清单里不保存绝对路径，因此换机器、换盘符都能续接。

缺少清单、数据库图像集合不符、检查点缺失或版本不受支持、只有 `fused.ply` 而没有可续接
的稀疏状态时，程序一律报错并留在界面，不会自动导入或覆盖数据。

## 6. 不进入版本库的内容

`.gitignore` 排除 `Screenshot/`、`Map/`、`bin/`、`plugins/`、`models/`、`.venv/`、
`.selftest/`、`*.ply`、视频文件与数据库文件。仓库只提交源代码、运行资源与文档。

## 7. 参考文献

本项目使用 COLMAP 进行点云重建。相关方法请参考：

1. Schönberger, J. L., & Frahm, J.-M. (2016). *Structure-from-Motion Revisited*. Conference on Computer Vision and Pattern Recognition (CVPR).
2. Schönberger, J. L., Zheng, E., Pollefeys, M., & Frahm, J.-M. (2016). *Pixelwise View Selection for Unstructured Multi-View Stereo*. European Conference on Computer Vision (ECCV).
3. Schönberger, J. L., Price, T., Sattler, T., Frahm, J.-M., & Pollefeys, M. (2016). *A Vote-and-Verify Strategy for Fast Spatial Verification in Image Retrieval*. Asian Conference on Computer Vision (ACCV).
