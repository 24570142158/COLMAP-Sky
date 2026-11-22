# COLMAP 点云重建

Windows 下的视频抽帧与 COLMAP 点云重建工具。使用照片或视频生成稀疏模型和稠密点云。重建不需要 HLoc、PyTorch 或单独安装 CUDA Toolkit。

## 1. 创建 Conda 环境

安装 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) 或 Anaconda，下载本仓库源码，在 Anaconda Prompt 中切换到仓库根目录：

```bat
cd /d D:\实际路径\COLMAP_new
conda create -n COLMAP python=3.11 -y
conda run -n COLMAP python -m pip install -r requirements.txt
```

`imageio-ffmpeg` 为视频抽帧提供 FFmpeg。若已有名为 `COLMAP` 的环境，请先确认它适用于本项目，或修改下文命令及启动器中的环境名称。

## 2. 安装 COLMAP

### NVIDIA 显卡：Conda 安装示例

RTX 3050、3060 和 RTX 20 系列可尝试安装 CUDA 版 COLMAP。下面的命令直接安装预编译软件包，无需自行编译；`cuda_129*` 用于选择 CUDA 12.9 版本。运行需要兼容 CUDA 12.9 的 NVIDIA 驱动；先用 `nvidia-smi` 检查驱动，必要时更新 NVIDIA 驱动。无需另行安装 CUDA Toolkit 或 PyTorch。

```bat
conda install -n COLMAP -c conda-forge "colmap=4.2.1=cuda_129*" -y
conda run -n COLMAP where.exe colmap.exe
```

成功后，程序会优先使用环境中找到的 `colmap.exe`；也可在界面中手动选择上面命令显示的路径。

若无可用 NVIDIA GPU，或驱动不支持 CUDA 12.9，可安装预编译的 CPU 版进行稀疏重建，同样无需自行编译：

```bat
conda install -n COLMAP -c conda-forge "colmap=4.2.1=cpu*" -y
```

CPU 版请在界面中关闭“使用 GPU”和“生成稠密点云”。COLMAP 的稠密重建需要 CUDA 版和可用的 NVIDIA GPU。

### 手动下载

如果 Conda 下载不通，可从 [COLMAP 官方 Releases](https://github.com/colmap/colmap/releases)下载适用于 Windows 的发行包并解压。将发行包的 `bin` 和 `plugins` 文件夹放入仓库根目录，或在界面的“COLMAP 程序”中选择解压目录下的 `bin\colmap.exe`。不要用发行包覆盖项目文件。

如需回环检测，从 [COLMAP 下载页](https://demuc.de/colmap/)下载词汇树 `vocab_tree_faiss_flickr100K_words256K.bin`，放入 `models` 文件夹，或在界面中手动选择它。没有词汇树时可关闭回环检测。

```text
COLMAP_new/
  point_cloud_gui.py
  bin/colmap.exe
  plugins/...
  models/vocab_tree_faiss_flickr100K_words256K.bin
```

## 3. 使用点云重建程序

在仓库根目录运行：

```bat
conda run --no-capture-output -n COLMAP python point_cloud_gui.py
```

也可从已能识别 `conda` 命令的环境运行 `run_point_cloud_gui.bat`。若双击无法识别 Conda，请使用 Anaconda Prompt 执行上面的命令。

视频素材先在“视频截取”页选择视频和输出目录，设置抽帧帧率及可选的开始、结束时间，然后点击“开始截取”。程序最多生成 1,000 张 JPEG。已有照片可跳过此步骤。

在“点云重建”页：

1. 选择截图文件夹或已有照片目录，至少需要两张图片。
2. 选择一个新的空目录作为结果工作区。
3. 检查 COLMAP 程序和词袋树文件路径；不用回环检测时可关闭该选项。
4. 按需设置相机遮罩、回环参数、线程数和相机焦距选项。
5. 需要稠密点云时，启用“生成稠密点云”和“使用 GPU”，选择质量后点击“开始重建”。只需稀疏模型时关闭稠密点云。
6. 查看日志和进度；可通过“中断并保留”中断，之后选择同一输入和工作区继续重建。

完成后，稠密点云位于工作区的 `fused.ply`，稀疏模型位于 `sparse/0/`。每个新任务使用新的空工作区。

仓库不包含 COLMAP 二进制文件、词汇树、本地环境、视频和重建结果。
