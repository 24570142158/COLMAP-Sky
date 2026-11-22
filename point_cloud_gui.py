import json
import queue
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk


ROOT = Path(__file__).resolve().parent
DEFAULT_COLMAP = Path(shutil.which("colmap.exe") or ROOT / "bin" / "colmap.exe")
DEFAULT_VOCAB_TREE = ROOT / "models" / "vocab_tree_faiss_flickr100K_words256K.bin"
DEFAULT_MASK = ROOT / "camera-mask-ui-1280x720.png"
MASK_1920 = ROOT / "camera-mask-ui-1920x1080.png"
FRAME_SCRIPT = ROOT / "video_frames" / "extract_frames.py"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mts", ".webm"}
QUALITY_PRESETS = {
    "快速 384 px / 1 次迭代": (384, 1),
    "平衡 768 px / 3 次迭代": (768, 3),
    "高精度 1024 px / 5 次迭代": (1024, 5),
}
STAGE_WEIGHTS = (14, 22, 22, 8, 28, 6)


class PointCloudApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("COLMAP 点云重建与视频截取")
        self.root.geometry("920x760")
        self.root.minsize(780, 640)

        self.events: queue.Queue[tuple] = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.worker: threading.Thread | None = None
        self.cancel_requested = False
        self.current_stage_index = -1
        self.current_stage_name = ""
        self.current_job = ""
        self.closing = False

        self.images_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.output_var.trace_add("write", self._on_output_changed)
        self.colmap_var = tk.StringVar(value=str(DEFAULT_COLMAP))
        self.vocab_var = tk.StringVar(value=str(DEFAULT_VOCAB_TREE))
        self.mask_var = tk.StringVar(value=str(DEFAULT_MASK if DEFAULT_MASK.exists() else ""))
        self.loop_var = tk.BooleanVar(value=True)
        self.dense_var = tk.BooleanVar(value=True)
        self.gpu_var = tk.BooleanVar(value=True)
        self.fixed_camera_var = tk.BooleanVar(value=True)
        self.quality_var = tk.StringVar(value="快速 384 px / 1 次迭代")
        self.loop_period_var = tk.StringVar(value="10")
        self.loop_neighbors_var = tk.StringVar(value="5")
        self.threads_var = tk.StringVar(value="8")
        self.status_var = tk.StringVar(value="选择截图文件夹后开始重建")
        self.progress_var = tk.DoubleVar(value=0)

        self.video_var = tk.StringVar()
        self.capture_output_var = tk.StringVar()
        self.capture_fps_var = tk.StringVar(value="10")
        self.capture_start_var = tk.StringVar(value="0")
        self.capture_end_var = tk.StringVar()
        self.capture_auto_output_var = tk.BooleanVar(value=True)
        self.capture_status_var = tk.StringVar(value="选择视频后开始截取")
        self.capture_progress_var = tk.DoubleVar(value=0)

        self._build_ui()
        self.root.after(100, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        outer = ttk.Frame(self.root, padding=(12, 10, 12, 10))
        outer.pack(fill="both", expand=True)

        navigation = ttk.Frame(outer)
        navigation.pack(fill="x", pady=(0, 8))
        ttk.Label(navigation, text="工具页面", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left", padx=(4, 14))
        self.reconstruction_page_button = ttk.Button(
            navigation, text="点云重建", command=lambda: self._show_page("reconstruction")
        )
        self.reconstruction_page_button.pack(side="left")
        self.capture_page_button = ttk.Button(
            navigation, text="视频截取", command=lambda: self._show_page("capture")
        )
        self.capture_page_button.pack(side="left", padx=(8, 0))

        self.reconstruction_page = ttk.Frame(outer, padding=(6, 6, 6, 4))
        self.capture_page = ttk.Frame(outer, padding=(6, 6, 6, 4))
        self.reconstruction_page.pack(fill="both", expand=True)
        container = self.reconstruction_page

        container.columnconfigure(1, weight=1)
        container.rowconfigure(7, weight=1)

        ttk.Label(container, text="COLMAP 点云重建", font=("Microsoft YaHei UI", 18, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )

        self._path_row(container, 1, "截图文件夹", self.images_var, self._browse_images, "选择文件夹")
        self._path_row(container, 2, "结果工作区", self.output_var, self._browse_output, "选择目录")
        self._path_row(container, 3, "COLMAP 程序", self.colmap_var, self._browse_colmap, "选择程序")
        self._path_row(container, 4, "词袋树文件", self.vocab_var, self._browse_vocab, "选择文件")
        self._path_row(container, 5, "相机遮罩（可选）", self.mask_var, self._browse_mask, "选择文件")

        settings = ttk.LabelFrame(container, text="重建设置", padding=(12, 9))
        settings.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(10, 10))
        settings.columnconfigure(3, weight=1)

        ttk.Checkbutton(settings, text="回环检测", variable=self.loop_var).grid(row=0, column=0, sticky="w")
        ttk.Label(settings, text="检测间隔（帧）").grid(row=0, column=1, padx=(18, 6), sticky="e")
        ttk.Spinbox(settings, from_=1, to=100, width=7, textvariable=self.loop_period_var).grid(
            row=0, column=2, sticky="w"
        )
        ttk.Label(settings, text="回环近邻数").grid(row=0, column=3, padx=(18, 6), sticky="e")
        ttk.Spinbox(settings, from_=1, to=20, width=7, textvariable=self.loop_neighbors_var).grid(
            row=0, column=4, sticky="w"
        )

        ttk.Checkbutton(settings, text="生成稠密点云", variable=self.dense_var).grid(
            row=1, column=0, sticky="w", pady=(9, 0)
        )
        ttk.Label(settings, text="稠密质量").grid(row=1, column=1, padx=(18, 6), pady=(9, 0), sticky="e")
        quality = ttk.Combobox(
            settings,
            width=28,
            state="readonly",
            textvariable=self.quality_var,
            values=tuple(QUALITY_PRESETS),
        )
        quality.grid(row=1, column=2, columnspan=2, pady=(9, 0), sticky="w")
        ttk.Checkbutton(settings, text="使用 GPU", variable=self.gpu_var).grid(
            row=1, column=4, pady=(9, 0), sticky="w"
        )

        ttk.Label(settings, text="CPU 线程").grid(row=2, column=1, padx=(18, 6), pady=(9, 0), sticky="e")
        ttk.Spinbox(settings, from_=1, to=128, width=7, textvariable=self.threads_var).grid(
            row=2, column=2, pady=(9, 0), sticky="w"
        )
        ttk.Checkbutton(settings, text="固定相机焦距和畸变", variable=self.fixed_camera_var).grid(
            row=2, column=3, columnspan=2, padx=(18, 0), pady=(9, 0), sticky="w"
        )

        actions = ttk.Frame(container)
        actions.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(0, 7))
        self.start_button = ttk.Button(actions, text="开始重建", command=self.start)
        self.start_button.pack(side="left")
        self.resume_button = ttk.Button(actions, text="继续重建", command=self.resume, state="disabled")
        self.resume_button.pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(actions, text="中断并保留", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.open_button = ttk.Button(actions, text="打开结果目录", command=self.open_output, state="disabled")
        self.open_button.pack(side="right")

        ttk.Label(container, textvariable=self.status_var).grid(row=9, column=0, columnspan=3, sticky="w")
        self.progress = ttk.Progressbar(container, variable=self.progress_var, maximum=100, mode="determinate")
        self.progress.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(5, 9))

        log_frame = ttk.LabelFrame(container, text="运行日志", padding=8)
        log_frame.grid(row=7, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log = scrolledtext.ScrolledText(
            log_frame,
            height=14,
            wrap="word",
            state="disabled",
            font=("Consolas", 9),
            background="#f7f8fa",
            foreground="#20242a",
        )
        self.log.grid(row=0, column=0, sticky="nsew")

        self._build_capture_page(self.capture_page)
        self._show_page("reconstruction")

    @staticmethod
    def _path_row(parent, row, label, variable, browse, button_text) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Button(parent, text=button_text, command=browse).grid(row=row, column=2, sticky="e", padx=(8, 0), pady=4)

    def _build_capture_page(self, page: ttk.Frame) -> None:
        page.columnconfigure(1, weight=1)
        page.rowconfigure(7, weight=1)

        ttk.Label(page, text="视频截取", font=("Microsoft YaHei UI", 18, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )
        self._path_row(page, 1, "输入视频", self.video_var, self._browse_video, "选择视频")
        self._path_row(page, 2, "截图输出目录", self.capture_output_var, self._browse_capture_output, "选择目录")

        settings = ttk.LabelFrame(page, text="截取设置", padding=(12, 10))
        settings.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 10))
        settings.columnconfigure(4, weight=1)
        ttk.Label(settings, text="帧率（FPS）").grid(row=0, column=0, sticky="e")
        ttk.Spinbox(settings, from_=0.1, to=120, increment=0.1, width=9, textvariable=self.capture_fps_var).grid(
            row=0, column=1, padx=(8, 20), sticky="w"
        )
        ttk.Label(settings, text="开始时间（秒）").grid(row=0, column=2, sticky="e")
        ttk.Entry(settings, width=10, textvariable=self.capture_start_var).grid(row=0, column=3, padx=(8, 20), sticky="w")
        ttk.Label(settings, text="结束时间（秒，可选）").grid(row=0, column=4, sticky="e")
        ttk.Entry(settings, width=12, textvariable=self.capture_end_var).grid(row=0, column=5, padx=(8, 0), sticky="w")
        ttk.Checkbutton(
            settings, text="自动创建新输出目录", variable=self.capture_auto_output_var
        ).grid(row=1, column=0, columnspan=3, pady=(10, 0), sticky="w")
        ttk.Label(
            settings, text="最多截取 1000 张 JPEG，输出可直接用于点云重建。"
        ).grid(row=1, column=3, columnspan=3, pady=(10, 0), sticky="w")

        actions = ttk.Frame(page)
        actions.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 7))
        self.capture_start_button = ttk.Button(actions, text="开始截取", command=self.start_capture)
        self.capture_start_button.pack(side="left")
        self.capture_cancel_button = ttk.Button(actions, text="中断截取", command=self.cancel_capture, state="disabled")
        self.capture_cancel_button.pack(side="left", padx=(8, 0))
        self.capture_open_button = ttk.Button(actions, text="打开截图目录", command=self.open_capture_output, state="disabled")
        self.capture_open_button.pack(side="right")

        ttk.Label(page, textvariable=self.capture_status_var).grid(row=5, column=0, columnspan=3, sticky="w")
        self.capture_progress = ttk.Progressbar(page, variable=self.capture_progress_var, maximum=100, mode="determinate")
        self.capture_progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(5, 9))

        log_frame = ttk.LabelFrame(page, text="截取日志", padding=8)
        log_frame.grid(row=7, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.capture_log = scrolledtext.ScrolledText(
            log_frame, height=14, wrap="word", state="disabled", font=("Consolas", 9),
            background="#f7f8fa", foreground="#20242a",
        )
        self.capture_log.grid(row=0, column=0, sticky="nsew")

    def _show_page(self, page_name: str) -> None:
        if getattr(self, "worker", None) is not None and self.worker.is_alive():
            return
        if page_name == "capture":
            self.reconstruction_page.pack_forget()
            self.capture_page.pack(fill="both", expand=True)
            self.capture_page_button.state(["pressed"])
            self.reconstruction_page_button.state(["!pressed"])
        else:
            self.capture_page.pack_forget()
            self.reconstruction_page.pack(fill="both", expand=True)
            self.reconstruction_page_button.state(["pressed"])
            self.capture_page_button.state(["!pressed"])

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择输入视频",
            filetypes=(("视频文件", "*.avi *.m4v *.mkv *.mov *.mp4 *.mts *.webm"), ("所有文件", "*.*")),
        )
        if not selected:
            return
        video = Path(selected)
        self.video_var.set(str(video))
        self.capture_output_var.set(str(self._next_capture_output(video)))

    def _browse_capture_output(self) -> None:
        selected = filedialog.askdirectory(title="选择截图输出目录")
        if selected:
            self.capture_output_var.set(selected)

    @staticmethod
    def _next_capture_output(video: Path) -> Path:
        base = ROOT / "video_frames" / "output" / video.stem
        candidate = base / "images"
        number = 2
        while candidate.exists():
            candidate = base.parent / f"{base.name}_{number}" / "images"
            number += 1
        return candidate

    def _capture_python(self) -> Path:
        return Path(sys.executable).with_name("python.exe")

    def _validate_capture(self) -> tuple[Path, Path, float, float, float | None]:
        video = Path(self.video_var.get().strip()).expanduser()
        output = Path(self.capture_output_var.get().strip()).expanduser()
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("请选择有效的视频文件。")
        if self.capture_auto_output_var.get():
            output = self._next_capture_output(video)
            self.capture_output_var.set(str(output))
        if not output.is_absolute():
            raise ValueError("截图输出目录必须是完整路径。")
        if output.exists():
            raise ValueError("截图输出目录必须是尚不存在的新目录。请勾选自动创建新输出目录或换一个目录名。")
        try:
            fps = float(self.capture_fps_var.get())
            start = float(self.capture_start_var.get())
            end_text = self.capture_end_var.get().strip()
            end = float(end_text) if end_text else None
        except ValueError as exc:
            raise ValueError("帧率、开始时间和结束时间必须是数字。") from exc
        if fps <= 0 or start < 0 or (end is not None and end <= start):
            raise ValueError("请检查帧率和时间范围：帧率必须大于 0，结束时间必须晚于开始时间。")
        if not FRAME_SCRIPT.is_file():
            raise ValueError(f"找不到抽帧脚本：{FRAME_SCRIPT}")
        return video, output, fps, start, end

    def start_capture(self) -> None:
        try:
            video, output, fps, start, end = self._validate_capture()
        except ValueError as exc:
            messagebox.showerror("无法开始截取", str(exc), parent=self.root)
            return

        self.current_job = "capture"
        self.cancel_requested = False
        self.capture_progress_var.set(0)
        self.capture_log.configure(state="normal")
        self.capture_log.delete("1.0", "end")
        self.capture_log.configure(state="disabled")
        self.capture_start_button.configure(state="disabled")
        self.capture_cancel_button.configure(state="normal")
        self.capture_open_button.configure(state="disabled")
        self.capture_status_var.set("正在截取视频帧")

        self.worker = threading.Thread(
            target=self._run_capture,
            args=(video, output, fps, start, end),
            daemon=True,
        )
        self.worker.start()

    def _run_capture(self, video: Path, output: Path, fps: float, start: float, end: float | None) -> None:
        command = [
            str(self._capture_python()), str(FRAME_SCRIPT), str(video),
            "--fps", str(fps), "--start", str(start), "--output", str(output),
        ]
        if end is not None:
            command.extend(["--end", str(end)])
        try:
            self.events.put(("capture_log", "$ " + subprocess.list2cmdline(command)))
            self._run_capture_command(command)
            if not output.is_dir() or not any(output.glob("frame_*.jpg")):
                raise RuntimeError("抽帧完成但没有找到 JPEG 图片。")
            count = sum(1 for _ in output.glob("frame_*.jpg"))
            self.events.put(("capture_complete", str(output), count))
        except InterruptedError as exc:
            self.events.put(("capture_cancelled", str(exc)))
        except Exception as exc:
            self.events.put(("capture_error", str(exc)))
        finally:
            self.process = None
            self.current_job = ""

    def _run_capture_command(self, command: list[str]) -> None:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1, creationflags=creationflags,
            )
        except OSError as exc:
            raise RuntimeError(f"无法启动抽帧脚本：{exc}") from exc
        self.process = process
        if process.stdout is None:
            raise RuntimeError("无法读取抽帧日志。")
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            if line:
                self.events.put(("capture_log", line))
            if self.cancel_requested and process.poll() is None:
                process.terminate()
        code = process.wait()
        self.process = None
        if self.cancel_requested:
            raise InterruptedError("用户取消了视频截取。")
        if code != 0:
            raise RuntimeError(f"视频截取失败，退出代码 {code}。请查看截取日志。")

    def cancel_capture(self) -> None:
        if self.current_job == "capture":
            self.cancel()

    def open_capture_output(self) -> None:
        output = Path(self.capture_output_var.get().strip())
        if output.is_dir():
            try:
                subprocess.Popen(["explorer", str(output)])
            except OSError as exc:
                messagebox.showerror("无法打开目录", str(exc), parent=self.root)

    def _browse_images(self) -> None:
        selected = filedialog.askdirectory(title="选择截图文件夹")
        if not selected:
            return
        self.images_var.set(selected)
        source = Path(selected)
        if self._image_dimensions(source) == (1920, 1080) and MASK_1920.exists():
            self.mask_var.set(str(MASK_1920))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_var.set(str(source.parent / f"reconstruction_{source.name}_{stamp}"))

    def _browse_output(self) -> None:
        selected = filedialog.askdirectory(title="选择结果工作区")
        if selected:
            source = Path(self.images_var.get().strip()) if self.images_var.get().strip() else None
            name = source.name if source is not None else "point_cloud"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_var.set(str(Path(selected) / f"reconstruction_{name}_{stamp}"))

    def _browse_colmap(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择 COLMAP 程序",
            filetypes=(("COLMAP 程序", "colmap.exe"), ("程序", "*.exe"), ("所有文件", "*.*")),
        )
        if selected:
            self.colmap_var.set(selected)

    def _browse_vocab(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择词袋树文件",
            filetypes=(("词袋树文件", "*.bin"), ("所有文件", "*.*")),
        )
        if selected:
            self.vocab_var.set(selected)

    def _browse_mask(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择相机遮罩",
            filetypes=(("图像文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")),
        )
        if selected:
            self.mask_var.set(selected)

    def _on_output_changed(self, *_args) -> None:
        if not hasattr(self, "resume_button"):
            return
        state_path = Path(self.output_var.get().strip()) / "point_cloud_state.json"
        running = self.worker is not None and self.worker.is_alive()
        self.resume_button.configure(state="disabled" if running or not state_path.is_file() else "normal")

    def _validate(self, allow_existing_output: bool = False) -> tuple[Path, Path, Path, Path, Path | None, int, int, int]:
        images = Path(self.images_var.get().strip()).expanduser()
        output = Path(self.output_var.get().strip()).expanduser()
        colmap = Path(self.colmap_var.get().strip()).expanduser()
        vocab = Path(self.vocab_var.get().strip()).expanduser()
        mask_text = self.mask_var.get().strip()
        mask = Path(mask_text).expanduser() if mask_text else None

        if not images.is_dir():
            raise ValueError("请选择有效的截图文件夹。")
        image_count = sum(1 for item in images.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)
        if image_count < 2:
            raise ValueError("截图文件夹至少需要 2 张 JPG、PNG、TIFF 或 BMP 图像。")
        if not output.is_absolute():
            raise ValueError("结果工作区必须是有效的完整路径。")
        if not allow_existing_output and output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("结果工作区必须为空。请选择一个新的空目录。")
        if not colmap.is_file():
            raise ValueError("找不到 COLMAP 程序，请检查 COLMAP 程序路径。")
        if self.loop_var.get() and not vocab.is_file():
            raise ValueError("启用回环检测时需要有效的词袋树文件。")
        if mask is not None and not mask.is_file():
            raise ValueError("相机遮罩文件不存在。")

        try:
            threads = int(self.threads_var.get())
            period = int(self.loop_period_var.get())
            neighbors = int(self.loop_neighbors_var.get())
        except ValueError as exc:
            raise ValueError("线程数、回环间隔和近邻数必须为整数。") from exc
        if threads < 1 or period < 1 or neighbors < 1:
            raise ValueError("线程数、回环间隔和近邻数必须大于 0。")
        if not self.gpu_var.get() and self.dense_var.get():
            raise ValueError("稠密 PatchMatch 需要 GPU，请启用 GPU 或关闭稠密点云。")

        return images, output, colmap, vocab, mask, threads, period, neighbors

    def start(self) -> None:
        try:
            config = self._validate()
        except ValueError as exc:
            messagebox.showerror("无法开始", str(exc), parent=self.root)
            return

        images, output, colmap, vocab, mask, threads, period, neighbors = config
        try:
            output.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("无法创建结果目录", str(exc), parent=self.root)
            return

        self.current_job = "reconstruction"
        self.cancel_requested = False
        self.progress_var.set(0)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.resume_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.status_var.set("正在准备重建")

        self.worker = threading.Thread(
            target=self._run_pipeline,
            args=(
                images, output, colmap, vocab, mask, threads, period, neighbors,
                self.loop_var.get(), self.dense_var.get(), self.gpu_var.get(), self.quality_var.get(),
                self.fixed_camera_var.get(),
                False,
            ),
            daemon=True,
        )
        self.worker.start()

    def resume(self) -> None:
        try:
            config = self._validate(allow_existing_output=True)
        except ValueError as exc:
            messagebox.showerror("无法继续", str(exc), parent=self.root)
            return

        images, output, colmap, vocab, mask, threads, period, neighbors = config
        state_path = output / "point_cloud_state.json"
        if not state_path.is_file():
            messagebox.showerror("无法继续", "结果工作区没有 point_cloud_state.json。请点击“开始重建”。", parent=self.root)
            return
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("status") == "complete":
                messagebox.showinfo("无需继续", "这个工作区已经完成重建。", parent=self.root)
                return
            completed_stage = int(state.get("completed_stage", 0))
            if completed_stage < 0 or completed_stage > 6:
                raise ValueError("阶段检查点无效。")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("无法继续", f"无法读取重建检查点：{exc}", parent=self.root)
            return

        self.current_job = "reconstruction"
        self.cancel_requested = False
        self.progress_var.set(0)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.resume_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.status_var.set(f"正在继续，第 {completed_stage + 1} 个阶段")

        self.worker = threading.Thread(
            target=self._run_pipeline,
            args=(
                images, output, colmap, vocab, mask, threads, period, neighbors,
                self.loop_var.get(), self.dense_var.get(), self.gpu_var.get(), self.quality_var.get(),
                self.fixed_camera_var.get(), True,
            ),
            daemon=True,
        )
        self.worker.start()

    def _run_pipeline(
        self, images, output, colmap, vocab, mask, threads, period, neighbors,
        loop_enabled, dense_enabled, use_gpu, quality,
        fixed_camera,
        resume,
    ) -> None:
        database = output / "database.db"
        sparse = output / "sparse"
        state_path = output / "point_cloud_state.json"
        try:
            stages = [
                ("提取特征", lambda: self._feature_command(colmap, images, database, mask, threads, use_gpu)),
                ("匹配图像与回环检测", lambda: self._matching_command(
                    colmap, database, vocab, period, neighbors, threads, loop_enabled, use_gpu
                )),
                ("稀疏建图", lambda: self._mapper_command(
                    colmap, images, database, sparse, threads, fixed_camera
                )),
            ]
            if dense_enabled:
                dense = output / "dense"
                max_size, iterations = QUALITY_PRESETS[quality]
                stages.extend(
                    [
                        ("去畸变图像", lambda: self._undistort_command(colmap, images, sparse, dense, threads)),
                        ("计算稠密深度", lambda: self._patch_match_command(colmap, dense, max_size, iterations, threads)),
                        ("融合稠密点云", lambda: self._fusion_command(colmap, dense, output, threads)),
                    ]
                )

            self.events.put(("log", f"输入图像目录：{images}"))
            self.events.put(("log", f"结果工作区：{output}"))
            total_weight = sum(STAGE_WEIGHTS[: len(stages)])
            start_index = 0
            if resume:
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                start_index = int(saved.get("completed_stage", 0))
                if start_index > len(stages):
                    raise RuntimeError("检查点与当前重建设置不匹配。")
                self.events.put(("log", f"从检查点继续，跳过 {start_index} 个已完成阶段。"))
            self._write_state(state_path, "running", start_index, self.current_stage_name, output)
            completed_weight = sum(STAGE_WEIGHTS[:start_index])
            self.progress_var.set(100 * completed_weight / total_weight)
            for index, (name, command_factory) in enumerate(stages):
                if index < start_index:
                    self.events.put(("log", f"跳过已完成阶段：{name}"))
                    continue
                if self.cancel_requested:
                    raise InterruptedError("用户取消了重建。")
                self.current_stage_index = index
                self.current_stage_name = name
                self.events.put(("stage", index, name))
                self.events.put(("log", f"\n=== {name} ==="))
                weight = STAGE_WEIGHTS[index]
                command = command_factory()
                self._run_command(command, name, index, completed_weight, weight, total_weight)
                completed_weight += weight
                self._write_state(state_path, "running", index + 1, name, output)
            if dense_enabled and not (output / "fused.ply").is_file():
                raise RuntimeError("COLMAP 未生成 fused.ply。")
            model = self._find_model(sparse)
            if model is None:
                raise RuntimeError("稀疏建图没有生成模型。")
            registered = self._registered_image_count(colmap, model)
            if registered < 10:
                raise RuntimeError(f"稀疏建图只注册了 {registered} 张图像，结果无效。请检查相机参数或匹配。")
            self._write_state(state_path, "complete", len(stages), "", output)
            self.events.put(("complete", str(output), dense_enabled))
        except InterruptedError as exc:
            self._write_state(state_path, "interrupted", max(0, self.current_stage_index), self.current_stage_name, output)
            self.events.put(("cancelled", str(exc)))
        except Exception as exc:
            self._write_state(state_path, "failed", max(0, self.current_stage_index), self.current_stage_name, output)
            self.events.put(("error", str(exc)))
        finally:
            self.process = None
            self.current_stage_index = -1
            self.current_stage_name = ""
            if self.current_job == "reconstruction":
                self.current_job = ""

    @staticmethod
    def _write_state(path: Path, status: str, completed_stage: int, current_stage: str, output: Path) -> None:
        payload = {
            "version": 1,
            "status": status,
            "completed_stage": completed_stage,
            "current_stage": current_stage,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "workspace": str(output),
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _run_command(self, command: list[str], stage: str, stage_index: int, base_weight: int, weight: int, total_weight: int) -> None:
        self.events.put(("log", "$ " + subprocess.list2cmdline(command)))
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise RuntimeError(f"无法启动 COLMAP：{exc}") from exc

        self.process = process
        if process.stdout is None:
            raise RuntimeError("无法读取 COLMAP 输出。")
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            if line:
                self.events.put(("log", line))
                fraction = self._line_progress(stage, line)
                if fraction is not None:
                    progress = 100 * (base_weight + weight * fraction) / total_weight
                    self.events.put(("progress", progress, line[:180]))
            if self.cancel_requested and process.poll() is None:
                process.terminate()
        code = process.wait()
        self.process = None
        if self.cancel_requested:
            raise InterruptedError("用户取消了重建。")
        if code != 0:
            raise RuntimeError(f"COLMAP 阶段“{stage}”失败，退出代码 {code}。请查看运行日志。")

    @staticmethod
    def _line_progress(stage: str, line: str) -> float | None:
        patterns = (
            r"(?:Processed file|Processing image|Undistorting image|Processing image)\s*\[(\d+)\s*/\s*(\d+)\]",
            r"Processing view\s+(\d+)\s*/\s*(\d+)",
            r"Registering image.*?num_reg_frames=(\d+)",
        )
        for pattern in patterns:
            match = re.search(pattern, line)
            if match:
                current = int(match.group(1))
                total = int(match.group(2)) if match.lastindex and match.lastindex >= 2 else None
                if total:
                    return min(1.0, current / total)
                if stage == "稀疏建图":
                    return min(0.95, current / 1000)
        return None

    def _feature_command(self, colmap, images, database, mask, threads, use_gpu) -> list[str]:
        command = [
            str(colmap), "feature_extractor", "--database_path", str(database), "--image_path", str(images),
            "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1",
            "--FeatureExtraction.use_gpu", self._gpu_flag(use_gpu), "--FeatureExtraction.num_threads", str(threads),
            "--log_target", "stdout", "--log_color", "0",
        ]
        if mask is not None:
            command.extend(["--ImageReader.camera_mask_path", str(mask)])
        return command

    def _matching_command(self, colmap, database, vocab, period, neighbors, threads, loop_enabled, use_gpu) -> list[str]:
        command = [
            str(colmap), "sequential_matcher", "--database_path", str(database),
            "--FeatureMatching.use_gpu", self._gpu_flag(use_gpu), "--FeatureMatching.num_threads", str(threads),
            "--SequentialMatching.overlap", "10", "--SequentialMatching.loop_detection", "1" if loop_enabled else "0",
            "--SequentialMatching.loop_detection_period", str(period),
            "--SequentialMatching.loop_detection_num_images", "100",
            "--SequentialMatching.loop_detection_min_index_distance", "30",
            "--SequentialMatching.loop_detection_num_nearest_neighbors", str(neighbors),
            "--SequentialMatching.loop_detection_num_checks", "128",
            "--log_target", "stdout", "--log_color", "0",
        ]
        if loop_enabled:
            command.extend(["--SequentialMatching.vocab_tree_path", str(vocab)])
        return command

    @staticmethod
    def _mapper_command(colmap, images, database, sparse, threads, fixed_camera) -> list[str]:
        sparse.mkdir(parents=True, exist_ok=True)
        command = [
            str(colmap), "mapper", "--database_path", str(database), "--image_path", str(images),
            "--output_path", str(sparse), "--Mapper.multiple_models", "0",
            "--Mapper.num_threads", str(threads), "--Mapper.ba_use_gpu", "0",
            "--log_target", "stdout", "--log_color", "0",
        ]
        if fixed_camera:
            command.extend(["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"])
        return command

    @staticmethod
    def _registered_image_count(colmap, model) -> int:
        command = [str(colmap), "model_analyzer", "--path", str(model), "--log_target", "stdout", "--log_color", "0"]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        match = re.search(r"Registered images:\s*(\d+)", result.stdout + result.stderr)
        return int(match.group(1)) if match else 0

    @staticmethod
    def _image_dimensions(directory: Path) -> tuple[int, int] | None:
        try:
            first = next(
                (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
                None,
            )
        except OSError:
            return None
        if first is None or first.suffix.lower() not in {".jpg", ".jpeg"}:
            return None
        try:
            data = first.read_bytes()
        except OSError:
            return None
        index = 2
        while index + 9 < len(data):
            if data[index] != 0xFF:
                index += 1
                continue
            marker = data[index + 1]
            index += 2
            if marker in {0xD8, 0xD9}:
                continue
            if index + 2 > len(data):
                break
            length = int.from_bytes(data[index:index + 2], "big")
            if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                return int.from_bytes(data[index + 5:index + 7], "big"), int.from_bytes(data[index + 3:index + 5], "big")
            index += length
        return None

    @staticmethod
    def _undistort_command(colmap, images, sparse, dense, threads) -> list[str]:
        model = PointCloudApp._find_model(sparse)
        if model is None:
            raise RuntimeError("稀疏建图没有生成可用模型。")
        return [
            str(colmap), "image_undistorter", "--image_path", str(images), "--input_path", str(model),
            "--output_path", str(dense), "--output_type", "COLMAP", "--num_threads", str(threads),
            "--log_target", "stdout", "--log_color", "0",
        ]

    def _patch_match_command(self, colmap, dense, max_size, iterations, threads) -> list[str]:
        return [
            str(colmap), "patch_match_stereo", "--workspace_path", str(dense), "--workspace_format", "COLMAP",
            "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.max_image_size", str(max_size),
            "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.cache_size", "8",
            "--PatchMatchStereo.num_threads", str(threads), "--PatchMatchStereo.num_iterations", str(iterations),
            "--log_target", "stdout", "--log_color", "0",
        ]

    @staticmethod
    def _fusion_command(colmap, dense, output, threads) -> list[str]:
        return [
            str(colmap), "stereo_fusion", "--workspace_path", str(dense), "--workspace_format", "COLMAP",
            "--input_type", "geometric", "--output_type", "PLY", "--output_path", str(output / "fused.ply"),
            "--StereoFusion.num_threads", str(threads), "--StereoFusion.cache_size", "8",
            "--StereoFusion.min_num_pixels", "3", "--log_target", "stdout", "--log_color", "0",
        ]

    @staticmethod
    def _gpu_flag(use_gpu: bool) -> str:
        return "1" if use_gpu else "0"

    @staticmethod
    def _find_model(sparse: Path) -> Path | None:
        models = [path.parent for path in sparse.rglob("cameras.bin")]
        return models[0] if models else None

    def cancel(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.cancel_requested = True
            if self.current_job == "capture":
                self.capture_status_var.set("正在停止视频截取")
            else:
                self.status_var.set("正在停止当前 COLMAP 阶段")
            try:
                self.process.terminate()
            except OSError:
                pass

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert("end", event[1] + "\n")
                    self.log.see("end")
                    self.log.configure(state="disabled")
                elif kind == "capture_log":
                    self.capture_log.configure(state="normal")
                    self.capture_log.insert("end", event[1] + "\n")
                    self.capture_log.see("end")
                    self.capture_log.configure(state="disabled")
                elif kind == "stage":
                    self.status_var.set(event[2])
                elif kind == "progress":
                    self.progress_var.set(event[1])
                    self.status_var.set(f"{event[2]}   {event[1]:.1f}%")
                elif kind == "complete":
                    self.progress_var.set(100)
                    self.status_var.set("重建完成，已生成 fused.ply" if event[2] else "稀疏重建完成")
                    self._set_idle(True, event[1])
                    messagebox.showinfo("重建完成", f"结果已保存到\n{event[1]}", parent=self.root)
                elif kind == "cancelled":
                    self.status_var.set("重建已取消")
                    self._set_idle(False)
                elif kind == "error":
                    self.status_var.set("重建失败")
                    self._set_idle(False)
                    messagebox.showerror("重建失败", event[1], parent=self.root)
                elif kind == "capture_complete":
                    self.capture_progress_var.set(100)
                    self.capture_status_var.set(f"截取完成，共生成 {event[2]} 张图片")
                    self._set_capture_idle(True, event[1])
                    messagebox.showinfo(
                        "截取完成", f"已生成 {event[2]} 张 JPEG 图片\n保存到：\n{event[1]}", parent=self.root
                    )
                elif kind == "capture_cancelled":
                    self.capture_status_var.set("视频截取已中断")
                    self._set_capture_idle(False)
                elif kind == "capture_error":
                    self.capture_status_var.set("视频截取失败")
                    self._set_capture_idle(False)
                    messagebox.showerror("视频截取失败", event[1], parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _set_idle(self, completed: bool, output: str | None = None) -> None:
        self.start_button.configure(state="normal")
        state_path = Path(self.output_var.get().strip()) / "point_cloud_state.json"
        can_resume = not completed and state_path.is_file()
        self.resume_button.configure(state="normal" if can_resume else "disabled")
        self.cancel_button.configure(state="disabled")
        self.open_button.configure(state="normal" if completed else "disabled")
        if output:
            self.output_var.set(output)
            state_path = Path(output) / "point_cloud_state.json"
            self.resume_button.configure(state="disabled" if completed else "normal" if state_path.is_file() else "disabled")

    def _set_capture_idle(self, completed: bool, output: str | None = None) -> None:
        self.capture_start_button.configure(state="normal")
        self.capture_cancel_button.configure(state="disabled")
        self.capture_open_button.configure(state="normal" if completed else "disabled")
        if output:
            self.capture_output_var.set(output)

    def open_output(self) -> None:
        output = Path(self.output_var.get().strip())
        if output.is_dir():
            try:
                subprocess.Popen(["explorer", str(output)])
            except OSError as exc:
                messagebox.showerror("无法打开目录", str(exc), parent=self.root)

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno("退出", "后台任务正在运行。取消任务并退出吗？", parent=self.root):
                return
            self.closing = True
            self.cancel()
            if self.current_job == "capture":
                self.capture_status_var.set("正在停止并退出")
            else:
                self.status_var.set("正在保存中断状态")
            self.root.after(100, self._close_when_idle)
            return
        self.root.destroy()

    def _close_when_idle(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.root.after(100, self._close_when_idle)
        else:
            self.root.destroy()


def main() -> None:
    app_root = tk.Tk()
    PointCloudApp(app_root)
    app_root.mainloop()


if __name__ == "__main__":
    main()
