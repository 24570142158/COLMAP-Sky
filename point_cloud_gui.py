#!/usr/bin/env python3
"""COLMAP 点云项目工作流。

依据 docs/point-cloud-project-workflow-design.md 实现唯一约定的目录、界面、
项目身份、续接校验和稠密点云查看行为。

只依赖 Python 标准库：运行本程序不需要 numpy、Pillow 或 PyTorch。
"""

from __future__ import annotations

import hashlib
import math
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from video_frames.extract_frames import frame_probe_command, frame_render_command, video_input

import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

# ---------------------------------------------------------------------------
# 1. 常量与路径约定（设计文档第 2 节）
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
COLMAP_EXE = ROOT / "bin" / "colmap.exe"
PLUGINS_DIR = ROOT / "plugins"
MODELS_DIR = ROOT / "models"
VOCAB_TREE = MODELS_DIR / "vocab_tree_faiss_flickr100K_words256K.bin"
SCREENSHOT_ROOT = ROOT / "Screenshot"
MAP_ROOT = ROOT / "Map"
FRAME_SCRIPT = ROOT / "video_frames" / "extract_frames.py"
CAMERA_MASK_1280 = ROOT / "camera-mask-ui-1280x720.png"
CAMERA_MASK_1920 = ROOT / "camera-mask-ui-1920x1080.png"
APPLICATION_DIRECTORIES = (ROOT / "video_frames", MODELS_DIR, SCREENSHOT_ROOT, MAP_ROOT, ROOT / "logs")

COLMAP_RELEASES_URL = "https://github.com/colmap/colmap/releases"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
VIDEO_EXTENSIONS = (".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mts", ".webm")

PROJECT_MANIFEST_NAME = "project.json"
STATE_FILE_NAME = "point_cloud_state.json"
DATABASE_NAME = "database.db"
FUSED_PLY_NAME = "fused.ply"
SPARSE_DIR_NAME = "sparse"
DENSE_DIR_NAME = "dense"
SPARSE_MODEL_RELPATH = Path("sparse") / "0"

# 阶段索引固定（设计文档 7.2 节）：0 特征提取、1 匹配、2 稀疏建图、
# 3 去畸变、4 稠密深度、5 点云融合。
STAGE_NAMES = (
    "特征提取",
    "图像匹配",
    "稀疏建图",
    "图像去畸变",
    "稠密深度",
    "点云融合",
)
SPARSE_STAGES_DONE = 3  # completed_stage >= 3 表示前三个阶段已完成
STAGE_WEIGHTS = (14, 22, 22, 8, 28, 6)
SPARSE_MODEL_FILES = ("cameras.bin", "images.bin", "points3D.bin")

MANIFEST_SCHEMA_VERSION = 1
STATE_SCHEMA_VERSION = 1
SUPPORTED_MANIFEST_VERSIONS = frozenset({1})
SUPPORTED_STATE_VERSIONS = frozenset({1})

STATUS_READY = "ready"
STATUS_RUNNING = "running"
STATUS_INTERRUPTED = "interrupted"
STATUS_FAILED = "failed"
STATUS_COMPLETE = "complete"
KNOWN_STATUSES = frozenset({STATUS_READY, STATUS_RUNNING, STATUS_INTERRUPTED, STATUS_FAILED, STATUS_COMPLETE})

QUALITY_PRESETS = {
    "快速 384 px / 1 次迭代": (384, 1),
    "平衡 768 px / 3 次迭代": (768, 3),
    "高精度 1024 px / 5 次迭代": (1024, 5),
}
DEFAULT_QUALITY = "快速 384 px / 1 次迭代"

MAX_PROJECT_NAME_LENGTH = 100
INVALID_NAME_CHARS = '<>:"/\\|?*'
RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RE_REGISTERED_IMAGES = re.compile(r"Registered images:\s*(\d+)")
RE_MODEL_POINTS = re.compile(r"\bPoints:\s*(\d+)")
RE_FRAME_PROGRESS = re.compile(r"^frame=(\d+)\s*$")
RE_TOTAL_FRAMES = re.compile(r"^total_frames=(\d+)\s*$")


class WorkflowError(Exception):
    """用户可见的工作流错误：校验失败、COLMAP 阶段失败等。"""


class ManifestError(WorkflowError):
    """project.json 缺失、损坏或字段不合法。"""


class StateError(WorkflowError):
    """检查点缺失、损坏或版本不受支持。"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 2. 项目名规则（设计文档第 2 节）
# ---------------------------------------------------------------------------


def normalize_project_name(raw: str) -> str:
    """去掉首尾空格后的项目名。"""

    return (raw or "").strip()


def project_key(name: str) -> str:
    """Windows 不区分大小写的判重键。"""

    return normalize_project_name(name).casefold()


def validate_project_name(raw: str) -> str:
    """校验并返回规范项目名；不合法时抛出 ValueError。"""

    name = normalize_project_name(raw)
    if not name:
        raise ValueError("项目名称不能为空。")
    if name in {".", ".."}:
        raise ValueError("项目名称不能是 . 或 ..。")
    if len(name) > MAX_PROJECT_NAME_LENGTH:
        raise ValueError(f"项目名称最多 {MAX_PROJECT_NAME_LENGTH} 个字符。")
    for char in name:
        if char in INVALID_NAME_CHARS:
            raise ValueError(f"项目名称不能包含字符 {char!r}。")
        if ord(char) < 32:
            raise ValueError("项目名称不能包含控制字符。")
    if name[-1] in " .":
        raise ValueError("项目名称不能以空格或句点结尾。")
    stem = name.split(".")[0].upper()
    if stem in RESERVED_DEVICE_NAMES:
        raise ValueError(f"项目名称不能使用 Windows 保留设备名 {stem}。")
    return name


def existing_child_insensitive(parent: Path, name: str) -> Path | None:
    """在 parent 下按 Windows 大小写不敏感规则查找同名目录。"""

    key = project_key(name)
    try:
        with os.scandir(parent) as iterator:
            for entry in iterator:
                if entry.is_dir() and entry.name.casefold() == key:
                    return Path(entry.path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise WorkflowError(f"无法读取目录 {parent}：{exc}") from exc
    return None


def screenshot_dir(project_name: str) -> Path:
    return SCREENSHOT_ROOT / project_name


def map_dir(project_name: str) -> Path:
    return MAP_ROOT / project_name


def ensure_application_directories() -> None:
    """COLMAP 可用后初始化应用需要的目录。"""

    for directory in APPLICATION_DIRECTORIES:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise WorkflowError(f"无法创建程序目录 {directory}：{exc}") from exc


def default_camera_mask_path() -> str:
    return str(CAMERA_MASK_1920) if CAMERA_MASK_1920.is_file() else ""


# ---------------------------------------------------------------------------
# 3. 图片扫描与清单（设计文档第 6 节）
# ---------------------------------------------------------------------------


def scan_project_images(directory: Path) -> list[Path]:
    """只返回目录的直接子文件中的受支持图片，按规范化相对路径排序。"""

    images: list[Path] = []
    try:
        with os.scandir(directory) as iterator:
            for entry in iterator:
                if not entry.is_file():
                    continue
                if Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(Path(entry.path))
    except FileNotFoundError as exc:
        raise WorkflowError(f"图片目录不存在：{directory}") from exc
    except OSError as exc:
        raise WorkflowError(f"无法读取图片目录 {directory}：{exc}") from exc
    images.sort(key=lambda path: (path.name.casefold(), path.name))
    return images


def normalize_relative(name: str) -> str:
    """统一分隔符为 /，并去掉首尾分隔符与 ./ 前缀。"""

    text = str(name).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text.strip("/")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_entry(path: Path, directory: Path) -> dict:
    try:
        size = path.stat().st_size
        digest = sha256_of(path)
    except OSError as exc:
        raise WorkflowError(f"无法读取图片 {path}：{exc}") from exc
    return {
        "relative_path": normalize_relative(path.relative_to(directory).as_posix()),
        "size_bytes": size,
        "sha256": digest,
    }


def compute_image_entries(directory: Path) -> list[dict]:
    """重新计算实际图片的相对路径、字节数和 SHA-256。"""

    return [image_entry(path, directory) for path in scan_project_images(directory)]


def write_json_atomic(path: Path, payload: dict) -> None:
    """临时文件 + 原子替换写入 UTF-8 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise WorkflowError(f"无法写入 {path}：{exc}") from exc


def build_manifest(project_id: str, project_name: str, entries: list[dict], with_timestamps: bool) -> dict:
    ordered = sorted(entries, key=lambda item: item["relative_path"].casefold())
    payload: dict = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project_id": project_id,
        "project_name": project_name,
        "images": ordered,
    }
    if with_timestamps:
        stamp = now_iso()
        payload["created_at"] = stamp
        payload["updated_at"] = stamp
    return payload


def write_manifest(directory: Path, project_id: str, project_name: str, entries: list[dict], with_timestamps: bool) -> Path:
    payload = build_manifest(project_id, project_name, entries, with_timestamps)
    target = directory / PROJECT_MANIFEST_NAME
    if with_timestamps and target.is_file():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            created = previous.get("created_at")
            if isinstance(created, str) and created:
                payload["created_at"] = created
        except (OSError, json.JSONDecodeError):
            pass
    write_json_atomic(target, payload)
    return target


def validate_manifest_payload(payload: object, expected_name: str, origin: Path) -> dict:
    """校验 project.json 的字段约束（设计文档第 6 节）。"""

    if not isinstance(payload, dict):
        raise ManifestError(f"项目清单不是 JSON 对象：{origin}")
    version = payload.get("schema_version")
    if version not in SUPPORTED_MANIFEST_VERSIONS:
        raise ManifestError(f"项目清单版本不受支持（schema_version={version!r}）：{origin}")
    project_id = payload.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        raise ManifestError(f"项目清单缺少 project_id：{origin}")
    try:
        uuid.UUID(project_id.strip())
    except (ValueError, AttributeError) as exc:
        raise ManifestError(f"项目清单的 project_id 不是合法 UUID：{origin}") from exc
    name = payload.get("project_name")
    if not isinstance(name, str) or name != expected_name:
        raise ManifestError(
            f"项目清单的 project_name={name!r} 与目录名 {expected_name!r} 不一致：{origin}"
        )
    raw_images = payload.get("images")
    if not isinstance(raw_images, list):
        raise ManifestError(f"项目清单缺少 images 列表：{origin}")

    entries: list[dict] = []
    seen: dict[str, str] = {}
    for item in raw_images:
        if not isinstance(item, dict):
            raise ManifestError(f"项目清单的 images 条目不是对象：{origin}")
        relative = item.get("relative_path")
        size = item.get("size_bytes")
        digest = item.get("sha256")
        if not isinstance(relative, str) or not relative.strip():
            raise ManifestError(f"项目清单存在空的 relative_path：{origin}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"项目清单的 size_bytes 非法（{relative}）：{origin}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ManifestError(f"项目清单的 sha256 必须是小写十六进制摘要（{relative}）：{origin}")
        normalized = normalize_relative(relative)
        key = normalized.casefold()
        if key in seen:
            raise ManifestError(
                f"项目清单存在重复或大小写冲突的图像：{seen[key]!r} 与 {normalized!r}（{origin}）"
            )
        seen[key] = normalized
        entries.append({"relative_path": normalized, "size_bytes": size, "sha256": digest})

    if not entries:
        raise ManifestError(f"项目清单没有列出任何图像：{origin}")

    return {
        "schema_version": version,
        "project_id": project_id.strip(),
        "project_name": name,
        "images": sorted(entries, key=lambda item: item["relative_path"].casefold()),
    }


def load_manifest(path: Path, expected_name: str) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ManifestError(f"缺少项目清单：{path}") from exc
    except OSError as exc:
        raise ManifestError(f"无法读取项目清单 {path}：{exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"项目清单不是合法 JSON：{path}（{exc}）") from exc
    return validate_manifest_payload(payload, expected_name, path)


def compare_image_entries(expected: list[dict], actual: list[dict]) -> list[str]:
    """严格比较清单与实际图片：数量、名称、大小、哈希任一不同即不匹配。"""

    expected_map = {item["relative_path"].casefold(): item for item in expected}
    actual_map = {item["relative_path"].casefold(): item for item in actual}

    missing = [expected_map[key]["relative_path"] for key in expected_map if key not in actual_map]
    extra = [actual_map[key]["relative_path"] for key in actual_map if key not in expected_map]
    changed_size: list[str] = []
    changed_hash: list[str] = []
    for key, item in expected_map.items():
        counterpart = actual_map.get(key)
        if counterpart is None:
            continue
        if counterpart["size_bytes"] != item["size_bytes"]:
            changed_size.append(item["relative_path"])
        elif counterpart["sha256"] != item["sha256"]:
            changed_hash.append(item["relative_path"])

    problems: list[str] = []
    if missing:
        problems.append(format_name_list("清单中有但目录缺失", missing))
    if extra:
        problems.append(format_name_list("目录中有但清单未记录", extra))
    if changed_size:
        problems.append(format_name_list("字节数已改变", changed_size))
    if changed_hash:
        problems.append(format_name_list("内容哈希已改变", changed_hash))
    return problems


def format_name_list(label: str, names: list[str]) -> str:
    ordered = sorted(names, key=lambda item: item.casefold())
    head = "、".join(ordered[:20])
    total = len(ordered)
    if total > 20:
        return f"{label} {total} 个（前 20 项）：{head} …"
    return f"{label} {total} 个：{head}"


def compare_manifests(screenshot_manifest: dict, map_manifest: dict) -> list[str]:
    problems: list[str] = []
    if screenshot_manifest["project_id"] != map_manifest["project_id"]:
        problems.append(
            f"两份 project.json 的 project_id 不一致：Screenshot={screenshot_manifest['project_id']}，"
            f"Map={map_manifest['project_id']}"
        )
    if screenshot_manifest["project_name"] != map_manifest["project_name"]:
        problems.append(
            f"两份 project.json 的 project_name 不一致：Screenshot={screenshot_manifest['project_name']!r}，"
            f"Map={map_manifest['project_name']!r}"
        )
    mismatch = compare_image_entries(screenshot_manifest["images"], map_manifest["images"])
    if mismatch:
        problems.append("Screenshot 与 Map 的图片清单不一致：" + "；".join(mismatch))
    return problems


# ---------------------------------------------------------------------------
# 4. 数据库与稀疏模型校验
# ---------------------------------------------------------------------------


def read_database_image_names(database_path: Path) -> list[str]:
    """只读打开 database.db 并返回 COLMAP images 表的 name 列。"""

    if not database_path.is_file():
        raise WorkflowError(f"缺少 COLMAP 数据库：{database_path}")
    if database_path.stat().st_size == 0:
        raise WorkflowError(f"COLMAP 数据库为空文件：{database_path}")
    uri = "file:" + database_path.as_posix() + "?mode=ro"
    connection = None
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=10)
        rows = connection.execute("SELECT name FROM images").fetchall()
    except sqlite3.Error as exc:
        raise WorkflowError(f"无法读取 COLMAP 数据库 {database_path}：{exc}") from exc
    finally:
        if connection is not None:
            connection.close()
    return [str(row[0]) for row in rows]


def compare_database_images(manifest_entries: list[dict], database_names: list[str]) -> list[str]:
    """按 Windows 大小写不敏感方式比较图像集合（设计文档第 6 节）。"""

    expected = {item["relative_path"].casefold(): item["relative_path"] for item in manifest_entries}
    actual: dict[str, str] = {}
    duplicated: list[str] = []
    for raw in database_names:
        normalized = normalize_relative(raw)
        key = normalized.casefold()
        if key in actual:
            duplicated.append(normalized)
        actual[key] = normalized

    missing = [expected[key] for key in expected if key not in actual]
    extra = [actual[key] for key in actual if key not in expected]

    problems: list[str] = []
    if missing:
        problems.append(format_name_list("数据库中缺失的图像", missing))
    if extra:
        problems.append(format_name_list("数据库中多余的图像", extra))
    if duplicated:
        problems.append(format_name_list("数据库中存在大小写冲突的图像", duplicated))
    return problems


def inspect_sparse_model(model_dir: Path, colmap_exe: Path, timeout: float = 300.0) -> tuple[int, int]:
    """校验 sparse/0 的三件套并用 model_analyzer 确认注册图像与非空点云。"""

    if not model_dir.is_dir():
        raise WorkflowError(f"缺少稀疏模型目录：{model_dir}")
    missing = [name for name in SPARSE_MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise WorkflowError(f"稀疏模型缺少文件：{'、'.join(missing)}（{model_dir}）")
    for name in SPARSE_MODEL_FILES:
        path = model_dir / name
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise WorkflowError(f"无法读取稀疏模型文件 {path}：{exc}") from exc
        if size == 0:
            raise WorkflowError(f"稀疏模型文件为空：{path}")

    command = [
        str(colmap_exe),
        "model_analyzer",
        "--path",
        str(model_dir),
        *colmap_log_flags(),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
            env=colmap_environment(),
        )
    except OSError as exc:
        raise WorkflowError(f"无法运行 COLMAP model_analyzer：{exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise WorkflowError("COLMAP model_analyzer 超时，无法确认稀疏模型是否有效。") from exc

    output = (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode != 0:
        raise WorkflowError(
            "COLMAP model_analyzer 读取稀疏模型失败，退出代码 "
            f"{completed.returncode}。输出摘录：{tail_text(output, 400)}"
        )
    registered_match = RE_REGISTERED_IMAGES.search(output)
    points_match = RE_MODEL_POINTS.search(output)
    if registered_match is None or points_match is None:
        raise WorkflowError(f"无法解析 model_analyzer 输出，无法确认稀疏模型有效：{tail_text(output, 400)}")
    registered = int(registered_match.group(1))
    points = int(points_match.group(1))
    if registered < 1:
        raise WorkflowError("稀疏模型没有注册任何图像，未形成有效点云。")
    if points < 1:
        raise WorkflowError("稀疏模型没有 3D 点，未形成有效点云。")
    return registered, points


def tail_text(text: str, limit: int) -> str:
    text = (text or "").strip().replace("\r", "")
    if len(text) <= limit:
        return text
    return "…" + text[-limit:]


# ---------------------------------------------------------------------------
# 5. 检查点（设计文档第 8 节）
# ---------------------------------------------------------------------------


def build_state(
    project_id: str,
    status: str,
    completed_stage: int,
    current_stage: str,
    options: dict,
    pid: int | None = None,
) -> dict:
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "project_id": project_id,
        "status": status,
        "completed_stage": int(completed_stage),
        "current_stage": current_stage or "",
        "updated_at": now_iso(),
        "options": dict(options),
        "pid": int(pid) if pid else 0,
    }


def write_state(map_path: Path, payload: dict) -> None:
    write_json_atomic(map_path / STATE_FILE_NAME, payload)


def load_state(map_path: Path) -> dict:
    path = map_path / STATE_FILE_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise StateError(f"缺少重建检查点：{path}") from exc
    except OSError as exc:
        raise StateError(f"无法读取重建检查点 {path}：{exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StateError(f"重建检查点不是合法 JSON：{path}（{exc}）") from exc
    if not isinstance(payload, dict):
        raise StateError(f"重建检查点不是 JSON 对象：{path}")
    version = payload.get("schema_version")
    if version not in SUPPORTED_STATE_VERSIONS:
        raise StateError(f"重建检查点版本不受支持（schema_version={version!r}）：{path}")
    project_id = payload.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        raise StateError(f"重建检查点缺少 project_id：{path}")
    status = payload.get("status")
    if status not in KNOWN_STATUSES:
        raise StateError(f"重建检查点状态非法（status={status!r}）：{path}")
    completed = payload.get("completed_stage")
    if not isinstance(completed, int) or isinstance(completed, bool) or not 0 <= completed <= len(STAGE_NAMES):
        raise StateError(f"重建检查点的 completed_stage 非法（{completed!r}）：{path}")
    current = payload.get("current_stage")
    if not isinstance(current, str):
        raise StateError(f"重建检查点的 current_stage 非法：{path}")
    options = payload.get("options")
    if not isinstance(options, dict):
        options = {}
    pid = payload.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 0:
        pid = 0
    return {
        "schema_version": version,
        "project_id": project_id.strip(),
        "status": status,
        "completed_stage": completed,
        "current_stage": current,
        "updated_at": payload.get("updated_at", ""),
        "options": options,
        "pid": pid,
    }


def process_still_alive(pid: int, image_name: str = "colmap.exe") -> bool | None:
    """判断 pid 是否仍是活动的 COLMAP 进程；无法判定时返回 None。"""

    if pid <= 0:
        return False
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    lines = [line for line in (completed.stdout or "").splitlines() if line.strip()]
    if not lines:
        return False
    first = lines[0]
    if "INFO" in first or "No tasks" in first:
        return False
    if first.count('","') < 1:
        return False
    executable = first.split('","')[0].strip('"')
    return executable.casefold() == image_name.casefold()


def completed_stage_artifacts(map_path: Path, completed_stage: int) -> list[str]:
    """续接前确认检查点声称已完成的阶段确实留下了产物。"""

    problems: list[str] = []
    dense = map_path / DENSE_DIR_NAME
    if completed_stage >= 1 and not (map_path / DATABASE_NAME).is_file():
        problems.append("检查点声称已完成特征提取，但缺少 database.db。")
    if completed_stage >= 3:
        model = map_path / SPARSE_MODEL_RELPATH
        missing = [name for name in SPARSE_MODEL_FILES if not (model / name).is_file()]
        if missing:
            problems.append(f"检查点声称已完成稀疏建图，但 sparse/0 缺少：{'、'.join(missing)}。")
    if completed_stage >= 4:
        for relative in ("sparse", "images"):
            if not (dense / relative).is_dir():
                problems.append(f"检查点声称已完成图像去畸变，但缺少 dense/{relative}/。")
    if completed_stage >= 5:
        depth_maps = dense / "stereo" / "depth_maps"
        has_depth = depth_maps.is_dir() and any(depth_maps.iterdir())
        if not has_depth:
            problems.append("检查点声称已完成稠密深度，但 dense/stereo/depth_maps/ 为空或缺失。")
    if completed_stage >= 6 and not (map_path / FUSED_PLY_NAME).is_file():
        problems.append("检查点声称已完成点云融合，但缺少 fused.ply。")
    return problems


# ---------------------------------------------------------------------------
# 6. 工作区解析与校验
# ---------------------------------------------------------------------------


@dataclass
class ReconstructionOptions:
    """一次重建使用的稀疏/稠密选项，写入检查点用于续接一致性校验。"""

    dense_enabled: bool = True
    quality: str = DEFAULT_QUALITY
    use_gpu: bool = True
    threads: int = 8
    loop_detection: bool = False
    loop_period: int = 10
    loop_neighbors: int = 5
    fixed_camera: bool = True
    camera_mask: str = ""

    def as_dict(self) -> dict:
        return {
            "dense_enabled": bool(self.dense_enabled),
            "quality": self.quality,
            "use_gpu": bool(self.use_gpu),
            "threads": int(self.threads),
            "loop_detection": bool(self.loop_detection),
            "loop_period": int(self.loop_period),
            "loop_neighbors": int(self.loop_neighbors),
            "fixed_camera": bool(self.fixed_camera),
            "camera_mask": self.camera_mask,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ReconstructionOptions":
        defaults = cls()
        if not isinstance(payload, dict):
            return defaults
        return cls(
            dense_enabled=bool(payload.get("dense_enabled", defaults.dense_enabled)),
            quality=str(payload.get("quality", defaults.quality)),
            use_gpu=bool(payload.get("use_gpu", defaults.use_gpu)),
            threads=int(payload.get("threads", defaults.threads) or defaults.threads),
            loop_detection=bool(payload.get("loop_detection", defaults.loop_detection)),
            loop_period=int(payload.get("loop_period", defaults.loop_period) or defaults.loop_period),
            loop_neighbors=int(payload.get("loop_neighbors", defaults.loop_neighbors) or defaults.loop_neighbors),
            fixed_camera=bool(payload.get("fixed_camera", defaults.fixed_camera)),
            camera_mask=str(payload.get("camera_mask", defaults.camera_mask) or ""),
        )

    def compare(self, other: "ReconstructionOptions") -> list[str]:
        mine = self.as_dict()
        theirs = other.as_dict()
        labels = {
            "dense_enabled": "生成稠密点云",
            "quality": "稠密质量",
            "use_gpu": "使用 GPU",
            "threads": "CPU 线程",
            "loop_detection": "回环检测",
            "loop_period": "回环检测间隔",
            "loop_neighbors": "回环近邻数",
            "fixed_camera": "固定相机焦距和畸变",
            "camera_mask": "相机遮罩",
        }
        differences = []
        for key, label in labels.items():
            if mine[key] != theirs[key]:
                differences.append(f"{label}（检查点={theirs[key]!r}，当前={mine[key]!r}）")
        return differences


@dataclass
class ReconstructionPlan:
    project_name: str
    project_id: str
    images_dir: Path
    map_path: Path
    mode: str
    start_stage: int
    options: ReconstructionOptions
    state: dict = field(default_factory=dict)


def ensure_project_directories(project_name: str) -> tuple[Path, Path]:
    images_dir = screenshot_dir(project_name)
    if not images_dir.is_dir():
        raise WorkflowError(f"截图项目目录不存在：{images_dir}")
    target_map = map_dir(project_name)
    return images_dir, target_map


def prepare_new_project(project_name: str, options: ReconstructionOptions) -> ReconstructionPlan:
    """为全新建图执行校验（设计文档 4.1、6、7.1 节）。不通过时不写任何文件。"""

    name = validate_project_name(project_name)
    images_dir, target_map = ensure_project_directories(name)

    images = scan_project_images(images_dir)
    if len(images) < 2:
        raise WorkflowError(
            f"截图项目 {name!r} 只有 {len(images)} 张受支持图片，至少需要 2 张。"
            "支持的扩展名：.jpg/.jpeg/.png/.tif/.tiff/.bmp。"
        )

    if target_map.exists():
        if not target_map.is_dir():
            raise WorkflowError(f"点云工作区路径已被同名文件占用：{target_map}")
        try:
            existing = list(os.scandir(target_map))
        except OSError as exc:
            raise WorkflowError(f"无法读取点云工作区 {target_map}：{exc}") from exc
        if existing:
            raise WorkflowError(
                f"点云工作区 Map/{name} 不是空目录，不能开始全新建图，也不会自动删除现有内容。"
                "请改用“继续重建”，或人工处理该目录后再试。"
            )

    entries = compute_image_entries(images_dir)
    manifest_path = images_dir / PROJECT_MANIFEST_NAME
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path, name)
        problems = compare_image_entries(manifest["images"], entries)
        if problems:
            raise WorkflowError(
                "截图目录中的图片与 project.json 不一致，已阻止重建，未修改任何文件：\n"
                + "\n".join(f"· {item}" for item in problems)
                + "\n如确需按当前图片重建，请把图片恢复到清单记录的状态。"
            )
        project_id = manifest["project_id"]
    else:
        project_id = str(uuid.uuid4())
        write_manifest(images_dir, project_id, name, entries, with_timestamps=False)

    return ReconstructionPlan(
        project_name=name,
        project_id=project_id,
        images_dir=images_dir,
        map_path=target_map,
        mode="new",
        start_stage=0,
        options=options,
    )


def prepare_resume_project(project_name: str, options: ReconstructionOptions) -> ReconstructionPlan:
    """为续接建图执行设计文档 7.2 节的全部校验。不通过时不写任何文件。"""

    name = validate_project_name(project_name)
    images_dir, target_map = ensure_project_directories(name)

    if not target_map.is_dir():
        raise WorkflowError(f"点云工作区不存在：{target_map}，无法继续重建。")

    screenshot_manifest = load_manifest(images_dir / PROJECT_MANIFEST_NAME, name)
    map_manifest = load_manifest(target_map / PROJECT_MANIFEST_NAME, name)

    problems = compare_manifests(screenshot_manifest, map_manifest)
    if problems:
        raise WorkflowError(
            "Screenshot 与 Map 的项目身份不一致，已阻止续接：\n" + "\n".join(f"· {item}" for item in problems)
        )

    if screenshot_manifest["project_id"] != map_manifest["project_id"]:
        raise WorkflowError("两份 project.json 的 project_id 不一致，已阻止续接。")

    state = load_state(target_map)
    if state["project_id"] != screenshot_manifest["project_id"]:
        raise WorkflowError(
            "重建检查点的 project_id 与 project.json 不一致，已阻止续接："
            f"检查点={state['project_id']}，清单={screenshot_manifest['project_id']}。"
        )
    if state["status"] == STATUS_COMPLETE:
        raise WorkflowError("该项目已经完成重建，无需继续。")

    if state["status"] == STATUS_RUNNING:
        alive = process_still_alive(state["pid"])
        if alive is None:
            raise WorkflowError(
                "重建检查点状态为 running，但无法确认本项目的 COLMAP 进程是否仍在运行。"
                "请先确认没有活动的 COLMAP 进程后再继续。"
            )
        if alive:
            raise WorkflowError(
                f"重建检查点状态为 running，且进程 {state['pid']} 仍在运行。"
                "请先等待该次重建结束或中断它，再继续。"
            )

    completed_stage = state["completed_stage"]
    if completed_stage == 0:
        current_stage = state["current_stage"]
        if current_stage not in ("", STAGE_NAMES[0]):
            raise WorkflowError(
                f"检查点阶段与 completed_stage 不一致（{current_stage!r}，completed_stage=0），已阻止续接。"
            )

        actual_entries = compute_image_entries(images_dir)
        image_problems = compare_image_entries(screenshot_manifest["images"], actual_entries)
        if image_problems:
            raise WorkflowError(
                "截图目录中的实际图片与 project.json 不一致，已阻止续接，未修改任何文件：\n"
                + "\n".join(f"· {item}" for item in image_problems)
            )

        return ReconstructionPlan(
            project_name=name,
            project_id=screenshot_manifest["project_id"],
            images_dir=images_dir,
            map_path=target_map,
            mode="resume",
            start_stage=0,
            options=options,
            state=state,
        )

    if completed_stage < SPARSE_STAGES_DONE:
        raise WorkflowError(
            f"检查点显示只完成 {completed_stage} 个阶段，稀疏建图尚未成功结束（completed_stage="
            f"{completed_stage}，要求至少 {SPARSE_STAGES_DONE}）。"
            "此时还没有可验证的点云，无法续接；可靠的做法是保留现有数据并人工核对。"
            "设计规定不得从头重跑已完成的稀疏阶段，也不得把中断在稀疏建图之前的工作区当作可续接点云。"
        )

    saved_options = ReconstructionOptions.from_dict(state["options"])
    differences = options.compare(saved_options)
    if differences:
        raise WorkflowError(
            "当前重建设置与检查点记录不一致，已阻止续接：\n"
            + "\n".join(f"· {item}" for item in differences)
            + "\n请把设置改回检查点记录的值后再继续。"
        )

    artifact_problems = completed_stage_artifacts(target_map, completed_stage)
    if artifact_problems:
        raise WorkflowError(
            "检查点声称已完成的阶段缺少对应产物，已停止且不会回退重跑：\n"
            + "\n".join(f"· {item}" for item in artifact_problems)
        )

    actual_entries = compute_image_entries(images_dir)
    image_problems = compare_image_entries(screenshot_manifest["images"], actual_entries)
    if image_problems:
        raise WorkflowError(
            "截图目录中的实际图片与 project.json 不一致，已阻止续接，未修改任何文件：\n"
            + "\n".join(f"· {item}" for item in image_problems)
        )

    database_names = read_database_image_names(target_map / DATABASE_NAME)
    database_problems = compare_database_images(screenshot_manifest["images"], database_names)
    if database_problems:
        raise WorkflowError(
            "database.db 的 images 表与项目清单不一致，已阻止续接，未修改任何文件：\n"
            + "\n".join(f"· {item}" for item in database_problems)
        )

    inspect_sparse_model(target_map / SPARSE_MODEL_RELPATH, COLMAP_EXE)

    return ReconstructionPlan(
        project_name=name,
        project_id=screenshot_manifest["project_id"],
        images_dir=images_dir,
        map_path=target_map,
        mode="resume",
        start_stage=completed_stage,
        options=saved_options,
        state=state,
    )


def reset_partial_feature_database(map_path: Path) -> None:
    """重置无法读取且不含可恢复特征的空数据库。"""

    for suffix in ("", "-wal", "-shm", "-journal"):
        path = map_path / f"{DATABASE_NAME}{suffix}"
        if path.exists():
            if not path.is_file():
                raise WorkflowError(f"无法重试特征提取，数据库路径不是文件：{path}")
            try:
                path.unlink()
            except OSError as exc:
                raise WorkflowError(f"无法重置未完成的特征数据库 {path}：{exc}") from exc


def pending_feature_images(map_path: Path, images_dir: Path) -> tuple[list[str], bool]:
    """返回还没有完整特征的图像名，以及数据库是否需要重置。"""

    expected_names = [path.name for path in scan_project_images(images_dir)]
    database_path = map_path / DATABASE_NAME
    if not database_path.exists():
        return expected_names, False
    if not database_path.is_file():
        raise WorkflowError(f"特征数据库路径不是文件：{database_path}")
    if database_path.stat().st_size == 0:
        return expected_names, True

    try:
        with database_path.open("rb") as handle:
            signature = handle.read(16)
    except OSError as exc:
        raise WorkflowError(f"无法读取特征数据库 {database_path}：{exc}") from exc
    if signature != b"SQLite format 3\x00":
        raise WorkflowError(f"特征数据库不是有效的 SQLite 文件，已保留原文件：{database_path}")

    connection = None
    try:
        connection = sqlite3.connect(str(database_path), timeout=10)
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if "images" not in tables:
            return expected_names, True
        if not {"keypoints", "descriptors"}.issubset(tables):
            return expected_names, True

        image_rows = connection.execute("SELECT image_id, name FROM images").fetchall()
        expected = {name.casefold() for name in expected_names}
        image_names: dict[int, str] = {}
        seen_names: set[str] = set()
        for image_id, raw_name in image_rows:
            name = normalize_relative(str(raw_name))
            key = name.casefold()
            if key in seen_names:
                raise WorkflowError(f"特征数据库中存在重复图像名：{name}")
            if key not in expected:
                raise WorkflowError(f"特征数据库包含当前项目清单之外的图像：{name}")
            seen_names.add(key)
            image_names[int(image_id)] = name

        keypoint_ids = {int(row[0]) for row in connection.execute("SELECT image_id FROM keypoints")}
        descriptor_ids = {int(row[0]) for row in connection.execute("SELECT image_id FROM descriptors")}
        feature_ids = keypoint_ids | descriptor_ids
        if feature_ids - image_names.keys():
            raise WorkflowError("特征数据库包含无法对应到图像的特征记录，已保留数据库供检查。")

        complete_ids = keypoint_ids & descriptor_ids
        incomplete_ids = feature_ids - complete_ids
        if incomplete_ids:
            connection.executemany("DELETE FROM keypoints WHERE image_id = ?", ((item,) for item in incomplete_ids))
            connection.executemany("DELETE FROM descriptors WHERE image_id = ?", ((item,) for item in incomplete_ids))
            connection.commit()

        complete_names = {image_names[item].casefold() for item in complete_ids}
        return [name for name in expected_names if name.casefold() not in complete_names], False
    except WorkflowError:
        raise
    except sqlite3.Error as exc:
        raise WorkflowError(f"无法检查特征数据库 {database_path}：{exc}。数据库已保留。") from exc
    finally:
        if connection is not None:
            connection.close()


def fused_ply_vertex_count(path: Path) -> int:
    """读取 PLY 头并返回顶点数；不是 PLY 或顶点数为 0 时抛出 WorkflowError。"""

    try:
        if path.stat().st_size <= 0:
            raise WorkflowError(f"fused.ply 是空文件：{path}")
        with path.open("rb") as handle:
            header = handle.readline()
            if header.strip() != b"ply":
                raise WorkflowError(f"fused.ply 不是合法的 PLY 文件（缺少 ply 魔数）：{path}")
            vertex_count = 0
            for _ in range(200):
                line = handle.readline()
                if not line:
                    break
                text = line.decode("ascii", "replace").strip()
                if text.startswith("element vertex"):
                    parts = text.split()
                    if len(parts) >= 3 and parts[2].isdigit():
                        vertex_count = int(parts[2])
                if text == "end_header":
                    break
    except OSError as exc:
        raise WorkflowError(f"无法读取 fused.ply：{path}（{exc}）") from exc
    if vertex_count <= 0:
        raise WorkflowError(f"fused.ply 不包含任何顶点：{path}")
    return vertex_count


def list_capture_projects() -> list[str]:
    """Screenshot 的直接子目录中，含至少两张受支持图片的项目名。"""

    if not SCREENSHOT_ROOT.is_dir():
        return []
    names: list[str] = []
    try:
        with os.scandir(SCREENSHOT_ROOT) as iterator:
            for entry in iterator:
                if not entry.is_dir():
                    continue
                try:
                    count = sum(
                        1
                        for child in os.scandir(entry.path)
                        if child.is_file() and Path(child.name).suffix.lower() in IMAGE_EXTENSIONS
                    )
                except OSError:
                    continue
                if count >= 2:
                    names.append(entry.name)
    except OSError:
        return []
    names.sort(key=lambda item: (item.casefold(), item))
    return names


def list_view_projects() -> list[str]:
    """Map 的直接子目录中，含可读且非空 fused.ply 的项目名。"""

    if not MAP_ROOT.is_dir():
        return []
    names: list[str] = []
    try:
        with os.scandir(MAP_ROOT) as iterator:
            for entry in iterator:
                if not entry.is_dir():
                    continue
                ply = Path(entry.path) / FUSED_PLY_NAME
                try:
                    fused_ply_vertex_count(ply)
                except WorkflowError:
                    continue
                names.append(entry.name)
    except OSError:
        return []
    names.sort(key=lambda item: (item.casefold(), item))
    return names


def project_has_state(project_name: str) -> bool:
    return (map_dir(project_name) / STATE_FILE_NAME).is_file()


def project_resume_available(project_name: str) -> bool:
    """只有存在可读检查点且状态未完成的项目才提供可用的“继续重建”。"""

    if not project_has_state(project_name):
        return False
    try:
        state = load_state(map_dir(project_name))
    except StateError:
        return False
    return state["status"] != STATUS_COMPLETE


def project_state_summary(project_name: str) -> str:
    try:
        state = load_state(map_dir(project_name))
    except StateError:
        return "检查点无法读取"
    status = state["status"]
    text = {
        STATUS_READY: "待重建",
        STATUS_RUNNING: "运行中",
        STATUS_INTERRUPTED: "已中断",
        STATUS_FAILED: "失败",
        STATUS_COMPLETE: "已完成",
    }.get(status, status)
    return f"{text} · 已完成 {state['completed_stage']}/{len(STAGE_NAMES)} 阶段"


# ---------------------------------------------------------------------------
# 7. COLMAP 命令构造（设计文档第 7.2 节）
# ---------------------------------------------------------------------------


def colmap_log_flags() -> list[str]:
    directory = ROOT / "logs"
    try:
        directory.mkdir(exist_ok=True)
    except OSError as exc:
        raise WorkflowError(f"无法创建日志目录 {directory}：{exc}") from exc
    return ["--log_target", "stderr_and_file", "--log_path", str(directory), "--log_color", "0"]


def colmap_environment() -> dict:
    """按发行包 COLMAP.bat 的方式准备 PATH 与 QT_PLUGIN_PATH。"""

    env = os.environ.copy()
    env["PATH"] = str(COLMAP_EXE.parent) + os.pathsep + env.get("PATH", "")
    env["QT_PLUGIN_PATH"] = str(PLUGINS_DIR) + os.pathsep + env.get("QT_PLUGIN_PATH", "")
    return env


def build_colmap_commands(
    images_dir: Path,
    map_path: Path,
    options: ReconstructionOptions,
) -> list[tuple[str, list[str]]]:
    """按固定阶段顺序返回 (阶段名, 命令) 列表。"""

    exe = str(COLMAP_EXE)
    database = str(map_path / DATABASE_NAME)
    sparse = map_path / SPARSE_DIR_NAME
    dense = map_path / DENSE_DIR_NAME
    model = map_path / SPARSE_MODEL_RELPATH
    gpu_flag = "1" if options.use_gpu else "0"
    log_flags = colmap_log_flags()

    feature = [
        exe,
        "feature_extractor",
        "--database_path", database,
        "--image_path", str(images_dir),
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--ImageReader.single_camera", "1",
        "--FeatureExtraction.use_gpu", gpu_flag,
        "--FeatureExtraction.num_threads", str(options.threads),
        *log_flags,
    ]
    if options.camera_mask:
        feature.extend(["--ImageReader.camera_mask_path", options.camera_mask])

    matcher = [
        exe,
        "sequential_matcher",
        "--database_path", database,
        "--FeatureMatching.use_gpu", gpu_flag,
        "--FeatureMatching.num_threads", str(options.threads),
        "--SequentialMatching.overlap", "10",
        "--SequentialMatching.loop_detection", "1" if options.loop_detection else "0",
        "--SequentialMatching.loop_detection_period", str(options.loop_period),
        "--SequentialMatching.loop_detection_num_images", "100",
        "--SequentialMatching.loop_detection_min_index_distance", "30",
        "--SequentialMatching.loop_detection_num_nearest_neighbors", str(options.loop_neighbors),
        "--SequentialMatching.loop_detection_num_checks", "128",
        *log_flags,
    ]
    if options.loop_detection:
        matcher.extend(["--SequentialMatching.vocab_tree_path", str(VOCAB_TREE)])

    mapper = [
        exe,
        "mapper",
        "--database_path", database,
        "--image_path", str(images_dir),
        "--output_path", str(sparse),
        "--Mapper.multiple_models", "0",
        "--Mapper.num_threads", str(options.threads),
        "--Mapper.ba_use_gpu", "0",
        *log_flags,
    ]
    if options.fixed_camera:
        mapper.extend(["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"])

    undistort = [
        exe,
        "image_undistorter",
        "--image_path", str(images_dir),
        "--input_path", str(model),
        "--output_path", str(dense),
        "--output_type", "COLMAP",
        "--num_threads", str(options.threads),
        *log_flags,
    ]

    max_size, iterations = QUALITY_PRESETS.get(options.quality, QUALITY_PRESETS[DEFAULT_QUALITY])
    patch_match = [
        exe,
        "patch_match_stereo",
        "--workspace_path", str(dense),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", "0",
        "--PatchMatchStereo.max_image_size", str(max_size),
        "--PatchMatchStereo.geom_consistency", "1",
        "--PatchMatchStereo.cache_size", "8",
        "--PatchMatchStereo.num_threads", str(options.threads),
        "--PatchMatchStereo.num_iterations", str(iterations),
        *log_flags,
    ]

    fusion = [
        exe,
        "stereo_fusion",
        "--workspace_path", str(dense),
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_type", "PLY",
        "--output_path", str(map_path / FUSED_PLY_NAME),
        "--StereoFusion.cache_size", "8",
        "--StereoFusion.min_num_pixels", "3",
        "--StereoFusion.num_threads", str(options.threads),
        *log_flags,
    ]

    commands = [
        (STAGE_NAMES[0], feature),
        (STAGE_NAMES[1], matcher),
        (STAGE_NAMES[2], mapper),
    ]
    if options.dense_enabled:
        commands.extend(
            [
                (STAGE_NAMES[3], undistort),
                (STAGE_NAMES[4], patch_match),
                (STAGE_NAMES[5], fusion),
            ]
        )
    return commands


def ensure_stage_directories(map_path: Path, stage_index: int) -> None:
    """阶段开跑前创建 COLMAP 要求的输出目录。

    mapper 要求 output_path 已存在，否则报 "output_path is not a directory"。
    其它阶段的输出目录由 COLMAP 自己创建。
    """

    if stage_index == 2:
        (map_path / SPARSE_DIR_NAME).mkdir(parents=True, exist_ok=True)


def validate_stage_inputs(map_path: Path, stage_index: int) -> None:
    """阶段开跑前确认既有输入/输出状态，避免静默重跑或覆盖。"""

    dense = map_path / DENSE_DIR_NAME
    if stage_index == 1 and not (map_path / DATABASE_NAME).is_file():
        raise WorkflowError("图像匹配需要 database.db，但它不存在。请保留现有数据并人工核对。")
    if stage_index == 2:
        if not (map_path / DATABASE_NAME).is_file():
            raise WorkflowError("稀疏建图需要 database.db，但它不存在。请保留现有数据并人工核对。")
        model = map_path / SPARSE_MODEL_RELPATH
        if any((model / name).exists() for name in SPARSE_MODEL_FILES):
            raise WorkflowError(
                f"{model} 中已存在稀疏模型文件。为防止覆盖已完成的稀疏建图，本次不会重跑 mapper；"
                "请保留现有数据并人工核对。"
            )
    if stage_index == 4:
        for relative in ("sparse", "images", "stereo"):
            if not (dense / relative).is_dir():
                raise WorkflowError(f"稠密深度需要 dense/{relative}/，但它不存在。请先完成图像去畸变。")
    if stage_index == 5:
        depth_maps = dense / "stereo" / "depth_maps"
        if not depth_maps.is_dir():
            raise WorkflowError("点云融合需要 dense/stereo/depth_maps/，但它不存在。请先完成稠密深度。")


def line_progress(stage_name: str, line: str) -> float | None:
    patterns = (
        r"(?:Processed file|Processing image|Undistorting image)\s*\[\s*(\d+)\s*/\s*(\d+)\s*\]",
        r"Processing view\s+(\d+)\s*/\s*(\d+)",
        r"Processing file \[(\d+)/(\d+)\]",
    )
    for pattern in patterns:
        match = re.search(pattern, line)
        if match:
            current = int(match.group(1))
            total = int(match.group(2))
            if total > 0:
                return min(1.0, current / total)
    match = re.search(r"Registering image #?\d*.*?num_reg_frames=(\d+)", line)
    if match and stage_name == STAGE_NAMES[2]:
        return min(0.95, int(match.group(1)) / 200.0)
    return None


# ---------------------------------------------------------------------------
# 8. 界面
# ---------------------------------------------------------------------------


class PointCloudApp:
    """三页主窗口：视频截取、点云重建、点云查看（默认点云重建）。"""

    PAGE_CAPTURE = 0
    PAGE_RECONSTRUCTION = 1
    PAGE_VIEW = 2

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("COLMAP 点云项目")
        self.root.geometry("1000x820")
        self.root.minsize(860, 700)

        self.events: queue.Queue[tuple] = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.process_lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self.cancel_requested = False
        self.current_job = ""
        self.current_stage_index = -1
        self.current_stage_name = ""
        self.closing = False
        self.active_map_path: Path | None = None
        self.active_project_id = ""
        self.active_options: ReconstructionOptions | None = None

        # 截图页
        self.capture_name_var = tk.StringVar()
        self.video_var = tk.StringVar()
        self.capture_fps_var = tk.StringVar(value="10")
        self.capture_start_var = tk.StringVar(value="0")
        self.capture_end_var = tk.StringVar()
        self.capture_output_var = tk.StringVar()
        self.capture_status_var = tk.StringVar(value="填写项目名称并选择视频后开始截取")
        self.capture_progress_var = tk.DoubleVar(value=0.0)

        # 重建页
        self.project_var = tk.StringVar()
        self.workspace_hint_var = tk.StringVar(value="尚未选择截图项目")
        self.status_var = tk.StringVar(value="选择截图项目后开始重建")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.loop_var = tk.BooleanVar(value=False)
        self.loop_period_var = tk.StringVar(value="10")
        self.loop_neighbors_var = tk.StringVar(value="5")
        self.dense_var = tk.BooleanVar(value=True)
        self.quality_var = tk.StringVar(value=DEFAULT_QUALITY)
        self.gpu_var = tk.BooleanVar(value=True)
        self.fixed_camera_var = tk.BooleanVar(value=True)
        self.threads_var = tk.StringVar(value="8")
        default_mask = default_camera_mask_path()
        self.mask_var = tk.StringVar(value=default_mask)
        self.mask_enabled_var = tk.BooleanVar(value=bool(default_mask))

        # 查看页
        self.view_project_var = tk.StringVar()
        self.view_path_var = tk.StringVar(value="")
        self.view_status_var = tk.StringVar(value="选择包含 fused.ply 的项目")

        self._project_names: list[str] = []
        self._view_names: list[str] = []

        self._build_ui()
        self.refresh_projects()
        self.refresh_view_projects()
        self.root.after(100, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- 界面构建 ---------------------------------------------------------

    def _build_ui(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        outer = ttk.Frame(self.root, padding=(12, 10, 12, 10))
        outer.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)

        self.capture_page = ttk.Frame(self.notebook, padding=(10, 10, 10, 8))
        self.reconstruction_page = ttk.Frame(self.notebook, padding=(10, 10, 10, 8))
        self.view_page = ttk.Frame(self.notebook, padding=(10, 10, 10, 8))

        self.notebook.add(self.capture_page, text="视频截取")
        self.notebook.add(self.reconstruction_page, text="点云重建")
        self.notebook.add(self.view_page, text="点云查看")
        self.notebook.select(self.PAGE_RECONSTRUCTION)

        self._build_capture_page(self.capture_page)
        self._build_reconstruction_page(self.reconstruction_page)
        self._build_view_page(self.view_page)

    def _build_capture_page(self, page: ttk.Frame) -> None:
        page.columnconfigure(1, weight=1)
        page.rowconfigure(9, weight=1)

        ttk.Label(page, text="视频截取", font=("Microsoft YaHei UI", 15, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(page, text="项目名称").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=4)
        name_entry = ttk.Entry(page, textvariable=self.capture_name_var)
        name_entry.grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(page, text="必填；截图固定写入 Screenshot/<项目名>/").grid(
            row=1, column=2, sticky="w", padx=(8, 0), pady=4
        )

        ttk.Label(page, text="输入视频").grid(row=2, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Entry(page, textvariable=self.video_var).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(page, text="选择视频", command=self._browse_video).grid(row=2, column=2, sticky="e", padx=(8, 0), pady=4)

        ttk.Label(page, text="输出目录").grid(row=3, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(page, textvariable=self.capture_output_var, foreground="#4a4a4a").grid(
            row=3, column=1, columnspan=2, sticky="w", pady=4
        )

        settings = ttk.LabelFrame(page, text="截取设置", padding=(12, 9))
        settings.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 10))
        ttk.Label(settings, text="帧率（FPS）").grid(row=0, column=0, sticky="e")
        ttk.Spinbox(settings, from_=0.1, to=120, increment=0.1, width=9, textvariable=self.capture_fps_var).grid(
            row=0, column=1, padx=(8, 24), sticky="w"
        )
        ttk.Label(settings, text="开始时间（秒）").grid(row=0, column=2, sticky="e")
        ttk.Entry(settings, width=10, textvariable=self.capture_start_var).grid(row=0, column=3, padx=(8, 24), sticky="w")
        ttk.Label(settings, text="结束时间（秒，可选）").grid(row=0, column=4, sticky="e")
        ttk.Entry(settings, width=12, textvariable=self.capture_end_var).grid(row=0, column=5, padx=(8, 0), sticky="w")
        ttk.Label(
            settings,
            text="最多生成 1000 张 JPEG。输出目录已存在时不会覆盖或追加。",
            foreground="#4a4a4a",
        ).grid(row=1, column=0, columnspan=6, sticky="w", pady=(9, 0))

        actions = ttk.Frame(page)
        actions.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        self.capture_start_button = ttk.Button(actions, text="开始截取", command=self.start_capture)
        self.capture_start_button.pack(side="left")
        self.capture_cancel_button = ttk.Button(actions, text="中断截取", command=self.cancel_capture, state="disabled")
        self.capture_cancel_button.pack(side="left", padx=(8, 0))
        self.capture_open_button = ttk.Button(actions, text="打开截图目录", command=self.open_screenshot_dir, state="disabled")
        self.capture_open_button.pack(side="right")

        ttk.Label(page, textvariable=self.capture_status_var).grid(row=6, column=0, columnspan=3, sticky="w")
        ttk.Progressbar(page, variable=self.capture_progress_var, maximum=100, mode="determinate").grid(
            row=7, column=0, columnspan=3, sticky="ew", pady=(5, 8)
        )

        log_frame = ttk.LabelFrame(page, text="截取日志", padding=8)
        log_frame.grid(row=9, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.capture_log = scrolledtext.ScrolledText(
            log_frame, height=14, wrap="word", state="disabled", font=("Consolas", 9),
            background="#f7f8fa", foreground="#20242a",
        )
        self.capture_log.grid(row=0, column=0, sticky="nsew")

    def _build_reconstruction_page(self, page: ttk.Frame) -> None:
        page.columnconfigure(1, weight=1)
        page.rowconfigure(8, weight=1)

        ttk.Label(page, text="点云重建", font=("Microsoft YaHei UI", 15, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(page, text="截图项目").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=4)
        self.project_combo = ttk.Combobox(page, textvariable=self.project_var, state="readonly", values=())
        self.project_combo.grid(row=1, column=1, sticky="ew", pady=4)
        self.project_combo.bind("<<ComboboxSelected>>", self._on_project_selected)
        self.refresh_button = ttk.Button(page, text="刷新", command=self.refresh_projects)
        self.refresh_button.grid(row=1, column=2, sticky="e", padx=(8, 0), pady=4)

        ttk.Label(page, text="点云工作区").grid(row=2, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(page, textvariable=self.workspace_hint_var, foreground="#6a6a6a").grid(
            row=2, column=1, columnspan=2, sticky="w", pady=(0, 4)
        )

        settings = ttk.LabelFrame(page, text="重建设置（与检查点不一致时不能续接）", padding=(12, 9))
        settings.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 8))
        settings.columnconfigure(5, weight=1)

        ttk.Checkbutton(settings, text="回环检测", variable=self.loop_var).grid(row=0, column=0, sticky="w")
        ttk.Label(settings, text="检测间隔（帧）").grid(row=0, column=1, sticky="e", padx=(16, 6))
        ttk.Spinbox(settings, from_=1, to=100, width=7, textvariable=self.loop_period_var).grid(row=0, column=2, sticky="w")
        ttk.Label(settings, text="回环近邻数").grid(row=0, column=3, sticky="e", padx=(16, 6))
        ttk.Spinbox(settings, from_=1, to=20, width=7, textvariable=self.loop_neighbors_var).grid(row=0, column=4, sticky="w")

        ttk.Checkbutton(settings, text="生成稠密点云", variable=self.dense_var).grid(row=1, column=0, sticky="w", pady=(9, 0))
        ttk.Label(settings, text="稠密质量").grid(row=1, column=1, sticky="e", padx=(16, 6), pady=(9, 0))
        ttk.Combobox(
            settings, width=26, state="readonly", textvariable=self.quality_var, values=tuple(QUALITY_PRESETS)
        ).grid(row=1, column=2, columnspan=2, sticky="w", pady=(9, 0))

        ttk.Label(settings, text="CPU 线程").grid(row=2, column=1, sticky="e", padx=(16, 6), pady=(9, 0))
        ttk.Spinbox(settings, from_=1, to=128, width=7, textvariable=self.threads_var).grid(row=2, column=2, sticky="w", pady=(9, 0))
        ttk.Checkbutton(settings, text="使用 GPU", variable=self.gpu_var).grid(row=2, column=3, sticky="w", padx=(16, 0), pady=(9, 0))
        ttk.Checkbutton(settings, text="固定相机焦距和畸变", variable=self.fixed_camera_var).grid(
            row=2, column=4, columnspan=2, sticky="w", pady=(9, 0)
        )

        ttk.Checkbutton(settings, text="启用相机遮罩", variable=self.mask_enabled_var).grid(row=3, column=0, sticky="w", pady=(9, 0))
        ttk.Entry(settings, textvariable=self.mask_var).grid(row=3, column=1, columnspan=4, sticky="ew", pady=(9, 0), padx=(0, 8))
        ttk.Button(settings, text="选择遮罩", command=self._browse_mask).grid(row=3, column=5, sticky="e", pady=(9, 0))

        actions = ttk.Frame(page)
        actions.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        self.start_button = ttk.Button(actions, text="开始重建", command=self.start_reconstruction)
        self.start_button.pack(side="left")
        self.resume_button = ttk.Button(actions, text="继续重建", command=self.resume_reconstruction, state="disabled")
        self.resume_button.pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(actions, text="中断并保留", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.open_map_button = ttk.Button(actions, text="打开工作区", command=self.open_map_dir, state="disabled")
        self.open_map_button.pack(side="right")

        ttk.Label(page, textvariable=self.status_var).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Progressbar(page, variable=self.progress_var, maximum=100, mode="determinate").grid(
            row=6, column=0, columnspan=3, sticky="ew", pady=(5, 8)
        )

        log_frame = ttk.LabelFrame(page, text="运行日志", padding=8)
        log_frame.grid(row=8, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log = scrolledtext.ScrolledText(
            log_frame, height=16, wrap="word", state="disabled", font=("Consolas", 9),
            background="#f7f8fa", foreground="#20242a",
        )
        self.log.grid(row=0, column=0, sticky="nsew")

    def _build_view_page(self, page: ttk.Frame) -> None:
        page.columnconfigure(1, weight=1)
        page.rowconfigure(5, weight=1)

        ttk.Label(page, text="点云查看", font=("Microsoft YaHei UI", 15, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10)
        )
        ttk.Label(page, text="稠密点云项目").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=4)
        self.view_combo = ttk.Combobox(page, textvariable=self.view_project_var, state="readonly", values=())
        self.view_combo.grid(row=1, column=1, sticky="ew", pady=4)
        self.view_combo.bind("<<ComboboxSelected>>", self._on_view_project_selected)

        actions = ttk.Frame(page)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 6))
        self.open_dense_button = ttk.Button(actions, text="打开稠密点云", command=self.open_dense_cloud)
        self.open_dense_button.pack(side="left")
        self.view_combo.configure(postcommand=self.refresh_view_projects)

        ttk.Label(page, textvariable=self.view_status_var).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(page, text="fused.ply 路径").grid(row=4, column=0, sticky="nw", padx=(0, 12), pady=(6, 0))
        ttk.Label(page, textvariable=self.view_path_var, foreground="#4a4a4a", wraplength=760, justify="left").grid(
            row=4, column=1, sticky="w", pady=(6, 0)
        )

    # -- 通用工具 ---------------------------------------------------------

    def _append_log(self, widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", text + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def _browse_video(self) -> None:
        from tkinter import filedialog

        selected = filedialog.askopenfilename(
            title="选择输入视频",
            filetypes=(("视频文件", "*.avi *.m4v *.mkv *.mov *.mp4 *.mts *.webm"), ("所有文件", "*.*")),
        )
        if selected:
            self.video_var.set(selected)
            self._update_capture_output()

    def _browse_mask(self) -> None:
        from tkinter import filedialog

        selected = filedialog.askopenfilename(
            title="选择相机遮罩",
            filetypes=(("图像文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")),
        )
        if selected:
            self.mask_var.set(selected)
            self.mask_enabled_var.set(True)

    def _update_capture_output(self) -> None:
        name = normalize_project_name(self.capture_name_var.get())
        if not name:
            self.capture_output_var.set("Screenshot/<项目名称>/（填写项目名称后确定）")
            return
        try:
            valid = validate_project_name(name)
        except ValueError as exc:
            self.capture_output_var.set(f"项目名称无效：{exc}")
            return
        self.capture_output_var.set(f"Screenshot/{valid}/")

    # -- 项目列表 ---------------------------------------------------------

    def refresh_projects(self) -> tuple[bool, str]:
        try:
            names = list_capture_projects()
        except WorkflowError as exc:
            messagebox.showerror("无法读取截图项目", str(exc), parent=self.root)
            return False, ""
        current = self.project_var.get()
        self._project_names = names
        self.project_combo.configure(values=names)
        if current in names:
            self.project_var.set(current)
        elif names:
            self.project_var.set(names[0])
        else:
            self.project_var.set("")
        self._on_project_selected()
        self.append_hint = names
        return True, self.project_var.get()

    def _on_project_selected(self, _event=None) -> None:
        name = normalize_project_name(self.project_var.get())
        if not name:
            self.workspace_hint_var.set("Screenshot 下没有含至少两张图片的项目")
            self.resume_button.configure(state="disabled")
            self.open_map_button.configure(state="disabled")
            return
        target_map = map_dir(name)
        created = False
        if not target_map.exists():
            try:
                target_map.mkdir(parents=True, exist_ok=False)
                created = True
            except OSError as exc:
                self.workspace_hint_var.set(f"无法创建点云工作区：{exc}")
                messagebox.showerror("无法创建点云工作区", f"无法创建 {target_map}：{exc}", parent=self.root)
                return
        if created:
            self.workspace_hint_var.set(f"已为项目创建点云工作区：Map/{name}")
        else:
            self.workspace_hint_var.set(f"使用已有点云工作区：Map/{name}")
        self.open_map_button.configure(state="normal")
        self._update_resume_button()

    def _update_resume_button(self) -> None:
        name = normalize_project_name(self.project_var.get())
        busy = self.worker is not None and self.worker.is_alive()
        if busy or not name:
            self.resume_button.configure(state="disabled")
            return
        self.resume_button.configure(state="normal" if project_resume_available(name) else "disabled")

    def refresh_view_projects(self) -> None:
        try:
            names = list_view_projects()
        except WorkflowError as exc:
            messagebox.showerror("无法读取点云项目", str(exc), parent=self.root)
            return
        current = self.view_project_var.get()
        self._view_names = names
        self.view_combo.configure(values=names)
        if current in names:
            self.view_project_var.set(current)
        elif names:
            self.view_project_var.set(names[0])
        else:
            self.view_project_var.set("")
        self._on_view_project_selected()

    def _on_view_project_selected(self, _event=None) -> None:
        name = normalize_project_name(self.view_project_var.get())
        if not name:
            self.view_path_var.set("")
            self.view_status_var.set("Map 下没有包含可读且非空 fused.ply 的项目")
            return
        ply = map_dir(name) / FUSED_PLY_NAME
        try:
            count = fused_ply_vertex_count(ply)
        except WorkflowError as exc:
            self.view_path_var.set(str(ply))
            self.view_status_var.set(str(exc))
            return
        self.view_path_var.set(str(ply))
        self.view_status_var.set(f"已就绪：{count:,} 个顶点")

    def open_dense_cloud(self) -> None:
        name = normalize_project_name(self.view_project_var.get())
        if not name:
            messagebox.showerror("无法打开", "请先选择一个包含 fused.ply 的项目。", parent=self.root)
            return
        ply = map_dir(name) / FUSED_PLY_NAME
        try:
            count = fused_ply_vertex_count(ply)
        except WorkflowError as exc:
            messagebox.showerror("无法打开", str(exc), parent=self.root)
            return
        try:
            subprocess.Popen([sys.executable, "-B", str(ROOT / "cloud_viewer.py"), str(ply)],
                             creationflags=CREATE_NO_WINDOW)
        except OSError as exc:
            messagebox.showerror("无法打开查看器", str(exc), parent=self.root)

    # -- 截图流程 ---------------------------------------------------------

    def start_capture(self) -> None:
        if not self._ensure_single_job():
            return
        try:
            name, video, output, fps, start, end = self._validate_capture()
        except ValueError as exc:
            messagebox.showerror("无法开始截取", str(exc), parent=self.root)
            return

        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            messagebox.showerror("无法开始截取", f"输出目录已存在：{output}", parent=self.root)
            return
        except OSError as exc:
            messagebox.showerror("无法开始截取", f"无法创建输出目录 {output}：{exc}", parent=self.root)
            return

        self.current_job = "capture"
        self.cancel_requested = False
        self.capture_progress_var.set(0)
        self.capture_log.configure(state="normal")
        self.capture_log.delete("1.0", "end")
        self.capture_log.configure(state="disabled")
        self._set_capture_busy(True)
        self.capture_status_var.set(f"正在截取：Screenshot/{name}/")

        self.worker = threading.Thread(
            target=self._run_capture,
            args=(name, video, output, fps, start, end),
            daemon=True,
        )
        self.worker.start()

    def _validate_capture(self) -> tuple[str, Path, Path, float, float, float | None]:
        name = validate_project_name(self.capture_name_var.get())
        video = Path(self.video_var.get().strip())
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("请选择有效的视频文件（.mp4/.mov/.mkv/.avi 等）。")
        output = SCREENSHOT_ROOT / name
        existing = existing_child_insensitive(SCREENSHOT_ROOT, name)
        if existing is not None:
            raise ValueError(
                f"Screenshot 下已存在同名项目目录：{existing.name}。"
                "本程序不提供追加截图，也不会覆盖或混入旧图，请换一个项目名称。"
            )
        try:
            fps = float(self.capture_fps_var.get())
            begin = float(self.capture_start_var.get())
            end_text = self.capture_end_var.get().strip()
            end = float(end_text) if end_text else None
        except ValueError as exc:
            raise ValueError("帧率、开始时间和结束时间必须是数字。") from exc
        if not all(math.isfinite(v) for v in (fps, begin, end if end is not None else begin)):
            raise ValueError("请输入有限的帧率和时间。")
        if fps <= 0:
            raise ValueError("帧率必须大于 0。")
        if begin < 0:
            raise ValueError("开始时间不能为负。")
        if end is not None and end <= begin:
            raise ValueError("结束时间必须晚于开始时间。")
        if not FRAME_SCRIPT.is_file():
            raise ValueError(f"找不到抽帧脚本：{FRAME_SCRIPT}")
        return name, video, output, fps, begin, end

    def _run_capture(self, name, video, output, fps, begin, end) -> None:
        try:
            command = video_input(video, begin, end)
            detected = 0

            def on_probe(line):
                nonlocal detected
                match = RE_FRAME_PROGRESS.match(line)
                if match:
                    detected = int(match[1])
                elif "=" not in line:
                    self.events.put(("capture_log", line))

            self._run_streaming(frame_probe_command(command, fps), on_probe)
            self._run_streaming(frame_render_command(command, output, fps, detected), self._on_capture_line)
            images = scan_project_images(output)
            if not images:
                raise WorkflowError("抽帧完成但输出目录里没有受支持的图片。")
            entries = []
            for image in images:
                self._check_cancelled()
                entries.append(image_entry(image, output))
            self._check_cancelled()
            project_id = str(uuid.uuid4())
            write_manifest(output, project_id, name, entries, with_timestamps=False)
            self.events.put(("capture_complete", name, str(output), len(entries)))
        except InterruptedError as exc:
            leftovers = len(scan_project_images(output)) if output.is_dir() else 0
            self.events.put(("capture_cancelled", str(exc), str(output), leftovers))
        except Exception as exc:  # noqa: BLE001 - 统一回报给界面
            leftovers = len(scan_project_images(output)) if output.is_dir() else 0
            self.events.put(("capture_error", str(exc), str(output), leftovers))
        finally:
            self.process = None
            if self.current_job == "capture":
                self.current_job = ""

    def _on_capture_line(self, line: str) -> None:
        self.events.put(("capture_log", line))
        match = RE_FRAME_PROGRESS.match(line)
        if match:
            frames = int(match.group(1))
            self.events.put(("capture_progress", min(99.0, frames / 10.0), f"已生成 {frames} 张"))

    def cancel_capture(self) -> None:
        self.cancel()

    def open_screenshot_dir(self) -> None:
        name = normalize_project_name(self.capture_name_var.get())
        target = screenshot_dir(name) if name else SCREENSHOT_ROOT
        self._open_directory(target)

    def _open_directory(self, path: Path) -> None:
        if not path.is_dir():
            messagebox.showerror("无法打开目录", f"目录不存在：{path}", parent=self.root)
            return
        try:
            os.startfile(str(path))  # noqa: S606 - Windows 资源管理器
        except OSError as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self.root)

    # -- 重建流程 ---------------------------------------------------------

    def _ensure_single_job(self) -> bool:
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("已有任务在运行", "当前有任务在运行，请等待结束或先中断它。", parent=self.root)
            return False
        return True

    def _collect_options(self) -> ReconstructionOptions:
        try:
            threads = int(self.threads_var.get())
            period = int(self.loop_period_var.get())
            neighbors = int(self.loop_neighbors_var.get())
        except ValueError as exc:
            raise ValueError("CPU 线程、回环间隔和近邻数必须为整数。") from exc
        if threads < 1 or period < 1 or neighbors < 1:
            raise ValueError("CPU 线程、回环间隔和近邻数必须大于 0。")
        if self.quality_var.get() not in QUALITY_PRESETS:
            raise ValueError("请选择有效的稠密质量。")
        mask = self.mask_var.get().strip() if self.mask_enabled_var.get() else ""
        if mask and not Path(mask).is_file():
            raise ValueError(f"相机遮罩文件不存在：{mask}")
        if self.loop_var.get() and not VOCAB_TREE.is_file():
            raise ValueError(
                "启用回环检测需要词袋树文件：\n"
                f"{VOCAB_TREE}\n"
                "请把它放到 models 目录，或关闭“回环检测”。"
            )
        if not self.dense_var.get() and self.gpu_var.get() is False:
            pass
        return ReconstructionOptions(
            dense_enabled=bool(self.dense_var.get()),
            quality=self.quality_var.get(),
            use_gpu=bool(self.gpu_var.get()),
            threads=threads,
            loop_detection=bool(self.loop_var.get()),
            loop_period=period,
            loop_neighbors=neighbors,
            fixed_camera=bool(self.fixed_camera_var.get()),
            camera_mask=mask,
        )

    def start_reconstruction(self) -> None:
        if not self._ensure_single_job():
            return
        name = normalize_project_name(self.project_var.get())
        if not name:
            messagebox.showerror("无法开始重建", "请先选择一个截图项目。", parent=self.root)
            return
        try:
            options = self._collect_options()
            plan = prepare_new_project(name, options)
            write_manifest(plan.map_path, plan.project_id, plan.project_name, compute_image_entries(plan.images_dir), with_timestamps=True)
            write_state(
                plan.map_path,
                build_state(plan.project_id, STATUS_READY, 0, "", options.as_dict()),
            )
        except (WorkflowError, ValueError) as exc:
            messagebox.showerror("无法开始重建", str(exc), parent=self.root)
            self.status_var.set("校验未通过，未开始重建")
            return

        self._launch_reconstruction(plan)

    def resume_reconstruction(self) -> None:
        if not self._ensure_single_job():
            return
        name = normalize_project_name(self.project_var.get())
        if not name:
            messagebox.showerror("无法继续重建", "请先选择一个截图项目。", parent=self.root)
            return
        try:
            options = self._collect_options()
            plan = prepare_resume_project(name, options)
        except (WorkflowError, ValueError) as exc:
            messagebox.showerror("无法继续重建", str(exc), parent=self.root)
            self.status_var.set("校验未通过，未继续重建")
            return

        self._launch_reconstruction(plan)

    def _launch_reconstruction(self, plan: ReconstructionPlan) -> None:
        self.current_job = "reconstruction"
        self.cancel_requested = False
        self.active_map_path = plan.map_path
        self.active_project_id = plan.project_id
        self.active_options = plan.options
        self.completed_stages = plan.start_stage
        self.current_stage_index = plan.start_stage
        self.current_stage_name = STAGE_NAMES[plan.start_stage] if plan.start_stage < len(STAGE_NAMES) else ""
        self.progress_var.set(0)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._set_reconstruction_busy(True)
        prefix = "继续重建" if plan.mode == "resume" else "开始重建"
        if plan.mode == "resume" and plan.start_stage == 0:
            self.status_var.set(f"{prefix}：{plan.project_name}，正在检查已完成的图像特征")
        else:
            self.status_var.set(f"{prefix}：{plan.project_name}，从第 {plan.start_stage + 1} 个阶段开始")

        self.worker = threading.Thread(target=self._run_reconstruction, args=(plan,), daemon=True)
        self.worker.start()

    def _run_reconstruction(self, plan: ReconstructionPlan) -> None:
        state_path_map = plan.map_path
        image_list_path: Path | None = None
        try:
            stages = build_colmap_commands(plan.images_dir, plan.map_path, plan.options)
            start_stage = plan.start_stage
            if plan.mode == "resume" and start_stage == 0:
                pending_names, reset_database = pending_feature_images(plan.map_path, plan.images_dir)
                if reset_database:
                    self.events.put(("log", "特征数据库为空或未初始化，正在重建数据库。"))
                    reset_partial_feature_database(plan.map_path)

                total_images = len(scan_project_images(plan.images_dir))
                completed_images = total_images - len(pending_names)
                if pending_names and completed_images:
                    saved_options = ReconstructionOptions.from_dict(plan.state.get("options", {}))
                    changed = []
                    if plan.options.camera_mask != saved_options.camera_mask:
                        changed.append("相机遮罩")
                    if plan.options.use_gpu != saved_options.use_gpu:
                        changed.append("GPU 特征提取")
                    if changed:
                        raise WorkflowError(
                            "首阶段已有部分图像特征，续接时必须保持原特征设置：" + "、".join(changed)
                        )
                if not pending_names:
                    start_stage = 1
                    self.events.put(("log", "第一阶段的全部图像特征已写入数据库，跳过特征提取。"))
                elif completed_images:
                    image_list_path = plan.map_path / f".feature-extraction-{uuid.uuid4().hex}.txt"
                    with image_list_path.open("w", encoding="utf-8", newline="\n") as handle:
                        handle.write("\n".join(pending_names) + "\n")
                    stages[0][1].extend(["--image_list_path", str(image_list_path)])
                    self.events.put(
                        ("log", f"已完成 {completed_images}/{total_images} 张特征，只继续处理剩余 {len(pending_names)} 张。")
                    )
                else:
                    self.events.put(("log", f"数据库中没有完整图像特征，将处理全部 {total_images} 张图像。"))

            self.completed_stages = start_stage
            self.current_stage_index = start_stage
            self.current_stage_name = STAGE_NAMES[start_stage] if start_stage < len(STAGE_NAMES) else ""
            total_weight = sum(STAGE_WEIGHTS[: len(stages)]) or 1
            completed_weight = sum(STAGE_WEIGHTS[: min(start_stage, len(stages))])
            self.events.put(("log", f"项目：{plan.project_name}（project_id={plan.project_id}）"))
            self.events.put(("log", f"截图目录：{plan.images_dir}"))
            self.events.put(("log", f"点云工作区：{plan.map_path}"))
            self.events.put(("log", f"COLMAP：{COLMAP_EXE}"))
            if plan.mode == "resume":
                self.events.put(("log", f"从检查点继续：跳过前 {start_stage} 个已完成阶段。"))

            write_state(
                state_path_map,
                build_state(plan.project_id, STATUS_RUNNING, start_stage, self.current_stage_name, plan.options.as_dict()),
            )

            for index, (stage_name, command) in enumerate(stages):
                if index < start_stage:
                    self.events.put(("log", f"跳过已完成阶段：{stage_name}"))
                    continue
                if self.cancel_requested:
                    raise InterruptedError("用户取消了重建。")
                ensure_stage_directories(plan.map_path, index)
                validate_stage_inputs(plan.map_path, index)
                self.current_stage_index = index
                self.current_stage_name = stage_name
                self.events.put(("stage", index, stage_name))
                self.events.put(("log", f"\n=== 阶段 {index + 1}/{len(stages)}：{stage_name} ==="))
                self._run_streaming(
                    command,
                    lambda line, stage=stage_name, base=completed_weight, weight=STAGE_WEIGHTS[index]: self._on_colmap_line(
                        line, stage, base, weight, total_weight
                    ),
                )
                self.completed_stages = index + 1
                completed_weight += STAGE_WEIGHTS[index]
                write_state(
                    state_path_map,
                    build_state(plan.project_id, STATUS_RUNNING, index + 1, stage_name, plan.options.as_dict()),
                )
                self.events.put(("progress", 100.0 * completed_weight / total_weight, f"已完成 {stage_name}"))

            if plan.options.dense_enabled and not (plan.map_path / FUSED_PLY_NAME).is_file():
                raise WorkflowError("COLMAP 未生成 fused.ply，稠密重建结果不完整。")

            write_state(
                state_path_map,
                build_state(plan.project_id, STATUS_COMPLETE, len(stages), "", plan.options.as_dict()),
            )
            self.events.put(("complete", str(plan.map_path), plan.options.dense_enabled))
        except InterruptedError as exc:
            self._write_terminal_state(plan, STATUS_INTERRUPTED)
            self.events.put(("cancelled", str(exc)))
        except Exception as exc:  # noqa: BLE001 - 统一回报给界面
            self._write_terminal_state(plan, STATUS_FAILED)
            self.events.put(("error", str(exc)))
        finally:
            if image_list_path is not None:
                try:
                    image_list_path.unlink(missing_ok=True)
                except OSError:
                    self.events.put(("log", f"无法清理临时图像列表：{image_list_path}"))
            self.process = None
            self.current_stage_index = -1
            self.current_stage_name = ""
            if self.current_job == "reconstruction":
                self.current_job = ""

    def _write_terminal_state(self, plan: ReconstructionPlan, status: str) -> None:
        try:
            write_state(
                plan.map_path,
                build_state(
                    plan.project_id,
                    status,
                    self.completed_stages,
                    self.current_stage_name,
                    plan.options.as_dict(),
                ),
            )
        except WorkflowError:
            pass

    def _on_colmap_line(self, line: str, stage: str, base: int, weight: int, total: int) -> None:
        self.events.put(("log", line))
        fraction = line_progress(stage, line)
        if fraction is not None:
            progress = 100.0 * (base + weight * fraction) / total
            self.events.put(("progress", progress, f"{stage} {progress:.1f}%"))

    def _check_cancelled(self):
        if self.cancel_requested:
            raise InterruptedError("用户中断了当前任务。")

    def _run_streaming(self, command: list[str], on_line) -> None:
        self.events.put(("log", "$ " + subprocess.list2cmdline(command)))
        self._check_cancelled()
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                bufsize=1, creationflags=CREATE_NO_WINDOW, env=colmap_environment(),
            )
        except OSError as exc:
            raise WorkflowError(f"无法启动进程 {command[0]}：{exc}") from exc

        # Popen 在工作线程执行；即使点击发生在启动途中，拿到句柄后也立即停止。
        try:
            with self.process_lock:
                self.process = process
                if self.cancel_requested:
                    process.terminate()
            with process.stdout:
                for raw in process.stdout:
                    if not self.cancel_requested and raw.rstrip():
                        on_line(raw.rstrip())
        finally:
            if process.poll() is None and sys.exc_info()[0] is not None:
                process.terminate()
            code = process.wait()
            with self.process_lock:
                self.process = None
        self._check_cancelled()
        if code != 0:
            raise WorkflowError(f"命令执行失败，退出代码 {code}：{Path(command[0]).name}")

    def cancel(self) -> None:
        if not self.current_job:
            return
        with self.process_lock:
            self.cancel_requested = True
            process = self.process
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except OSError as exc:
                    if process.poll() is None:
                        messagebox.showerror("无法停止进程", str(exc), parent=self.root)
                        return
        if self.current_job == "capture":
            self.capture_status_var.set("正在停止视频截取")
        else:
            self.status_var.set("正在停止当前 COLMAP 阶段（保留已完成文件）")

    def open_map_dir(self) -> None:
        name = normalize_project_name(self.project_var.get())
        if name:
            self._open_directory(map_dir(name))

    # -- 事件循环 ---------------------------------------------------------

    def _poll_events(self) -> None:
        try:
            for _ in range(100):
                event = self.events.get_nowait()
                kind = event[0]
                if self.cancel_requested and kind in ("stage", "progress", "capture_progress"):
                    continue
                if kind == "log":
                    self._append_log(self.log, event[1])
                elif kind == "capture_log":
                    self._append_log(self.capture_log, event[1])
                elif kind == "stage":
                    self.status_var.set(f"正在执行：{event[2]}")
                elif kind == "progress":
                    self.progress_var.set(event[1])
                    self.status_var.set(event[2])
                elif kind == "capture_progress":
                    self.capture_progress_var.set(event[1])
                    self.capture_status_var.set(event[2])
                elif kind == "complete":
                    self.progress_var.set(100)
                    self.status_var.set("重建完成，已生成 fused.ply" if event[2] else "稀疏重建完成（未生成稠密点云）")
                    self._set_reconstruction_busy(False)
                    self.refresh_view_projects()
                    messagebox.showinfo("重建完成", f"结果已保存到\n{event[1]}", parent=self.root)
                elif kind == "cancelled":
                    self.status_var.set("重建已中断，已完成阶段和文件均保留")
                    self._set_reconstruction_busy(False)
                    messagebox.showinfo("已中断", event[1], parent=self.root)
                elif kind == "error":
                    self.status_var.set("重建失败，工作区已保留")
                    self._set_reconstruction_busy(False)
                    messagebox.showerror("重建失败", event[1], parent=self.root)
                elif kind == "capture_complete":
                    self.capture_progress_var.set(100)
                    self.capture_status_var.set(f"截取完成，共 {event[3]} 张图片；已写入 project.json")
                    self._set_capture_busy(False)
                    self.refresh_projects()
                    messagebox.showinfo(
                        "截取完成",
                        f"已生成 {event[3]} 张 JPEG 图片\n保存到：\n{event[2]}\n\n已写入 project.json 并刷新截图项目列表。",
                        parent=self.root,
                    )
                elif kind == "capture_cancelled":
                    self.capture_status_var.set(f"截取已中断，已保留 {event[3]} 张图片（未写清单）")
                    self._set_capture_busy(False)
                    messagebox.showinfo("已中断", event[1], parent=self.root)
                elif kind == "capture_error":
                    self.capture_status_var.set("视频截取失败")
                    self._set_capture_busy(False)
                    detail = event[1]
                    if event[3]:
                        detail += f"\n\n已保留 {event[3]} 张已生成的图片：\n{event[2]}"
                    messagebox.showerror("视频截取失败", detail, parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _set_capture_busy(self, busy: bool) -> None:
        self.capture_start_button.configure(state="disabled" if busy else "normal")
        self.capture_cancel_button.configure(state="normal" if busy else "disabled")
        self.capture_open_button.configure(state="disabled" if busy else "normal")

    def _set_reconstruction_busy(self, busy: bool) -> None:
        self.start_button.configure(state="disabled" if busy else "normal")
        self.cancel_button.configure(state="normal" if busy else "disabled")
        if busy:
            self.resume_button.configure(state="disabled")
        else:
            self._update_resume_button()

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno("退出", "后台任务正在运行。中断任务并退出吗？", parent=self.root):
                return
            self.closing = True
            self.cancel()
            self.root.after(100, self._close_when_idle)
            return
        self.root.destroy()

    def _close_when_idle(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.root.after(100, self._close_when_idle)
        else:
            self.root.destroy()


# ---------------------------------------------------------------------------
# 9. 启动检查与入口（设计文档第 3 节）
# ---------------------------------------------------------------------------


def startup_error_message() -> str:
    return (
        "找不到 COLMAP 可执行文件：\n\n"
        f"{COLMAP_EXE}\n\n"
        "本程序只使用项目根目录 bin\\colmap.exe 这一个 COLMAP，不会回退到系统 PATH、"
        "Conda 环境或其他未知版本。\n\n"
        "请从 COLMAP 官方 Releases 页面下载 Windows 发行包：\n"
        f"{COLMAP_RELEASES_URL}\n\n"
        "解压后把发行包中的 bin 和 plugins 两个文件夹完整放到项目根目录：\n"
        f"{ROOT}\n"
        "最终应存在：\n"
        f"{COLMAP_EXE}\n"
        f"{PLUGINS_DIR}\n\n"
        "程序不会自动下载、覆盖或更新 COLMAP。"
    )


def show_startup_error(message: str, title: str = "无法启动：缺少 COLMAP") -> None:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(title, message, parent=root)
    root.destroy()


def main() -> int:
    if not COLMAP_EXE.is_file():
        show_startup_error(startup_error_message())
        return 2
    try:
        ensure_application_directories()
    except WorkflowError as exc:
        show_startup_error(str(exc), title="无法创建程序目录")
        return 3
    root = tk.Tk()
    PointCloudApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
