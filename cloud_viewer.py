"""只读查看 COLMAP 融合点云，保留相机图像的右、下、前方向。"""
import math
import struct
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

TYPES = dict(char="b", uchar="B", short="h", ushort="H", int="i", uint="I",
             float="f", double="d", int8="b", uint8="B", int16="h", uint16="H",
             int32="i", uint32="I", float32="f", float64="d")
MAX_POINTS = 60000


def read_cloud(path):
    """COLMAP 将顶点列在首个元素。较大的文件按索引均匀抽样。"""
    with path.open("rb") as stream:
        if stream.readline(16).strip() != b"ply":
            raise ValueError("缺少 PLY 文件头")
        count = None
        fmt = None
        element = ""
        names, types = [], []
        for _ in range(256):
            fields = stream.readline(4096).decode("ascii").split()
            if fields == ["end_header"]:
                break
            if fields[:1] == ["format"] and len(fields) == 3:
                fmt = fields[1]
            if fields[:1] == ["element"] and len(fields) == 3:
                element = fields[1]
                if count is None and element != "vertex":
                    raise ValueError("需要以顶点为首个元素的 PLY")
                if element == "vertex":
                    count = int(fields[2])
            if fields[:1] == ["property"] and element == "vertex":
                if len(fields) != 3 or fields[1] not in TYPES:
                    raise ValueError("不支持的 PLY 顶点属性")
                names.append(fields[2])
                types.append(TYPES[fields[1]])
        else:
            raise ValueError("PLY 文件头不完整")
        if not count or count < 0 or not all(k in names for k in ("x", "y", "z")):
            raise ValueError("缺少顶点或 XYZ 坐标")
        xyz = [names.index(k) for k in ("x", "y", "z")]
        rgb = [names.index(k) for k in ("red", "green", "blue") if k in names]
        step = (count + MAX_POINTS - 1) // MAX_POINTS
        if fmt == "ascii":
            def rows():
                for index in range(count):
                    line = stream.readline()
                    if not line:
                        raise ValueError("顶点数据提前结束")
                    if index % step == 0:
                        yield tuple(map(float, line.split()))
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            record = struct.Struct(("<" if fmt == "binary_little_endian" else ">") + "".join(types))
            offset = stream.tell()
            if path.stat().st_size - offset < count * record.size:
                raise ValueError("二进制顶点数据不完整")
            def rows():
                for start in range(0, count, 8192):
                    n = min(8192, count - start)
                    block = stream.read(n * record.size)
                    for i in range((-start) % step, n, step):
                        yield record.unpack_from(block, i * record.size)
        else:
            raise ValueError("无法识别 PLY 编码")
        points = []
        for row in rows():
            if len(row) != len(names):
                raise ValueError("顶点属性数量不正确")
            x, y, z = (row[i] for i in xyz)
            if all(map(math.isfinite, (x, y, z))):
                color = bytes(max(0, min(255, int(row[i]))) for i in rgb) if len(rgb) == 3 else b"\xd8\xe4\xef"
                points.append((x, y, z, color))
        if not points:
            raise ValueError("点云没有有效坐标")
        return count, points


def camera_axes(project):
    for model in (project / "dense/sparse", project / "sparse/0"):
        try:
            with (model / "images.bin").open("rb") as stream:
                if struct.unpack("<Q", stream.read(8))[0] == 0:
                    continue
                _, w, x, y, z = struct.unpack("<i4d", stream.read(36))
            norm = math.hypot(w, x, y, z)
            if not math.isfinite(norm) or norm < 1e-8:
                continue
            w, x, y, z = (v / norm for v in (w, x, y, z))
            # images.bin 保存 world-to-camera。三行分别是屏幕右、下和向前。
            return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                    (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                    (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))), "重建相机方向"
        except (OSError, struct.error):
            continue
    return ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "世界坐标视角（+Z 朝上，+X 朝右）"


def camera_points(points, axes):
    bounds = [(min(p[i] for p in points), max(p[i] for p in points)) for i in range(3)]
    cx, cy, cz = ((lo + hi) / 2 for lo, hi in bounds)
    result = []
    for x, y, z, color in points:
        x, y, z = x - cx, y - cy, z - cz
        coordinates = tuple(a*x + b*y + c*z for a, b, c in axes)
        result.append((*coordinates, color))
    return result


class Viewer:
    def __init__(self, root, path):
        count, points = read_cloud(path)
        axes, orientation = camera_axes(path.parent)
        self.points = camera_points(points, axes)
        self.radius = max(math.hypot(x, y, z) for x, y, z, _ in self.points) or 1
        root.title(f"{path.parent.name} · 稠密点云")
        root.geometry("900x650")
        ttk.Label(root, text=f"{orientation}   ·   显示 {len(points):,} / {count:,} 点   ·   拖动旋转，滚轮缩放，双击复位").pack(pady=6)
        self.canvas = tk.Canvas(root, background="#121820", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.item = self.canvas.create_image(0, 0, anchor="nw")
        self.pending = False
        self.reset()
        self.canvas.bind("<Configure>", self.schedule)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Double-Button-1>", self.reset)

    def reset(self, event=None):
        self.yaw = self.pitch = 0.
        self.zoom = 1.
        self.schedule()

    def press(self, event):
        self.last = event.x, event.y

    def drag(self, event):
        self.yaw += (event.x - self.last[0]) * .008
        self.pitch -= (event.y - self.last[1]) * .008
        self.press(event)
        self.schedule()

    def wheel(self, event):
        self.zoom = max(.1, min(30, self.zoom * (1.2 if event.delta > 0 else 1/1.2)))
        self.schedule()

    def schedule(self, event=None):
        if not self.pending:
            self.pending = True
            self.canvas.after_idle(self.draw)

    def draw(self):
        self.pending = False
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        scale = .47 * min(width, height) * self.zoom / self.radius
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        pixels = bytearray(b"\x12\x18\x20") * (width * height)
        depth = {}
        for x, y, z, color in self.points:
            side = cy*x + sy*z
            forward = cy*z - sy*x
            down = cp*y - sp*forward
            distance = sp*y + cp*forward
            u, v = int(width/2 + scale*side), int(height/2 + scale*down)
            if 0 <= u < width and 0 <= v < height:
                index = width*v + u
                if index not in depth or distance < depth[index]:
                    depth[index] = distance
                    pixels[3*index:3*index+3] = color
        data = f"P6\n{width} {height}\n255\n".encode() + pixels
        self.photo = tk.PhotoImage(master=self.canvas, data=data, format="PPM")
        self.canvas.itemconfigure(self.item, image=self.photo)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    try:
        viewer = Viewer(root, Path(sys.argv[1]))
    except (OSError, ValueError, struct.error, OverflowError) as exc:
        messagebox.showerror("无法显示点云", str(exc), parent=root)
        root.destroy()
        sys.exit(1)
    root.deiconify()
    root.mainloop()
