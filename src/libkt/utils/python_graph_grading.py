"""Execute graphics submissions against a recording pythonGraph implementation.

The signatures and color constants follow src/pythonGraph.py. No GUI or media
files are needed: image calls validate their arguments but do not load assets.
Recorded geometry can verify objective requirements, not artistic quality,
occlusion, image contents, or exact font/arc rasterization.
"""

import builtins
from contextlib import redirect_stdout
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from cs110 import autograder

COLOR_LOOKUP = {
    "BLACK": (0, 0, 0),
    "BLUE": (0, 0, 255),
    "BROWN": (153, 76, 0),
    "CYAN": (0, 255, 255),
    "GRAY": (128, 128, 128),
    "GREEN": (0, 128, 0),
    "LIGHT_BLUE": (51, 153, 255),
    "LIGHT_CYAN": (204, 255, 255),
    "LIGHT_GRAY": (224, 224, 224),
    "LIGHT_GREEN": (153, 255, 51),
    "LIGHT_MAGENTA": (255, 153, 204),
    "LIGHT_RED": (255, 102, 102),
    "MAGENTA": (255, 0, 255),
    "RED": (255, 0, 0),
    "WHITE": (255, 255, 255),
    "YELLOW": (255, 255, 0),
    "ORANGE": (255, 165, 0),
    "PURPLE": (128, 0, 128),
}


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Graphics coordinates and dimensions must be finite")
    return value


def color_rgb(color):
    if isinstance(color, str):
        color = COLOR_LOOKUP[color.upper()]
    if len(color) not in (3, 4) or any(not 0 <= number(c) <= 255 for c in color):
        raise ValueError("Invalid graphics color")
    return list(color)


def drawing_bounds(call):
    """Geometric bounds, with approximate bounds for text and arcs."""
    p = call["arguments"]
    if "x1" in p:
        return (
            min(p["x1"], p["x2"]),
            min(p["y1"], p["y2"]),
            max(p["x1"], p["x2"]),
            max(p["y1"], p["y2"]),
        )
    x, y = p["x"], p["y"]
    if call["name"] == "draw_circle":
        r = p["radius"]
        return x - r, y - r, x + r, y + r
    if call["name"] == "draw_image":
        return x, y, x + p["width"], y + p["height"]
    if call["name"] in ("draw_text", "write_text"):
        return x, y, x + len(p["text"]) * p["font_size"] * 0.5, y + p["font_size"]
    return x, y, x, y


def visible_calls(frame):
    width, height = frame["window"]
    result = []
    for call in frame["calls"]:
        left, top, right, bottom = drawing_bounds(call)
        if right >= 0 and bottom >= 0 and left < width and top < height:
            result.append(call)
    return result


def picture_bounds(calls):
    if not calls:
        raise ValueError("The stamp did not execute any drawing commands")
    bounds = [drawing_bounds(call) for call in calls]
    return (
        min(b[0] for b in bounds),
        min(b[1] for b in bounds),
        max(b[2] for b in bounds),
        max(b[3] for b in bounds),
    )


def relative_geometry(calls, center):
    """Compare the stamp's geometry independently of drawing order and color."""
    result = []
    for call in calls:
        p = call["arguments"]
        geometry = {"name": call["name"]}
        for key, value in p.items():
            if key in ("x", "x1", "x2", "start_x", "end_x"):
                geometry[key] = round(value - center[0], 6)
            elif key in ("y", "y1", "y2", "start_y", "end_y"):
                geometry[key] = round(value - center[1], 6)
            elif key in ("radius", "width", "height", "font_size", "filled"):
                geometry[key] = value
        result.append(json.dumps(geometry, sort_keys=True))
    return sorted(result)


class RecordingGraph:
    def __init__(self):
        self.colors = SimpleNamespace(**COLOR_LOOKUP)
        self.color_lookup = COLOR_LOOKUP.copy()
        self.window = None
        self.is_open = False
        self.calls = []
        self.canvas = []
        self.frames = []
        self.events = []
        self.polls = 0

    def module(self):
        module = ModuleType("pythonGraph")
        for name in dir(self):
            if not name.startswith("_") and callable(getattr(self, name)):
                setattr(module, name, getattr(self, name))
        module.colors = self.colors
        module.color_lookup = self.color_lookup
        return module

    def _require_window(self):
        if not self.is_open:
            raise RuntimeError("Open a pythonGraph window before drawing")

    def _snapshot(self):
        if self.window is not None:
            frame = {"window": list(self.window), "calls": list(self.canvas)}
            if not self.frames or self.frames[-1] != frame:
                if len(self.frames) >= 100:
                    raise RuntimeError("Too many graphics frames")
                self.frames.append(frame)

    def open_window(self, width, height):
        width, height = int(number(width)), int(number(height))
        if width <= 0 or height <= 0:
            raise ValueError("Window dimensions must be positive")
        self.window = (width, height)
        self.is_open = True
        self.canvas = []
        self.polls = 0
        self.events.append({"name": "open_window"})

    def clear_window(self, color):
        self._require_window()
        color_rgb(color)
        self.canvas = []

    def get_window_width(self):
        self._require_window()
        return self.window[0]

    def get_window_height(self):
        self._require_window()
        return self.window[1]

    def set_window_title(self, title):
        pass

    def update_window(self, refresh_rate=33):
        self._snapshot()

    def close_window(self):
        self._snapshot()
        self.is_open = False

    def quit(self):
        self.close_window()

    def wait_for_close(self):
        self.close_window()

    def window_closed(self):
        # Allow ordinary drawing/event loops to execute, then simulate closing.
        if self.is_open:
            self.polls += 1
            if self.polls > 3:
                self.close_window()
        return not self.is_open

    def window_not_closed(self):
        return not self.window_closed()

    def delay(self, time):
        pass

    def create_color(self, red, green, blue):
        return tuple(color_rgb((red, green, blue)))

    def create_random_color(self):
        import random

        return tuple(random.randint(0, 255) for _ in range(3))

    def _draw(self, name, arguments):
        self._require_window()
        p = {k: v for k, v in arguments.items() if k != "self"}
        for key in p:
            if key == "color":
                p[key] = color_rgb(p[key])
            elif key == "text":
                p[key] = str(p[key])
                if not p[key].strip():
                    return
            elif key == "filename":
                if (
                    not isinstance(p[key], (str, os.PathLike))
                    or not str(p[key]).strip()
                ):
                    raise ValueError("draw_image needs an image filename")
                p[key] = str(p[key])
            elif key == "filled":
                p[key] = bool(p[key])
            else:
                p[key] = number(p[key])
        for key in ("radius", "height", "font_size"):
            if key in p and p[key] <= 0:
                raise ValueError("Drawing dimensions must be positive")
        if "width" in p and p["width"] <= 0 and not p.get("filled"):
            raise ValueError("Drawing width must be positive")
        if len(self.calls) >= 10000:
            raise RuntimeError("Too many drawing commands")
        call = {"name": name, "arguments": p}
        self.calls.append(call)
        self.canvas.append(call)

    def draw_arc(self, x1, y1, x2, y2, start_x, start_y, end_x, end_y, color, width=2):
        self._draw("draw_arc", locals())

    def draw_circle(self, x, y, radius, color, filled, width=2):
        self._draw("draw_circle", locals())

    def draw_ellipse(self, x1, y1, x2, y2, color, filled, width=2):
        self._draw("draw_ellipse", locals())

    def draw_image(self, filename, x, y, width, height):
        self._draw("draw_image", locals())

    def draw_line(self, x1, y1, x2, y2, color, width=2):
        self._draw("draw_line", locals())

    def draw_pixel(self, x, y, color):
        self._draw("draw_pixel", locals())

    def draw_rectangle(self, x1, y1, x2, y2, color, filled, width=2):
        self._draw("draw_rectangle", locals())

    def draw_text(self, text, x, y, color, font_size=30):
        self._draw("draw_text", locals())

    def write_text(self, text, x, y, color, font_size=30):
        self._draw("write_text", locals())


def record_submission(filename, inputs, probe_points):
    """Worker entry point; the parent enforces cs110's subprocess timeout."""
    path = Path(filename).resolve()
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    graph = RecordingGraph()
    supplied = iter(inputs)
    stamps = []
    active_stamps = {}

    def supplied_input(prompt=""):
        try:
            value = str(next(supplied))
        except StopIteration as error:
            raise EOFError("No more autograder input values") from error
        graph.events.append({"name": "input", "value": value})
        return value

    def profile(frame, event, arg):
        function = namespace.get("draw_stamp")
        if frame.f_code is not getattr(function, "__code__", None):
            return
        if event == "call":
            arguments = inspect.getargvalues(frame)
            values = [arguments.locals[name] for name in arguments.args]
            if len(values) < 2 and arguments.varargs:
                values.extend(arguments.locals[arguments.varargs])
            if len(values) >= 2:
                active_stamps[id(frame)] = (len(graph.calls), values[:2])
        elif event == "return" and id(frame) in active_stamps:
            start, center = active_stamps.pop(id(frame))
            stamps.append(
                {"center": center, "calls": graph.calls[start:], "window": graph.window}
            )

    namespace = {"__name__": "__main__", "__file__": str(path)}
    old_profile = sys.getprofile()
    with (
        patch.dict(sys.modules, {"pythonGraph": graph.module()}),
        patch.object(builtins, "input", supplied_input),
        patch.object(sys, "argv", [str(path)]),
        open(os.devnull, "w") as output,
        redirect_stdout(output),
    ):
        try:
            sys.setprofile(profile)
            try:
                exec(
                    compile(path.read_text(encoding="utf-8"), str(path), "exec"),
                    namespace,
                )
            except SystemExit as error:
                if error.code not in (None, 0):
                    raise
        finally:
            sys.setprofile(old_profile)
        graph._snapshot()
        function = namespace.get("draw_stamp")
        accepts_coordinates = False
        if callable(function):
            try:
                inspect.signature(function).bind(100, 200)
                accepts_coordinates = True
            except (TypeError, ValueError):
                pass
        result = {
            "events": list(graph.events),
            "frames": list(graph.frames),
            "stamp_accepts_coordinates": accepts_coordinates,
            "stamp_calls": stamps,
            "probes": [],
        }
        if probe_points:
            if not accepts_coordinates:
                raise ValueError("Define draw_stamp accepting two coordinate arguments")
            for point in probe_points:
                # Reopen after the student's demonstration has closed its window.
                graph.open_window(*(graph.window or (1000, 1000)))
                start = len(graph.calls)
                function(*point)
                result["probes"].append({"center": point, "calls": graph.calls[start:]})
        return result


def run_graphics(filename, inputs=(), probe_points=()):
    """Run once in an isolated process; exceptions and timeouts fail the test."""
    path = Path(filename).resolve()
    with tempfile.TemporaryDirectory(
        prefix="graphics_probe_", dir=path.parent
    ) as directory:
        worker = Path(directory) / "record_graphics.py"
        worker.write_text(
            "import json\nfrom python_graph_grading import record_submission\n"
            f"print(json.dumps(record_submission({str(path)!r}, {list(inputs)!r}, "
            f"{list(probe_points)!r})))\n",
            encoding="utf-8",
        )
        output, error = autograder.run_script(worker)
    if error:
        raise RuntimeError(error)
    return json.loads(output)
