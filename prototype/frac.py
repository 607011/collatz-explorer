#!/usr/bin/env python3

import enum
import time
from math import ceil, floor

import matplotlib
import matplotlib.pyplot as plt
import mpmath as mp
from matplotlib.patches import Rectangle
from matplotlib.widgets import RadioButtons
import numba as nb
import numpy as np
from PIL import Image


# Set to `True` to plot the shortcut version of the fractal
SHORTCUT: bool = True

# Make all integers critical points
FIX_CRITICAL_POINTS: bool = True

# Width of the image in pixels and aspect ratio
RESOLUTION: int = 1920 * 1080
ASPECT_RATIO: float = 21 / 9 if FIX_CRITICAL_POINTS else 16 / 9

# Initial center and value range of the real part (width of the horizontal axis)
INITIAL_CENTER: complex = 0 + 0j
INITIAL_RE_RANGE: float = 10 if FIX_CRITICAL_POINTS else 5

# Show grid lines for integer real and imaginary parts
SHOW_GRID: bool = False
GRID_COLOR: tuple[int, int, int] = (125, 125, 125)

# Matplotlib named colormaps
COLORMAP_OPTIONS: tuple[str, ...] = ("inferno", "magma", "plasma", "viridis", "cividis", "turbo")
DEFAULT_COLORMAP_NAME: str = "inferno"

# GUI options
ZOOM_FACTOR: float = 0.5
ROWS_PER_STEP: int = 24
DRAW_EVERY_ROWS: int = 24
DEEP_ZOOM_PIXEL_STEP: float = 1e-14
MP_DPS_PADDING: int = 20
MP_DPS_MIN: int = 50
MP_DPS_MAX: int = 500
PRECISION_MODES: tuple[str, ...] = ("auto", "float", "mp")

# Initial width and height of the image in pixels (resized with the window)
INITIAL_WIDTH: int = round(np.sqrt(RESOLUTION * ASPECT_RATIO))
INITIAL_HEIGHT: int = round(INITIAL_WIDTH / ASPECT_RATIO)

# Maximum iterations for the divergence test (recommended >= 60)
MAX_ITER: int = 60

# Max value of Re(z) and Im(z) for which the recursion doesn't overflow
CUTOFF_RE = 7.564545572282618e153
CUTOFF_IM = 112.10398935569289 if SHORTCUT else 111.95836403625282

# Smallest positive real fixed point
INNER_FIXED_POINT = 0.277733766171606 if SHORTCUT else 0.150108511304474

# Precompute the colormap
CMAP_LEN: int = 2000


def build_colormap_array(colormap_name):
    cmap_mpl = matplotlib.colormaps[colormap_name]
    n_cmap = round(256 * 0.98)
    cmap = [cmap_mpl(k / 256) for k in range(256 - n_cmap, 256)]
    x = np.linspace(0, 1, num=CMAP_LEN)
    xp = np.linspace(0, 1, num=n_cmap)
    c0, c1, c2 = tuple(np.interp(x, xp, [c[k] for c in cmap]) for k in range(3))
    return np.array(
        [[round(255 * x0), round(255 * x1), round(255 * x2)] for x0, x1, x2 in zip(c0, c1, c2)],
        dtype=np.uint8,
    )


COLORMAP_ARRAYS = {name: build_colormap_array(name) for name in COLORMAP_OPTIONS}


class DivType(enum.Enum):
    """Divergence type."""

    CONVERGED = -1
    MAX_ITER = 0
    CUTOFF_RE = 1
    CUTOFF_IM = 2


@nb.jit(nb.float64(nb.float64, nb.int64), nopython=True)
def smooth(x, k=1):
    y = np.expm1(np.pi * x) / np.expm1(np.pi)
    if k <= 1:
        return y
    return smooth(y, np.fmin(6, k - 1))


@nb.jit(nb.float64(nb.float64, nb.float64), nopython=True)
def get_delta(x, cutoff):
    nu = np.log(np.abs(x) / cutoff) / (np.pi * cutoff - np.log(cutoff))
    nu = np.fmax(0, np.fmin(nu, 1))
    return smooth(1 - nu, 2)


@nb.jit(
    nb.types.containers.Tuple((nb.float64, nb.types.EnumMember(DivType, nb.int64)))(nb.complex128),
    nopython=True,
)
def divergence_count(z):
    z_fix = 0 + 0j
    for k in range(MAX_ITER):
        c = np.cos(np.pi * z)
        if SHORTCUT:
            if FIX_CRITICAL_POINTS:
                z_fix = (0.5 - c) * np.sin(np.pi * z) / np.pi
            z = 0.25 + z - (0.25 + 0.5 * z) * c + z_fix
        else:
            if FIX_CRITICAL_POINTS:
                z_fix = (1.25 - 1.75 * c) * np.sin(np.pi * z) / np.pi
            z = 0.5 + 1.75 * z - (0.5 + 1.25 * z) * c + z_fix

        if np.abs(z.imag) > CUTOFF_IM:
            return k + get_delta(z.imag, CUTOFF_IM), DivType.CUTOFF_IM
        if np.abs(z.real) > CUTOFF_RE:
            return k + get_delta(z.real, CUTOFF_RE), DivType.CUTOFF_RE
        if np.abs(z) < INNER_FIXED_POINT:
            return -1, DivType.CONVERGED

    return -1, DivType.MAX_ITER


@nb.jit(nb.float64(nb.float64), nopython=True)
def cyclic_map(g):
    freq_div = 12
    g = np.log1p(np.fmax(0, (g - 1) / freq_div))
    if g >= 2**51:
        return -1
    return 1 - np.abs(2 * (g - np.floor(g)) - 1)


def cyclic_map_py(g):
    freq_div = 12.0
    g = np.log1p(max(0.0, (g - 1.0) / freq_div))
    if g >= 2**51:
        return -1.0
    return 1.0 - abs(2.0 * (g - floor(g)) - 1.0)


def smooth_mp(x, k=1):
    y = mp.expm1(mp.pi * x) / mp.expm1(mp.pi)
    if k <= 1:
        return y
    for _ in range(int(min(6, k - 1))):
        y = mp.expm1(mp.pi * y) / mp.expm1(mp.pi)
    return y


def get_delta_mp(x, cutoff):
    nu = mp.log(abs(x) / cutoff) / (mp.pi * cutoff - mp.log(cutoff))
    nu = max(mp.mpf("0"), min(nu, mp.mpf("1")))
    return smooth_mp(1 - nu, 2)


def divergence_count_mp(z):
    z_fix = mp.mpc(0, 0)
    cutoff_im = mp.mpf(str(CUTOFF_IM))
    cutoff_re = mp.mpf(str(CUTOFF_RE))
    inner_fixed_point = mp.mpf(str(INNER_FIXED_POINT))
    for k in range(MAX_ITER):
        c = mp.cos(mp.pi * z)
        if SHORTCUT:
            if FIX_CRITICAL_POINTS:
                z_fix = (mp.mpf("0.5") - c) * mp.sin(mp.pi * z) / mp.pi
            z = mp.mpf("0.25") + z - (mp.mpf("0.25") + mp.mpf("0.5") * z) * c + z_fix
        else:
            if FIX_CRITICAL_POINTS:
                z_fix = (mp.mpf("1.25") - mp.mpf("1.75") * c) * mp.sin(mp.pi * z) / mp.pi
            z = mp.mpf("0.5") + mp.mpf("1.75") * z - (mp.mpf("0.5") + mp.mpf("1.25") * z) * c + z_fix

        if abs(mp.im(z)) > cutoff_im:
            return k + float(get_delta_mp(mp.im(z), cutoff_im))
        if abs(mp.re(z)) > cutoff_re:
            return k + float(get_delta_mp(mp.re(z), cutoff_re))
        if abs(z) < inner_fixed_point:
            return -1.0

    return -1.0


def render_block_mp(start_y, end_y, width, height, x_min, x_max, y_min, y_max, cmap_array, cmap_len, dps):
    block = np.empty((end_y - start_y, width, 3), dtype=np.uint8)
    with mp.workdps(dps):
        x_min_mp = mp.mpf(x_min)
        x_max_mp = mp.mpf(x_max)
        y_min_mp = mp.mpf(y_min)
        y_max_mp = mp.mpf(y_max)
        width_mp = mp.mpf(width)
        height_mp = mp.mpf(height)
        re_span = x_max_mp - x_min_mp
        im_span = y_max_mp - y_min_mp

        for rel_y in range(end_y - start_y):
            y = start_y + rel_y
            im = y_max_mp - im_span * mp.mpf(y) / height_mp
            for px in range(width):
                re = x_min_mp + re_span * mp.mpf(px) / width_mp
                g = divergence_count_mp(mp.mpc(re, im))
                if g >= 0:
                    idx = int(round(cyclic_map_py(g) * (cmap_len - 1)))
                    if idx < 0:
                        idx = 0
                    elif idx >= cmap_len:
                        idx = cmap_len - 1
                    block[rel_y, px, 0] = cmap_array[idx, 0]
                    block[rel_y, px, 1] = cmap_array[idx, 1]
                    block[rel_y, px, 2] = cmap_array[idx, 2]
                else:
                    block[rel_y, px, 0] = 0
                    block[rel_y, px, 1] = 0
                    block[rel_y, px, 2] = 0
    return block


@nb.jit(
    nb.complex128(
        nb.int64,
        nb.int64,
        nb.int64,
        nb.int64,
        nb.float64,
        nb.float64,
        nb.float64,
        nb.float64,
    ),
    nopython=True,
)
def pixel_to_z(px, py, width, height, x_min, x_max, y_min, y_max):
    re = x_min + (x_max - x_min) * px / width
    im = y_max - (y_max - y_min) * py / height
    return re + 1j * im


@nb.jit(
    nb.uint8[:, :, :](
        nb.int64,
        nb.int64,
        nb.int64,
        nb.int64,
        nb.float64,
        nb.float64,
        nb.float64,
        nb.float64,
        nb.uint8[:, :],
        nb.int64,
    ),
    nopython=True,
    parallel=True,
)
def render_block(start_y, end_y, width, height, x_min, x_max, y_min, y_max, cmap_array, cmap_len):
    n_rows = end_y - start_y
    block = np.empty((n_rows, width, 3), dtype=np.uint8)
    n_pixels = n_rows * width
    for i in nb.prange(n_pixels):
        rel_y = i // width
        px = i - rel_y * width
        y = start_y + rel_y
        c = pixel_to_z(px, y, width, height, x_min, x_max, y_min, y_max)
        g, _div_type = divergence_count(c)
        if g >= 0:
            idx = int(np.round(cyclic_map(g) * (cmap_len - 1)))
            if idx < 0:
                idx = 0
            elif idx >= cmap_len:
                idx = cmap_len - 1
            block[rel_y, px, 0] = cmap_array[idx, 0]
            block[rel_y, px, 1] = cmap_array[idx, 1]
            block[rel_y, px, 2] = cmap_array[idx, 2]
        else:
            block[rel_y, px, 0] = 0
            block[rel_y, px, 1] = 0
            block[rel_y, px, 2] = 0
    return block


class FractalApp:
    def __init__(self):
        self.center_re = mp.mpf(str(INITIAL_CENTER.real))
        self.center_im = mp.mpf(str(INITIAL_CENTER.imag))
        self.re_range = mp.mpf(str(INITIAL_RE_RANGE))
        self.width = INITIAL_WIDTH
        self.height = INITIAL_HEIGHT
        self.aspect_ratio = self.width / self.height
        self.precision_mode = "auto"
        self.use_arbitrary_precision = False
        self.current_dps = MP_DPS_MIN
        self.colormap_name = DEFAULT_COLORMAP_NAME
        self.cmap_array = COLORMAP_ARRAYS[self.colormap_name]
        self.cmap_len = self.cmap_array.shape[0]
        self.render_token = 0
        self.current_y = 0
        self.vertical_grid: list[int] = []
        self.horizontal_grid: set[int] = set()
        self.last_draw_y = 0
        self.drag_start: tuple[float, float] | None = None
        self.selection_rect: Rectangle | None = None
        self.render_started_at = 0.0

        self.image_data = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        self.fig, self.ax = plt.subplots(figsize=(12, 6), dpi=120)
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.im = self.ax.imshow(self.image_data, origin="upper", interpolation="nearest")
        self.ax.set_position([0, 0, 1, 1])
        self.ax.set_axis_off()

        overlay_box = {"facecolor": "black", "alpha": 0.45, "pad": 6, "edgecolor": "none"}
        self.status_text = self.fig.text(
            0.012,
            0.985,
            "",
            ha="left",
            va="top",
            color="white",
            fontsize=10,
            bbox=overlay_box,
        )
        self.controls_text = self.fig.text(
            0.012,
            0.012,
            "Double-left click: zoom in | Double-right click: zoom out | Drag-left: rectangle zoom | "
            "R: reset | S: save | P: precision mode",
            ha="left",
            va="bottom",
            color="white",
            fontsize=10,
            bbox=overlay_box,
        )
        self.colormap_axes = self.fig.add_axes([0.835, 0.72, 0.155, 0.24], facecolor=(0, 0, 0, 0.45), zorder=5)
        self.colormap_axes.set_title("Color scheme", color="white", fontsize=10, pad=6)
        self.colormap_axes.set_xticks([])
        self.colormap_axes.set_yticks([])
        for spine in self.colormap_axes.spines.values():
            spine.set_visible(False)
        self.colormap_selector = RadioButtons(
            self.colormap_axes,
            COLORMAP_OPTIONS,
            active=COLORMAP_OPTIONS.index(self.colormap_name),
            activecolor="white",
        )
        for label in self.colormap_selector.labels:
            label.set_color("white")
            label.set_fontsize(9)
        self.colormap_selector.on_clicked(self.on_colormap_selected)

        self.fig.canvas.mpl_connect("button_press_event", self.on_button_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.fig.canvas.mpl_connect("button_release_event", self.on_button_release)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("resize_event", self.on_resize)

        self.start_render()

    def bounds(self):
        half_range = self.re_range / 2
        x_min = self.center_re - half_range
        x_max = self.center_re + half_range
        y_half = self.re_range / (2 * self.aspect_ratio)
        y_min = self.center_im - y_half
        y_max = self.center_im + y_half
        return x_min, x_max, y_min, y_max

    def compute_grid_lines(self, x_min, x_max, y_min, y_max):
        vertical = []
        horizontal = set()
        if not SHOW_GRID:
            return vertical, horizontal

        for x in range(ceil(x_min), floor(x_max) + 1):
            px = round((x - x_min) * (self.width - 1) / (x_max - x_min))
            if 0 <= px < self.width:
                vertical.append(px)
        for y in range(ceil(y_min), floor(y_max) + 1):
            py = round((y_max - y) * (self.height - 1) / (y_max - y_min))
            if 0 <= py < self.height:
                horizontal.add(py)
        return sorted(set(vertical)), horizontal

    def update_canvas_size(self, width, height):
        width = max(2, int(width))
        height = max(2, int(height))
        if width == self.width and height == self.height:
            return False
        self.width = width
        self.height = height
        self.aspect_ratio = self.width / self.height
        self.image_data = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return True

    def start_render(self):
        self.render_token += 1
        self.current_y = 0
        self.last_draw_y = 0
        self.render_started_at = time.perf_counter()
        self.image_data.fill(0)
        self.clear_selection()

        x_min, x_max, y_min, y_max = self.bounds()
        pixel_step = self.re_range / self.width
        self.update_precision_mode(pixel_step)
        self.vertical_grid, self.horizontal_grid = self.compute_grid_lines(x_min, x_max, y_min, y_max)
        self.im.set_extent((float(x_min), float(x_max), float(y_min), float(y_max)))
        self.im.set_data(self.image_data)
        self.update_status("Rendering... 0.0%")
        self.fig.canvas.draw_idle()

    def update_precision_mode(self, pixel_step):
        if self.precision_mode == "mp":
            self.use_arbitrary_precision = True
        elif self.precision_mode == "float":
            self.use_arbitrary_precision = False
        else:
            self.use_arbitrary_precision = pixel_step < mp.mpf(str(DEEP_ZOOM_PIXEL_STEP))

        if self.use_arbitrary_precision:
            target_dps = int(mp.ceil(-mp.log10(pixel_step))) + MP_DPS_PADDING
            self.current_dps = max(MP_DPS_MIN, min(MP_DPS_MAX, target_dps))
        else:
            self.current_dps = MP_DPS_MIN

    def update_status(self, prefix):
        mode = (
            f"mode=mpmath ({self.current_dps} dps)"
            if self.use_arbitrary_precision
            else "mode=float64+numba"
        )
        self.status_text.set_text(
            f"{prefix}\ncenter=({mp.nstr(self.center_re, 12)}, {mp.nstr(self.center_im, 12)})\n"
            f"range={mp.nstr(self.re_range, 12)}\ncolormap={self.colormap_name}\nprecision={self.precision_mode} | {mode}"
        )

    def clear_selection(self):
        if self.selection_rect is not None:
            self.selection_rect.remove()
            self.selection_rect = None
            self.fig.canvas.draw_idle()

    def render_step(self):
        token = self.render_token
        x_min, x_max, y_min, y_max = self.bounds()
        end_y = min(self.current_y + ROWS_PER_STEP, self.height)
        start_y = self.current_y
        if self.use_arbitrary_precision:
            block = render_block_mp(
                start_y,
                end_y,
                self.width,
                self.height,
                x_min,
                x_max,
                y_min,
                y_max,
                self.cmap_array,
                self.cmap_len,
                self.current_dps,
            )
        else:
            block = render_block(
                start_y,
                end_y,
                self.width,
                self.height,
                float(x_min),
                float(x_max),
                float(y_min),
                float(y_max),
                self.cmap_array,
                self.cmap_len,
            )

        if token != self.render_token:
            return

        if SHOW_GRID:
            for rel_y, y in enumerate(range(start_y, end_y)):
                if y in self.horizontal_grid:
                    block[rel_y, :, 0] = GRID_COLOR[0]
                    block[rel_y, :, 1] = GRID_COLOR[1]
                    block[rel_y, :, 2] = GRID_COLOR[2]
            for x in self.vertical_grid:
                block[:, x, 0] = GRID_COLOR[0]
                block[:, x, 1] = GRID_COLOR[1]
                block[:, x, 2] = GRID_COLOR[2]
        self.image_data[start_y:end_y, :, :] = block

        self.current_y = end_y
        progress = self.current_y / self.height
        self.update_status(f"Rendering... {progress:.1%}")

        if self.current_y - self.last_draw_y >= DRAW_EVERY_ROWS or self.current_y == self.height:
            self.last_draw_y = self.current_y
            self.im.set_data(self.image_data)
            self.fig.canvas.draw_idle()

        if self.current_y == self.height:
            elapsed_ms = (time.perf_counter() - self.render_started_at) * 1000
            self.update_status(f"Done in {elapsed_ms:.0f} ms")
            self.im.set_data(self.image_data)
            self.fig.canvas.draw_idle()

    def on_button_press(self, event):
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return

        if event.dblclick and event.button in (1, 3):
            factor = ZOOM_FACTOR if event.button == 1 else 1 / ZOOM_FACTOR
            self.center_re = mp.mpf(str(float(event.xdata)))
            self.center_im = mp.mpf(str(float(event.ydata)))
            self.re_range *= mp.mpf(str(factor))
            self.start_render()
            return

        if event.button != 1:
            return

        self.drag_start = (float(event.xdata), float(event.ydata))
        self.clear_selection()
        self.selection_rect = Rectangle(
            self.drag_start,
            0.0,
            0.0,
            fill=False,
            edgecolor="white",
            linewidth=1.0,
            linestyle="--",
        )
        self.ax.add_patch(self.selection_rect)
        self.fig.canvas.draw_idle()

    def on_mouse_move(self, event):
        if self.drag_start is None or self.selection_rect is None:
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return

        x0, y0 = self.drag_start
        x1 = float(event.xdata)
        y1 = float(event.ydata)
        left = min(x0, x1)
        bottom = min(y0, y1)
        width = abs(x1 - x0)
        height = abs(y1 - y0)
        self.selection_rect.set_xy((left, bottom))
        self.selection_rect.set_width(width)
        self.selection_rect.set_height(height)
        self.fig.canvas.draw_idle()

    def on_button_release(self, event):
        if self.drag_start is None:
            return
        start = self.drag_start
        self.drag_start = None

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            self.clear_selection()
            return

        x0, y0 = start
        x1 = float(event.xdata)
        y1 = float(event.ydata)
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        min_span = float(self.re_range) * 1e-4
        if dx < min_span or dy < min_span / self.aspect_ratio:
            self.clear_selection()
            return

        center_x = (x0 + x1) / 2
        center_y = (y0 + y1) / 2
        selected_re_range = max(dx, dy * self.aspect_ratio)

        self.center_re = mp.mpf(str(center_x))
        self.center_im = mp.mpf(str(center_y))
        self.re_range = mp.mpf(str(selected_re_range))
        self.start_render()

    def on_key(self, event):
        if event.key in ("r", "R"):
            self.center_re = mp.mpf(str(INITIAL_CENTER.real))
            self.center_im = mp.mpf(str(INITIAL_CENTER.imag))
            self.re_range = mp.mpf(str(INITIAL_RE_RANGE))
            self.start_render()
        elif event.key in ("s", "S"):
            self.save_image()
        elif event.key in ("p", "P"):
            mode_index = PRECISION_MODES.index(self.precision_mode)
            self.precision_mode = PRECISION_MODES[(mode_index + 1) % len(PRECISION_MODES)]
            self.start_render()

    def on_colormap_selected(self, label):
        if label == self.colormap_name:
            return
        self.colormap_name = label
        self.cmap_array = COLORMAP_ARRAYS[self.colormap_name]
        self.cmap_len = self.cmap_array.shape[0]
        self.start_render()

    def on_resize(self, event):
        if self.update_canvas_size(event.width, event.height):
            self.start_render()

    def save_image(self):
        strtime = time.strftime("%Y%m%d-%H%M%S")
        fractal_type = "Shortcut" if SHORTCUT else "Regular"
        filename = f"Collatz_{fractal_type}_{strtime}.png"
        Image.fromarray(self.image_data, mode="RGB").save(filename)
        self.update_status(f"Saved image as {filename}")
        self.fig.canvas.draw_idle()

    def run(self):
        self.fig.canvas.draw()
        canvas_width, canvas_height = self.fig.canvas.get_width_height()
        if self.update_canvas_size(canvas_width, canvas_height):
            self.start_render()
        while plt.fignum_exists(self.fig.number):
            if self.current_y < self.height:
                self.render_step()
                plt.pause(0.001)
            else:
                plt.pause(0.05)


def main():
    app = FractalApp()
    app.run()


if __name__ == "__main__":
    main()
