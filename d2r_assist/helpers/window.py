"""Window enumeration and capture helpers."""

from __future__ import annotations

import atexit
import ctypes
import time
from ctypes import wintypes
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import ImageGrab

import win32con
import win32gui


Rect = Tuple[int, int, int, int]
Region = Tuple[int, int, int, int]


user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
user32.GetWindowDC.argtypes = [wintypes.HWND]
user32.GetWindowDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", ctypes.c_ubyte),
        ("rgbGreen", ctypes.c_ubyte),
        ("rgbRed", ctypes.c_ubyte),
        ("rgbReserved", ctypes.c_ubyte),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", RGBQUAD * 1),
    ]


DIB_RGB_COLORS = 0
PRINTWINDOW_FLAGS = 0x00000002
BITBLT_FLAGS = 0x00CC0020 | 0x40000000  # SRCCOPY | CAPTUREBLT
MAX_PRINTWINDOW_ATTEMPTS = 2

gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC,
    ctypes.c_void_p,
    wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    wintypes.DWORD,
]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.BitBlt.argtypes = [
    wintypes.HDC,
    wintypes.INT,
    wintypes.INT,
    wintypes.INT,
    wintypes.INT,
    wintypes.HDC,
    wintypes.INT,
    wintypes.INT,
    wintypes.DWORD,
]
gdi32.BitBlt.restype = wintypes.BOOL


class _PrintWindowBuffer:
    """Reusable DIB section and DC for PrintWindow captures."""

    __slots__ = ("width", "height", "mem_dc", "hbitmap", "bits_ptr", "prev_obj", "view")

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        mem_dc = gdi32.CreateCompatibleDC(0)
        if not mem_dc:
            raise ctypes.WinError(ctypes.get_last_error())
        self.mem_dc = mem_dc

        bmi = BITMAPINFO()
        bmi.bmiHeader = BITMAPINFOHEADER(
            biSize=ctypes.sizeof(BITMAPINFOHEADER),
            biWidth=width,
            biHeight=-height,  # top-down orientation
            biPlanes=1,
            biBitCount=32,
            biCompression=0,
            biSizeImage=0,
            biXPelsPerMeter=0,
            biYPelsPerMeter=0,
            biClrUsed=0,
            biClrImportant=0,
        )
        bits_ptr = ctypes.c_void_p()
        hbitmap = gdi32.CreateDIBSection(
            mem_dc,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbitmap or not bits_ptr.value:
            gdi32.DeleteDC(mem_dc)
            raise ctypes.WinError(ctypes.get_last_error())

        prev_obj = gdi32.SelectObject(mem_dc, hbitmap)
        if not prev_obj:
            gdi32.DeleteObject(hbitmap)
            gdi32.DeleteDC(mem_dc)
            raise ctypes.WinError(ctypes.get_last_error())

        self.hbitmap = hbitmap
        self.bits_ptr = bits_ptr
        self.prev_obj = prev_obj

        array_type = ctypes.c_ubyte * (width * height * 4)
        self.view = np.ctypeslib.as_array(array_type.from_address(bits_ptr.value)).reshape(height, width, 4)

    def release(self) -> None:
        gdi32.SelectObject(self.mem_dc, self.prev_obj)
        gdi32.DeleteObject(self.hbitmap)
        gdi32.DeleteDC(self.mem_dc)


_PRINTWINDOW_BUFFERS: dict[Tuple[int, int], _PrintWindowBuffer] = {}
_DESKTOP_DC = user32.GetDC(0)


def _release_desktop_dc() -> None:
    global _DESKTOP_DC
    if _DESKTOP_DC:
        user32.ReleaseDC(0, _DESKTOP_DC)
        _DESKTOP_DC = None


atexit.register(_release_desktop_dc)


def _get_printwindow_buffer(width: int, height: int) -> _PrintWindowBuffer:
    key = (width, height)
    buffer = _PRINTWINDOW_BUFFERS.get(key)
    if buffer is None:
        buffer = _PrintWindowBuffer(width, height)
        _PRINTWINDOW_BUFFERS[key] = buffer
    return buffer


def _buffer_to_rgb(buffer_view: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert an in-place BGRA buffer to a detached RGB array."""
    rgba = buffer_view[:height, :width, :]
    # Reorder channels (B,G,R,A) -> (R,G,B) and copy to detach from shared buffer.
    return rgba[..., :3][:, :, ::-1].copy()


def _enum_visible_windows(callback: Callable[[int], None]) -> None:
    """Enumerate visible top-level windows and invoke callback with each hwnd."""

    def enum_handler(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            callback(hwnd)

    win32gui.EnumWindows(enum_handler, None)


def list_visible_windows(filter=None) -> List[str]:
    """Return sorted titles of visible top-level windows."""
    titles: List[str] = []

    def collect(hwnd: int) -> None:
        title = win32gui.GetWindowText(hwnd).strip()
        if title:
            if filter is not None:
                if filter.lower() not in title.lower():
                    return
            titles.append(title)

    _enum_visible_windows(collect)

    seen = set()
    unique_titles: List[str] = []
    for title in titles:
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_titles.append(title)

    return sorted(unique_titles, key=str.lower)


def find_window_rect(title_substring: str) -> Optional[Tuple[int, Rect]]:
    """Return (hwnd, rect) for the first window containing the given title substring."""
    title_substring = title_substring.lower()
    target_hwnd: Optional[int] = None

    def finder(hwnd: int) -> None:
        nonlocal target_hwnd
        if target_hwnd is not None:
            return
        window_title = win32gui.GetWindowText(hwnd)
        if title_substring in window_title.lower():
            target_hwnd = hwnd

    _enum_visible_windows(finder)
    if target_hwnd is None:
        return None
    return target_hwnd, win32gui.GetWindowRect(target_hwnd)


def bring_window_to_front(hwnd: int) -> None:
    """Attempt to bring the specified window to the foreground."""
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetForegroundWindow(hwnd)
        win32gui.BringWindowToTop(hwnd)
    except win32gui.error:
        pass


def normalize_region(rect: Rect, region: Optional[Region]) -> Optional[Region]:
    """Clamp region to the window bounds and ensure width/height are positive."""
    if region is None:
        return None

    x, y, width, height = region
    left, top, right, bottom = rect
    window_width = max(0, right - left)
    window_height = max(0, bottom - top)

    if window_width == 0 or window_height == 0:
        return None

    x = max(0, min(int(x), window_width - 1))
    y = max(0, min(int(y), window_height - 1))
    width = max(1, min(int(width), window_width - x))
    height = max(1, min(int(height), window_height - y))

    return (x, y, width, height)


def apply_region_to_rect(rect: Rect, region: Optional[Region]) -> Rect:
    """Convert a region relative to the window into an absolute rectangle."""
    if region is None:
        return rect

    left, top, _, _ = rect
    x, y, width, height = region
    region_left = left + x
    region_top = top + y
    region_right = region_left + width
    region_bottom = region_top + height
    return (region_left, region_top, region_right, region_bottom)


def _capture_with_printwindow(hwnd: int, rect: Rect, region: Optional[Region]) -> Optional[np.ndarray]:
    """Capture a window using the PrintWindow API (returns RGB)."""
    left, top, right, bottom = rect
    width = max(0, right - left)
    height = max(0, bottom - top)
    if width == 0 or height == 0:
        return None

    buffer = _get_printwindow_buffer(width, height)

    result = False
    for attempt in range(MAX_PRINTWINDOW_ATTEMPTS):
        result = bool(user32.PrintWindow(hwnd, buffer.mem_dc, PRINTWINDOW_FLAGS))
        if result:
            break
        bring_window_to_front(hwnd)
        time.sleep(0.01)
    if not result:
        return None

    rgb = _buffer_to_rgb(buffer.view, width, height)
    if region is not None:
        x, y, w, h = region
        return rgb[y : y + h, x : x + w].copy()
    return rgb


def _capture_with_bitblt(hwnd: int, rect: Rect, region: Optional[Region]) -> Optional[np.ndarray]:
    """Capture the specified rect (or region) using BitBlt."""
    left, top, right, bottom = rect
    base_width = max(0, right - left)
    base_height = max(0, bottom - top)
    if base_width == 0 or base_height == 0:
        return None

    if region is not None:
        rx, ry, width, height = region
        src_left = left + rx
        src_top = top + ry
    else:
        width = base_width
        height = base_height
        src_left = left
        src_top = top

    if width == 0 or height == 0:
        return None

    window_dc = user32.GetWindowDC(hwnd)
    if not window_dc:
        return None

    buffer = _get_printwindow_buffer(width, height)
    success = gdi32.BitBlt(
        buffer.mem_dc,
        0,
        0,
        width,
        height,
        window_dc,
        src_left,
        src_top,
        BITBLT_FLAGS,
    )
    user32.ReleaseDC(hwnd, window_dc)
    if not success:
        return None

    rgb = _buffer_to_rgb(buffer.view, width, height)
    if not np.any(rgb):
        return None
    return rgb


def _capture_with_desktop(rect: Rect, region: Optional[Region]) -> Optional[np.ndarray]:
    """Capture using the desktop DC, which is fast when the window is visible."""
    if not _DESKTOP_DC:
        return None

    left, top, right, bottom = rect
    base_width = max(0, right - left)
    base_height = max(0, bottom - top)
    if base_width == 0 or base_height == 0:
        return None

    if region is not None:
        rx, ry, width, height = region
        src_left = left + rx
        src_top = top + ry
    else:
        width = base_width
        height = base_height
        src_left = left
        src_top = top

    if width == 0 or height == 0:
        return None

    buffer = _get_printwindow_buffer(width, height)
    success = gdi32.BitBlt(
        buffer.mem_dc,
        0,
        0,
        width,
        height,
        _DESKTOP_DC,
        src_left,
        src_top,
        BITBLT_FLAGS,
    )
    if not success:
        return None

    rgb = _buffer_to_rgb(buffer.view, width, height)
    if not np.any(rgb):
        return None
    return rgb


def _capture_with_imagegrab(rect: Rect) -> Optional[np.ndarray]:
    """Final fallback using Pillow's ImageGrab."""
    try:
        return np.array(ImageGrab.grab(bbox=rect))
    except Exception:
        return None


def capture_window(
    rect: Rect,
    region: Optional[Region] = None,
    hwnd: Optional[int] = None,
    use_printwindow: bool = True,
) -> np.ndarray:
    """Capture the specified window (or region) and return an RGB numpy array."""
    left, top, right, bottom = rect
    if left == right or top == bottom:
        raise ValueError("The window or region must have some width or height")

    normalized_region = normalize_region(rect, region)
    effective_rect = apply_region_to_rect(rect, normalized_region)

    image: Optional[np.ndarray] = None
    image = _capture_with_desktop(rect, normalized_region)

    if image is None and hwnd is not None:
        image = _capture_with_bitblt(hwnd, rect, normalized_region)
        if image is None and use_printwindow:
            image = _capture_with_printwindow(hwnd, rect, normalized_region)

    if image is None:
        image = _capture_with_imagegrab(effective_rect)

    if image is None:
        raise RuntimeError("Unable to capture window via PrintWindow, BitBlt, or ImageGrab.")

    return image
