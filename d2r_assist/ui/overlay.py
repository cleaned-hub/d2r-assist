"""
Overlay window implemented using raw Win32 APIs via ctypes
Mostly AI-written .. I need to look up examples and implement them
somewhat manually to understand the code better.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Optional, Tuple

import numpy as np
import sys

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

user32.DefWindowProcW.argtypes = [
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
user32.DefWindowProcW.restype = wintypes.LPARAM

WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008

WS_POPUP = 0x80000000

SW_SHOW = 5

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]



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


user32.UpdateLayeredWindow.argtypes = [
    ctypes.c_void_p,  # HWND
    ctypes.c_void_p,  # HDC dst
    ctypes.POINTER(POINT),
    ctypes.POINTER(SIZE),
    ctypes.c_void_p,  # HDC src
    ctypes.POINTER(POINT),
    wintypes.COLORREF,
    ctypes.POINTER(BLENDFUNCTION),
    wintypes.DWORD,
]
user32.UpdateLayeredWindow.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
gdi32.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = ctypes.c_void_p
gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
gdi32.SelectObject.restype = ctypes.c_void_p
gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
gdi32.DeleteDC.restype = wintypes.BOOL


LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT,
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
)


def _default_wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_WNDPROC = WNDPROC(_default_wnd_proc)


class OverlayWindow:
    """Layered overlay window built using raw Win32 APIs."""

    _class_registered = False
    _class_name = "D2RAssistOverlayClass"

    def __init__(self, rect: Tuple[int, int, int, int]) -> None:
        left, top, right, bottom = rect
        width = max(1, right - left)
        height = max(1, bottom - top)

        self.position = (left, top)
        self.size = (width, height)
        self._hwnd: Optional[int] = None

        self._ensure_class()
        h_instance = kernel32.GetModuleHandleW(None)

        ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST
        hwnd = user32.CreateWindowExW(
            ex_style,
            self._class_name,
            "",
            WS_POPUP,
            left,
            top,
            width,
            height,
            0,
            0,
            h_instance,
            None,
        )
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

        user32.SetWindowPos(
            hwnd,
            -1,
            left,
            top,
            width,
            height,
            0x0010,
        )
        user32.ShowWindow(hwnd, SW_SHOW)
        self._hwnd = hwnd
        self._visible = True

    @classmethod
    def _ensure_class(cls) -> None:
        if cls._class_registered:
            return

        h_instance = kernel32.GetModuleHandleW(None)

        class WNDCLASS(ctypes.Structure):
            _fields_ = [
                ("style", ctypes.c_uint),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        wnd_class = WNDCLASS()
        wnd_class.style = 0
        wnd_class.lpfnWndProc = _WNDPROC
        wnd_class.cbClsExtra = 0
        wnd_class.cbWndExtra = 0
        wnd_class.hInstance = h_instance
        wnd_class.hIcon = 0
        wnd_class.hCursor = user32.LoadCursorW(0, 32512)
        wnd_class.hbrBackground = 0
        wnd_class.lpszMenuName = None
        wnd_class.lpszClassName = cls._class_name

        atom = user32.RegisterClassW(ctypes.byref(wnd_class))
        if not atom:
            error = ctypes.get_last_error()
            if error != 1410:
                raise ctypes.WinError(error)
        cls._class_registered = True

    @property
    def hwnd(self) -> int:
        if self._hwnd is None:
            raise RuntimeError("Overlay window has been destroyed.")
        return self._hwnd

    def update(self, image: np.ndarray) -> None:
        if self._hwnd is None:
            return

        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError("Overlay image must be BGRA uint8.")

        height, width, _ = image.shape
        if (width, height) != self.size:
            raise ValueError("Overlay image size must match the window size.")

        image_data = np.ascontiguousarray(image, dtype=np.uint8)

        mem_dc = gdi32.CreateCompatibleDC(0)
        if not mem_dc:
            raise ctypes.WinError(ctypes.get_last_error())

        try:
            bmi = BITMAPINFO()
            bmi.bmiHeader = BITMAPINFOHEADER(
                biSize=ctypes.sizeof(BITMAPINFOHEADER),
                biWidth=width,
                biHeight=-height,
                biPlanes=1,
                biBitCount=32,
                biCompression=0,
                biSizeImage=0,
                biXPelsPerMeter=0,
                biYPelsPerMeter=0,
                biClrUsed=0,
                biClrImportant=0,
            )

            bits_pointer = ctypes.c_void_p()
            hbitmap = gdi32.CreateDIBSection(
                mem_dc,
                ctypes.byref(bmi),
                DIB_RGB_COLORS,
                ctypes.byref(bits_pointer),
                None,
                0,
            )
            if not hbitmap:
                raise ctypes.WinError(ctypes.get_last_error())

            try:
                bytes_required = width * height * 4
                ctypes.memmove(bits_pointer.value, image_data.ctypes.data, bytes_required)

                old_bitmap = gdi32.SelectObject(mem_dc, hbitmap)

                src_pos = POINT(0, 0)
                wnd_pos = POINT(*self.position)
                wnd_size = SIZE(width, height)
                blend = BLENDFUNCTION(
                    BlendOp=AC_SRC_OVER,
                    BlendFlags=0,
                    SourceConstantAlpha=255,
                    AlphaFormat=AC_SRC_ALPHA,
                )

                hwnd_arg = ctypes.c_void_p(self._hwnd)
                hdc_dst_arg = ctypes.c_void_p(0)
                size_arg = ctypes.byref(wnd_size)
                src_pos_arg = ctypes.byref(src_pos)
                blend_arg = ctypes.byref(blend)
                hdc_src_arg = ctypes.c_void_p(mem_dc)
                flags_arg = wintypes.DWORD(ULW_ALPHA)
                try:
                    result = user32.UpdateLayeredWindow(
                        hwnd_arg,
                        hdc_dst_arg,
                        ctypes.byref(wnd_pos),
                        size_arg,
                        hdc_src_arg,
                        src_pos_arg,
                        wintypes.COLORREF(0),
                        blend_arg,
                        flags_arg,
                    )
                except (ctypes.ArgumentError, OverflowError) as exc:
                    print(
                        "UpdateLayeredWindow argument error:",
                        {
                            "hwnd": self._hwnd,
                            "mem_dc": mem_dc,
                            "position": self.position,
                            "size": self.size,
                            "flags": ULW_ALPHA,
                            "exc": repr(exc),
                        },
                        file=sys.stderr,
                    )
                    raise
                if not result:
                    raise ctypes.WinError(ctypes.get_last_error())

                gdi32.SelectObject(mem_dc, old_bitmap)
            finally:
                gdi32.DeleteObject(hbitmap)
        finally:
            gdi32.DeleteDC(mem_dc)

    def move(self, rect: Tuple[int, int, int, int]) -> None:
        if self._hwnd is None:
            return
        left, top, right, bottom = rect
        width = max(1, right - left)
        height = max(1, bottom - top)
        self.position = (left, top)
        self.size = (width, height)
        user32.SetWindowPos(
            self._hwnd,
            -1,
            left,
            top,
            width,
            height,
            0x0010,
        )

    def close(self) -> None:
        if self._hwnd is not None:
            user32.DestroyWindow(self._hwnd)
            self._hwnd = None

    def set_visible(self, visible: bool) -> None:
        """Show or hide the overlay window without stealing focus."""
        if self._hwnd is None:
            return
        if visible == getattr(self, "_visible", True):
            return
        cmd = 8 if visible else 0  # SW_SHOWNA / SW_HIDE
        user32.ShowWindow(self._hwnd, cmd)
        self._visible = visible
