"""Tk-based configuration UI for D2R Assist."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

from ..config import UIPreferences, load_ui_preferences, save_ui_preferences
from ..helpers.window import (
    bring_window_to_front,
    capture_window,
    find_window_rect,
    list_visible_windows,
    normalize_region,
)

DIABLO_LABEL = "Diablo II: Resurrected"

class ConfigUI:
    """Persistent configuration window providing overlay controls."""

    def __init__(self, window_titles: List[str], gpu_available: bool) -> None:
        import tkinter as tk
        from tkinter import ttk, messagebox
        from PIL import Image, ImageTk

        self._lock = threading.Lock()
        self._start_event = threading.Event()
        self._closed = False
        self._overlay_enabled = True
        self._show_all_text = False
        self._show_labels = True
        self._fuzzy_cutoff = 0.6
        self._min_confidence = 0.0
        self._paused = False
        self._stop_requested = False
        self._data: Optional[Dict[str, object]] = None
        self._hotkey_stop_event: Optional[threading.Event] = None
        self._hotkey_thread: Optional[threading.Thread] = None
        self._preferences: UIPreferences = load_ui_preferences()
        self._overlay_enabled = self._preferences.show_overlay
        self._show_all_text = self._preferences.show_all_text
        self._fuzzy_cutoff = self._preferences.fuzzy_cutoff
        self._min_confidence = self._preferences.min_confidence
        self._show_labels = self._preferences.show_labels

        def run_ui() -> None:
            import time
            root = tk.Tk()
            root.title("D2R-Assist")
            root.geometry("520x600")
            root.resizable(False, False)
            root.attributes("-topmost", True)
            displayed_titles = window_titles
            if not displayed_titles:
                root.destroy()
                messagebox.showerror("No Windows", "No visible windows detected.")
                with self._lock:
                    self._closed = True
                self._start_event.set()
                return
            hotkey_stop = threading.Event()
            self._hotkey_stop_event = hotkey_stop

            preferences = self._preferences
            preferred_title = preferences.window_title
            if not preferred_title or preferred_title not in displayed_titles:
                preferred_title = displayed_titles[0]

            window_var = tk.StringVar(value=preferred_title)
            requested_gpu = preferences.use_gpu
            gpu_var = tk.BooleanVar(value=requested_gpu and gpu_available)
            overlay_var = tk.BooleanVar(value=preferences.show_overlay)
            show_all_var = tk.BooleanVar(value=preferences.show_all_text)
            show_labels_var = tk.BooleanVar(value=preferences.show_labels)
            fuzzy_var = tk.DoubleVar(value=self._fuzzy_cutoff)
            confidence_var = tk.DoubleVar(value=self._min_confidence)
            fuzzy_value_var = tk.StringVar(value=f"{self._fuzzy_cutoff:.2f}")
            confidence_value_var = tk.StringVar(value=f"{self._min_confidence:.2f}")
            region_label_var = tk.StringVar(value="Full window")
            initial_region = tuple(preferences.region) if preferences.region else None
            region_state = {"value": initial_region}

            PREVIEW_TARGET_SCALE = 0.75
            PREVIEW_MAX_DIM = 1900

            def compute_preview_dimensions(width: int, height: int) -> Tuple[int, int, float]:
                """Return preview width/height scaled down to 75% (with an upper bound)."""
                if width <= 0 or height <= 0:
                    return 1, 1, 1.0
                scale = PREVIEW_TARGET_SCALE
                max_dim = max(width, height)
                if max_dim * scale > PREVIEW_MAX_DIM:
                    scale = PREVIEW_MAX_DIM / max_dim
                preview_width = max(1, int(width * scale))
                preview_height = max(1, int(height * scale))
                return preview_width, preview_height, scale

            def clamp_float(value: float, minimum: float, maximum: float) -> float:
                return max(minimum, min(maximum, value))

            def update_fuzzy_value(*_) -> None:
                try:
                    value = float(fuzzy_var.get())
                except (tk.TclError, ValueError):
                    value = self._fuzzy_cutoff
                value = clamp_float(value, 0.0, 1.0)
                fuzzy_value_var.set(f"{value:.2f}")
                with self._lock:
                    self._fuzzy_cutoff = value

            def update_confidence_value(*_) -> None:
                try:
                    value = float(confidence_var.get())
                except (tk.TclError, ValueError):
                    value = self._min_confidence
                value = clamp_float(value, 0.0, 1.0)
                confidence_value_var.set(f"{value:.2f}")
                with self._lock:
                    self._min_confidence = value

            fuzzy_var.trace_add("write", update_fuzzy_value)
            confidence_var.trace_add("write", update_confidence_value)
            update_fuzzy_value()
            update_confidence_value()

            def update_region_label() -> None:
                if region_state["value"]:
                    x, y, width, height = region_state["value"]
                    region_label_var.set(f"{width}x{height} at ({x}, {y})")
                else:
                    region_label_var.set("Full window")
            update_region_label()

            def refresh_window_list() -> None:
                nonlocal displayed_titles
                refreshed = list_visible_windows(filter=DIABLO_LABEL)
                if not refreshed:
                    messagebox.showwarning("Window List", "No visible windows detected.")
                    return
                displayed_titles = refreshed
                combo["values"] = displayed_titles
                current = window_var.get()
                if current not in displayed_titles:
                    window_var.set(displayed_titles[0])

            def clear_region() -> None:
                region_state["value"] = None
                update_region_label()

            def select_region() -> None:
                selected_title = window_var.get().strip()
                if not selected_title:
                    messagebox.showwarning("Select Window", "Choose a window before selecting a region.")
                    return
                window_info = find_window_rect(selected_title)
                if window_info is None:
                    messagebox.showerror(
                        "Window Not Found", f"Unable to locate a window containing: {selected_title!r}"
                    )
                    return
                hwnd, rect = window_info
                root.withdraw()
                try:
                    bring_window_to_front(hwnd)
                    time.sleep(0.2)
                    rgb_array = capture_window(rect, hwnd=hwnd, use_printwindow=False)
                except Exception as exc:
                    root.deiconify()
                    root.attributes("-topmost", True)
                    messagebox.showerror("Capture Failed", f"Unable to capture the window: {exc}")
                    return
                else:
                    root.deiconify()
                    root.attributes("-topmost", True)

                top = tk.Toplevel(root)
                top.title("Select Capture Region")
                top.resizable(False, False)
                top.transient(root)
                top.grab_set()
                top.attributes("-topmost", True)

                img = Image.fromarray(rgb_array)
                preview_width, preview_height, preview_scale = compute_preview_dimensions(img.width, img.height)
                resample = Image.LANCZOS if preview_scale > 1.0 else Image.BILINEAR
                scaled_img = img.resize((preview_width, preview_height), resample=resample)
                photo = ImageTk.PhotoImage(image=scaled_img)

                canvas = tk.Canvas(top, width=photo.width(), height=photo.height(), cursor="cross")
                canvas.pack()
                canvas.create_image(0, 0, image=photo, anchor="nw")
                canvas.image = photo  # keep reference

                ttk.Label(
                    top,
                    text=f"Preview scale: {preview_scale * 100:.0f}%",
                    anchor="w",
                ).pack(fill="x", padx=8, pady=(0, 4))

                selection = {"start": None, "rect_id": None}

                def on_mouse_down(event) -> None:
                    selection["start"] = (event.x, event.y)
                    if selection["rect_id"] is not None:
                        canvas.delete(selection["rect_id"])
                        selection["rect_id"] = None

                def on_mouse_move(event) -> None:
                    if selection["start"] is None:
                        return
                    x0, y0 = selection["start"]
                    x1, y1 = event.x, event.y
                    coords = (x0, y0, x1, y1)
                    if selection["rect_id"] is None:
                        selection["rect_id"] = canvas.create_rectangle(*coords, outline="red", width=2)
                    else:
                        canvas.coords(selection["rect_id"], *coords)

                def on_mouse_up(event) -> None:
                    if selection["start"] is None:
                        return
                    x0, y0 = selection["start"]
                    x1, y1 = event.x, event.y
                    selection["start"] = None
                    if selection["rect_id"] is None:
                        return
                    canvas.coords(selection["rect_id"], x0, y0, x1, y1)

                def apply_selection(start_immediately: bool = False) -> None:
                    if selection["rect_id"] is None:
                        messagebox.showwarning("No Selection", "Drag to draw a region before applying.")
                        return
                    scale_x = img.width / photo.width()
                    scale_y = img.height / photo.height()
                    x0, y0, x1, y1 = canvas.coords(selection["rect_id"])
                    left = int(min(x0, x1) * scale_x)
                    top_coord = int(min(y0, y1) * scale_y)
                    right = int(max(x0, x1) * scale_x)
                    bottom = int(max(y0, y1) * scale_y)
                    width = max(1, right - left)
                    height = max(1, bottom - top_coord)
                    region = normalize_region(rect, (left, top_coord, width, height))
                    if region is None:
                        messagebox.showerror("Invalid Region", "Unable to normalize the selected region.")
                        return
                    region_state["value"] = region
                    update_region_label()
                    top.destroy()
                    if start_immediately:
                        start_capture()

                def clear_selection() -> None:
                    region_state["value"] = None
                    update_region_label()
                    if selection["rect_id"] is not None:
                        canvas.delete(selection["rect_id"])
                        selection["rect_id"] = None

                canvas.bind("<ButtonPress-1>", on_mouse_down)
                canvas.bind("<B1-Motion>", on_mouse_move)
                canvas.bind("<ButtonRelease-1>", on_mouse_up)

                button_frame = ttk.Frame(top)
                button_frame.pack(fill="x", padx=8, pady=8)
                ttk.Button(button_frame, text="Clear Selection", command=clear_selection).pack(side="left")
                ttk.Button(button_frame, text="Use Selection", command=lambda: apply_selection(False)).pack(side="right")
                ttk.Button(button_frame, text="Use & Start", command=lambda: apply_selection(True)).pack(
                    side="right", padx=(0, 8)
                )

                top.wait_window()

            def collect_preferences() -> UIPreferences:
                region_value = region_state["value"]
                selected_title = window_var.get().strip()

                return UIPreferences(
                    window_title=selected_title if selected_title else None,
                    use_gpu=bool(gpu_var.get()),
                    show_overlay=bool(overlay_var.get()),
                    show_all_text=bool(show_all_var.get()),
                    show_labels=bool(show_labels_var.get()),
                    fuzzy_cutoff=self._fuzzy_cutoff,
                    min_confidence=self._min_confidence,
                    region=tuple(region_value) if region_value else None,
                )

            def set_interactive_state(enabled: bool) -> None:
                """Enable/disable controls that must stay static during capture."""
                state = "normal" if enabled else "disabled"
                combo.configure(state=state)
                refresh_button.configure(state=state)
                region_button.configure(state=state)
                clear_region_button.configure(state=state)
                gpu_check.configure(state=state if gpu_available else "disabled")

            def start_capture() -> None:
                selected = window_var.get().strip()
                if not selected:
                    messagebox.showerror("Selection Required", "Please choose a window title before starting.")
                    return
                prefs_snapshot = collect_preferences()
                with self._lock:
                    self._data = {
                        "title": selected,
                        "use_gpu": gpu_var.get() and gpu_available,
                        "region": region_state["value"],
                        "show_all_text": show_all_var.get(),
                        "show_labels": show_labels_var.get(),
                        "fuzzy_cutoff": self._fuzzy_cutoff,
                        "min_confidence": self._min_confidence,
                    }
                    self._overlay_enabled = overlay_var.get()
                    self._show_all_text = show_all_var.get()
                    self._preferences = prefs_snapshot
                    self._paused = False
                    self._stop_requested = False
                self._start_event.set()
                start_button.config(state="disabled")
                pause_button.config(state="normal", text="Pause")
                stop_button.config(state="normal")
                set_interactive_state(False)
                root.attributes("-topmost", False)
                root.iconify()

            def save_config() -> None:
                prefs_snapshot = collect_preferences()
                try:
                    save_ui_preferences(prefs_snapshot)
                except (OSError, ValueError) as exc:
                    messagebox.showerror("Save Failed", f"Unable to save configuration:\n{exc}")
                    return
                with self._lock:
                    self._preferences = prefs_snapshot
                messagebox.showinfo("Config Saved", "Preferences saved to config/config.json.")

            def perform_toggle_pause() -> None:
                if not pause_button.winfo_exists():
                    return
                if pause_button["state"] == "disabled":
                    return
                with self._lock:
                    if self._stop_requested:
                        return
                    self._paused = not self._paused
                    paused = self._paused
                pause_button.config(text="Resume" if paused else "Pause")
                if paused:
                    root.deiconify()
                    root.attributes("-topmost", True)
                else:
                    root.attributes("-topmost", False)
                    root.iconify()

            def toggle_pause() -> None:
                perform_toggle_pause()

            def on_pause_hotkey(event) -> str:
                perform_toggle_pause()
                return "break"

            def perform_stop() -> None:
                if not stop_button.winfo_exists() or not start_button.winfo_exists():
                    return
                if stop_button["state"] == "disabled":
                    return
                with self._lock:
                    self._stop_requested = True
                    self._paused = False
                    self._overlay_enabled = False
                pause_button.config(text="Pause", state="disabled")
                start_button.config(state="normal")
                stop_button.config(state="disabled")
                set_interactive_state(True)
                root.deiconify()
                root.attributes("-topmost", True)

            def stop_capture() -> None:
                perform_stop()

            def on_stop_hotkey(event) -> str:
                perform_stop()
                return "break"

            def on_overlay_toggle() -> None:
                with self._lock:
                    self._overlay_enabled = overlay_var.get()

            def on_show_all_toggle() -> None:
                with self._lock:
                    self._show_all_text = show_all_var.get()

            def on_show_labels_toggle() -> None:
                with self._lock:
                    self._show_labels = show_labels_var.get()

            def on_close() -> None:
                with self._lock:
                    self._closed = True
                    self._overlay_enabled = False
                    self._show_all_text = False
                    self._show_labels = True
                    self._fuzzy_cutoff = 0.6
                    self._min_confidence = 0.0
                    self._data = None
                    self._stop_requested = True
                    self._paused = False
                hotkey_stop.set()
                if self._hotkey_stop_event is not None:
                    self._hotkey_stop_event.set()
                self._start_event.set()
                root.destroy()

            def hotkey_loop() -> None:
                try:
                    import time as _time
                    import win32api
                    import win32con
                except ImportError:
                    return

                last_pause_state = 0
                last_stop_state = 0
                while not hotkey_stop.is_set():
                    pause_state = win32api.GetAsyncKeyState(win32con.VK_F11)
                    stop_state = win32api.GetAsyncKeyState(win32con.VK_F12)

                    if pause_state & 0x8000 and not (last_pause_state & 0x8000):
                        try:
                            root.after(0, perform_toggle_pause)
                        except Exception:
                            pass

                    if stop_state & 0x8000 and not (last_stop_state & 0x8000):
                        try:
                            root.after(0, perform_stop)
                        except Exception:
                            pass

                    last_pause_state = pause_state
                    last_stop_state = stop_state
                    _time.sleep(0.05)

            ttk.Label(root, text="Select the target window:").pack(anchor="w", padx=16, pady=(16, 4))

            combo = ttk.Combobox(root, textvariable=window_var, values=displayed_titles, state="readonly", width=54)
            combo.pack(fill="x", padx=16)
            combo.focus_set()

            button_frame = ttk.Frame(root)
            button_frame.pack(fill="x", padx=16, pady=8)

            refresh_button = ttk.Button(button_frame, text="Refresh", command=refresh_window_list)
            refresh_button.pack(side="left")
            region_button = ttk.Button(button_frame, text="Select Region...", command=select_region)
            region_button.pack(side="right")

            region_frame = ttk.Frame(root)
            region_frame.pack(fill="x", padx=16, pady=(0, 8))
            ttk.Label(region_frame, text="Capture Region:").pack(anchor="w")
            ttk.Label(region_frame, textvariable=region_label_var).pack(anchor="w")
            clear_region_button = ttk.Button(region_frame, text="Clear Region", command=clear_region)
            clear_region_button.pack(anchor="w", pady=(4, 0))

            ttk.Separator(root, orient="horizontal").pack(fill="x", padx=16, pady=8)

            gpu_state = "normal" if gpu_available else "disabled"
            gpu_check = ttk.Checkbutton(
                root,
                text="Use GPU (CUDA)",
                variable=gpu_var,
                state=gpu_state,
            )
            gpu_check.pack(anchor="w", padx=16)

            overlay_check = ttk.Checkbutton(
                root,
                text="Show overlay",
                variable=overlay_var,
                command=on_overlay_toggle,
            )
            overlay_check.pack(anchor="w", padx=16, pady=(4, 0))
            show_all_check = ttk.Checkbutton(
                root,
                text="Show all matches (ignore filter)",
                variable=show_all_var,
                command=on_show_all_toggle,
            )
            show_all_check.pack(anchor="w", padx=16, pady=(4, 0))
            label_check = ttk.Checkbutton(
                root,
                text="Show match labels (text + confidence)",
                variable=show_labels_var,
                command=on_show_labels_toggle,
            )
            label_check.pack(anchor="w", padx=16, pady=(4, 0))

            matching_frame = ttk.LabelFrame(root, text="Matching")
            matching_frame.pack(fill="x", padx=16, pady=(8, 0))

            fuzzy_header = ttk.Frame(matching_frame)
            fuzzy_header.pack(fill="x", pady=(4, 0))
            ttk.Label(fuzzy_header, text="Fuzzy match cutoff").pack(side="left")
            ttk.Label(fuzzy_header, textvariable=fuzzy_value_var, width=6, anchor="e").pack(side="right")
            fuzzy_scale = ttk.Scale(
                matching_frame,
                from_=0.0,
                to=1.0,
                orient="horizontal",
                variable=fuzzy_var,
            )
            fuzzy_scale.pack(fill="x", padx=4)

            confidence_header = ttk.Frame(matching_frame)
            confidence_header.pack(fill="x", pady=(8, 0))
            ttk.Label(confidence_header, text="Min OCR confidence").pack(side="left")
            ttk.Label(confidence_header, textvariable=confidence_value_var, width=6, anchor="e").pack(side="right")
            confidence_scale = ttk.Scale(
                matching_frame,
                from_=0.0,
                to=1.0,
                orient="horizontal",
                variable=confidence_var,
            )
            confidence_scale.pack(fill="x", padx=4, pady=(0, 4))

            action_frame = ttk.Frame(root)
            action_frame.pack(fill="x", padx=16, pady=16)
            stop_button = ttk.Button(action_frame, text="Stop", command=stop_capture, state="disabled")
            stop_button.pack(side="left")
            pause_button = ttk.Button(action_frame, text="Pause", command=toggle_pause, state="disabled")
            pause_button.pack(side="left", padx=(8, 0))
            start_button = ttk.Button(action_frame, text="Start Capture", command=start_capture)
            start_button.pack(side="right", padx=(0, 8))

            set_interactive_state(True)
            save_button = ttk.Button(action_frame, text="Save Config", command=save_config)
            save_button.pack(side="right")

            root.bind("<F11>", on_pause_hotkey)
            root.bind("<F12>", on_stop_hotkey)

            self._hotkey_thread = threading.Thread(target=hotkey_loop, daemon=True)
            self._hotkey_thread.start()

            root.protocol("WM_DELETE_WINDOW", on_close)
            self._root = root
            try:
                root.mainloop()
            finally:
                with self._lock:
                    if not self._closed:
                        self._closed = True
                self._start_event.set()

        self._root = None
        self._thread = threading.Thread(target=run_ui, daemon=True)
        self._thread.start()

    def wait_for_start(self) -> Optional[Dict[str, object]]:
        while True:
            triggered = self._start_event.wait(timeout=0.1)
            with self._lock:
                if self._closed:
                    if triggered:
                        self._start_event.clear()
                    return None
                if triggered:
                    data = self._data.copy() if self._data is not None else None
                    self._start_event.clear()
                    return data

    @property
    def overlay_enabled(self) -> bool:
        with self._lock:
            return self._overlay_enabled

    @property
    def show_all_text(self) -> bool:
        with self._lock:
            return self._show_all_text

    @property
    def show_labels(self) -> bool:
        with self._lock:
            return self._show_labels

    @property
    def fuzzy_cutoff(self) -> float:
        with self._lock:
            return self._fuzzy_cutoff

    @property
    def min_confidence(self) -> float:
        with self._lock:
            return self._min_confidence

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop_requested = True
            self._paused = False
        if self._hotkey_stop_event is not None:
            self._hotkey_stop_event.set()
        if self._root is not None:
            try:
                self._root.after(0, self._root.destroy)
            except Exception:
                pass
        self._start_event.set()
