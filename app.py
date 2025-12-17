import os
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageEnhance, ImageFilter

from histogram_processing import ImageAndHistogram

SUPPORTED_TYPES = [
    ("Зображення", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff;*.tif;*.gif;*.webp"),
    ("Усі файли", "*.*"),
]


class HistogramEnhancerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Покращення зображень (гістограма + корекції)")
        self.root.geometry("1200x720")
        self.root.minsize(1000, 620)

        # стиль (ttk)
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except Exception:
            style.theme_use("clam")

        style.configure("Title.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Info.TLabel", font=("Segoe UI", 10))
        style.configure("Status.TLabel", font=("Segoe UI", 9))

        self.proc = ImageAndHistogram()

        self.original_bgr = None
        self.result_bgr = None
        self.original_path = None

        self.preview_max = (520, 520)

        # головний контейнер
        main = ttk.Frame(root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(main)
        header.pack(fill=tk.X)

        ttk.Label(header, text="Редактор зображень", style="Title.TLabel").pack(side=tk.LEFT)
        self.status = tk.StringVar(value="Готово. Відкрий зображення для старту.")
        ttk.Label(header, textvariable=self.status, style="Status.TLabel").pack(side=tk.RIGHT)

        ttk.Separator(main).pack(fill=tk.X, pady=10)

        # панель керування
        controls = ttk.Frame(main)
        controls.pack(fill=tk.X)

        # кнопки
        btns = ttk.Frame(controls)
        btns.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(btns, text="Відкрити…", command=self.open_image).pack(fill=tk.X, pady=2)
        ttk.Button(btns, text="Застосувати", command=self.apply).pack(fill=tk.X, pady=2)
        ttk.Button(btns, text="Зберегти як…", command=self.save_as).pack(fill=tk.X, pady=2)

        # налаштування
        settings = ttk.Frame(controls)
        settings.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(12, 0))

        # ряд 1: слайдери
        row1 = ttk.Frame(settings)
        row1.pack(fill=tk.X)

        self.brightness = tk.DoubleVar(value=1.0)
        self.saturation = tk.DoubleVar(value=1.0)
        self.sharpen = tk.DoubleVar(value=0.0)

        self._slider_block(row1, "Яскравість", self.brightness, 0.4, 2.2, 0.05).pack(side=tk.LEFT, padx=(0, 12))
        self._slider_block(row1, "Насиченість", self.saturation, 0.0, 2.2, 0.05).pack(side=tk.LEFT, padx=(0, 12))
        self._slider_block(row1, "Різкість", self.sharpen, 0.0, 5.0, 0.1).pack(side=tk.LEFT, padx=(0, 12))

        # ряд 2: еквалізація + метрики + ширина
        row2 = ttk.Frame(settings)
        row2.pack(fill=tk.X, pady=(10, 0))

        self.use_hist_eq = tk.BooleanVar(value=True)
        self.show_metrics = tk.BooleanVar(value=True)
        self.hist_eq_mode = tk.StringVar(value="авто")

        eq_box = ttk.LabelFrame(row2, text="Еквалізація гістограми")
        eq_box.pack(side=tk.LEFT, padx=(0, 12), pady=2)

        ttk.Checkbutton(eq_box, text="Увімкнути", variable=self.use_hist_eq).pack(anchor="w", padx=8, pady=(6, 2))

        modes = ttk.Frame(eq_box)
        modes.pack(anchor="w", padx=8, pady=(0, 6))
        ttk.Radiobutton(modes, text="Авто", variable=self.hist_eq_mode, value="авто").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(modes, text="Сіре", variable=self.hist_eq_mode, value="сіре").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(modes, text="Кольорове (Y)", variable=self.hist_eq_mode, value="кольорове").pack(side=tk.LEFT)

        misc_box = ttk.LabelFrame(row2, text="Додатково")
        misc_box.pack(side=tk.LEFT, padx=(0, 12), pady=2)

        ttk.Checkbutton(misc_box, text="Показувати ентропію та RMS", variable=self.show_metrics).pack(
            anchor="w", padx=8, pady=(6, 6)
        )

        resize_box = ttk.LabelFrame(row2, text="Масштаб (необов’язково)")
        resize_box.pack(side=tk.LEFT, pady=2)

        ttk.Label(resize_box, text="Макс. ширина (px), 0 — без змін:").pack(anchor="w", padx=8, pady=(6, 2))
        self.max_width = ttk.Entry(resize_box, width=10)
        self.max_width.insert(0, "0")
        self.max_width.pack(anchor="w", padx=8, pady=(0, 6))

        # метрики
        self.metrics_text = tk.StringVar(value="")
        ttk.Label(main, textvariable=self.metrics_text, style="Info.TLabel").pack(fill=tk.X, pady=(10, 0))

        ttk.Separator(main).pack(fill=tk.X, pady=10)

        # прев’ю
        previews = ttk.Frame(main)
        previews.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(previews, text="Оригінал")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        right = ttk.LabelFrame(previews, text="Результат")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.orig_label = ttk.Label(left, text="Немає зображення\nНатисни “Відкрити…”", anchor="center", justify="center")
        self.orig_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.res_label = ttk.Label(right, text="Немає результату", anchor="center", justify="center")
        self.res_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self._orig_photo = None
        self._res_photo = None

    def _slider_block(self, parent, title, var, frm, to, step):
        box = ttk.LabelFrame(parent, text=title)
        scale = ttk.Scale(box, variable=var, from_=frm, to=to, orient=tk.HORIZONTAL)
        scale.pack(fill=tk.X, padx=10, pady=(10, 2))

        value_lbl = ttk.Label(box, text=f"{var.get():.2f}")
        value_lbl.pack(anchor="e", padx=10, pady=(0, 8))

        def on_change(_):
            value_lbl.config(text=f"{var.get():.2f}")

        scale.configure(command=on_change)
        box.configure(width=240)
        return box

    @staticmethod
    def _cv2_read_any(path: str) -> np.ndarray:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    @staticmethod
    def _bgr_to_pil_rgb(img_bgr: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @staticmethod
    def _pil_rgb_to_bgr(img_pil: Image.Image) -> np.ndarray:
        rgb = np.array(img_pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _update_preview(self, label: ttk.Label, pil_img: Image.Image, which: str):
        img = pil_img.copy()
        img.thumbnail(self.preview_max, Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        label.configure(image=photo, text="")
        if which == "orig":
            self._orig_photo = photo
        else:
            self._res_photo = photo

    def open_image(self):
        path = filedialog.askopenfilename(title="Вибери зображення", filetypes=SUPPORTED_TYPES)
        if not path:
            return

        try:
            img_bgr = self._cv2_read_any(path)
            if img_bgr is None:
                raise ValueError("Не вдалося декодувати файл (можливо, формат пошкоджений).")
        except Exception as e:
            messagebox.showerror("Помилка відкриття", f"Не можу відкрити зображення:\n{e}")
            return

        self.original_bgr = img_bgr
        self.original_path = path
        self.metrics_text.set("")
        self.status.set(f"Відкрито: {os.path.basename(path)}  |  {img_bgr.shape[1]}×{img_bgr.shape[0]} px")

        self._update_preview(self.orig_label, self._bgr_to_pil_rgb(img_bgr), "orig")
        self.apply()

    def apply(self):
        if self.original_bgr is None:
            messagebox.showinfo("Немає зображення", "Спочатку відкрий зображення.")
            return

        img_bgr = self.original_bgr.copy()

        # масштаб за шириною (опціонально)
        try:
            w = int(self.max_width.get().strip() or "0")
        except Exception:
            w = 0
        if w > 0 and w < img_bgr.shape[1]:
            h = int(img_bgr.shape[0] * (w / img_bgr.shape[1]))
            img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)

        # PIL-корекції
        pil = self._bgr_to_pil_rgb(img_bgr)

        b = max(0.0, float(self.brightness.get()))
        if abs(b - 1.0) > 1e-9:
            pil = ImageEnhance.Brightness(pil).enhance(b)

        s = max(0.0, float(self.saturation.get()))
        if abs(s - 1.0) > 1e-9:
            pil = ImageEnhance.Color(pil).enhance(s)

        sh = float(self.sharpen.get())
        if sh > 0:
            percent = int(min(500, max(10, sh * 60)))
            pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=percent, threshold=3))

        img_bgr2 = self._pil_rgb_to_bgr(pil)

        # еквалізація гістограми
        if self.use_hist_eq.get():
            mode = self.hist_eq_mode.get()
            try:
                if mode == "сіре":
                    g = self.proc.to_gray(img_bgr2)
                    g_eq, _ = self.proc.equalize_gray(g)
                    img_bgr2 = cv2.cvtColor(g_eq, cv2.COLOR_GRAY2BGR)
                elif mode == "кольорове":
                    img_bgr2, _ = self.proc.equalize_color_bgr(img_bgr2)
                else:
                    # авто: якщо майже grayscale — робимо сіре, інакше Y-еквалізацію
                    bch, gch, rch = cv2.split(img_bgr2)
                    if np.mean(np.abs(bch.astype(np.int16) - gch.astype(np.int16))) < 2 and \
                       np.mean(np.abs(gch.astype(np.int16) - rch.astype(np.int16))) < 2:
                        g = self.proc.to_gray(img_bgr2)
                        g_eq, _ = self.proc.equalize_gray(g)
                        img_bgr2 = cv2.cvtColor(g_eq, cv2.COLOR_GRAY2BGR)
                    else:
                        img_bgr2, _ = self.proc.equalize_color_bgr(img_bgr2)
            except Exception as e:
                messagebox.showerror("Помилка еквалізації", f"Не вдалося виконати еквалізацію:\n{e}")
                return

        self.result_bgr = img_bgr2
        self._update_preview(self.res_label, self._bgr_to_pil_rgb(img_bgr2), "res")

        # метрики
        if self.show_metrics.get():
            try:
                m = self.proc.metrics(self.original_bgr, self.result_bgr)
                self.metrics_text.set(
                    f"Ентропія до: {m['entropy_before']:.4f}    "
                    f"Ентропія після: {m['entropy_after']:.4f}    "
                    f"RMS(гістограм): {m['rms_hist']:.4f}"
                )
            except Exception:
                self.metrics_text.set("")
        else:
            self.metrics_text.set("")

        self.status.set("Застосовано налаштування. Можеш зберегти результат.")

    def save_as(self):
        if self.result_bgr is None:
            messagebox.showinfo("Немає результату", "Спочатку натисни “Застосувати” або відкрий зображення.")
            return

        base = "результат"
        if self.original_path:
            base = os.path.splitext(os.path.basename(self.original_path))[0] + "_оброблено"

        path = filedialog.asksaveasfilename(
            title="Зберегти зображення як…",
            defaultextension=".png",
            initialfile=base + ".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg;*.jpeg"),
                ("BMP", "*.bmp"),
                ("TIFF", "*.tiff;*.tif"),
                ("Усі файли", "*.*"),
            ],
        )
        if not path:
            return

        ext = os.path.splitext(path)[1].lower()

        try:
            if ext in [".jpg", ".jpeg"]:
                ok, buf = cv2.imencode(".jpg", self.result_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            elif ext == ".bmp":
                ok, buf = cv2.imencode(".bmp", self.result_bgr)
            elif ext in [".tif", ".tiff"]:
                ok, buf = cv2.imencode(".tiff", self.result_bgr)
            else:
                ok, buf = cv2.imencode(".png", self.result_bgr)

            if not ok:
                raise RuntimeError("Не вдалося закодувати зображення для збереження.")

            with open(path, "wb") as f:
                f.write(buf.tobytes())

            self.status.set(f"Збережено: {os.path.basename(path)}")
            messagebox.showinfo("Готово", f"Зображення збережено:\n{path}")
        except Exception as e:
            messagebox.showerror("Помилка збереження", f"Не можу зберегти файл:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = HistogramEnhancerApp(root)
    root.mainloop()
