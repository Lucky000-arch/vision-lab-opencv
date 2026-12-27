import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

class ImageFilterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Filtering and Enhancement Tool")
        self.root.geometry("900x600")
        self.original = None
        self.result = None
        self.tk_orig = None
        self.tk_res = None
        self.sliders = {}

        tk.Label(root, text="Image Filtering and Enhancement Tool", font=("Arial", 16, "bold")).pack(pady=8)

        btn_frame = tk.Frame(root)
        btn_frame.pack()
        tk.Button(btn_frame, text="Open Image", command=self.open_image, width=15).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Save Result", command=self.save_image, width=15).pack(side="left", padx=5)

        body = tk.Frame(root)
        body.pack(fill="both", expand=True, padx=10, pady=5)

        left = tk.LabelFrame(body, text="Filter Options", width=220, padx=8, pady=5)
        left.pack(side="left", fill="y", padx=(0, 5))
        left.pack_propagate(False)

        self.filter_var = tk.StringVar(value="gaussian")
        filters = [("Gaussian Blur", "gaussian"), ("Median Blur", "median"),
                    ("Bilateral Filter", "bilateral"), ("Sobel Edge Detection", "sobel"),
                    ("Canny Edge Detection", "canny"), ("Contrast Adjustment", "contrast"),
                    ("CLAHE Enhancement", "clahe")]
        for text, val in filters:
            tk.Radiobutton(left, text=text, variable=self.filter_var, value=val,
                           anchor="w", command=self.update_params).pack(fill="x")

        self.param_frame = tk.LabelFrame(left, text="Parameters", padx=5, pady=5)
        self.param_frame.pack(fill="x", pady=8)

        tk.Button(left, text="Apply Filter", command=self.apply_filter, bg="#4CAF50",
                  fg="white", font=("Arial", 11, "bold")).pack(fill="x", pady=5)

        right = tk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        tk.Label(right, text="Original").pack(side="left", expand=True, anchor="n")
        tk.Label(right, text="Result").pack(side="right", expand=True, anchor="n")

        canvas_frame = tk.Frame(right)
        canvas_frame.pack(fill="both", expand=True)
        self.c1 = tk.Canvas(canvas_frame, bg="#f0f0f0", relief="sunken", bd=1)
        self.c1.pack(side="left", fill="both", expand=True, padx=2)
        self.c2 = tk.Canvas(canvas_frame, bg="#f0f0f0", relief="sunken", bd=1)
        self.c2.pack(side="right", fill="both", expand=True, padx=2)

        self.status = tk.Label(root, text="Ready", anchor="w", relief="sunken", bd=1)
        self.status.pack(fill="x", side="bottom")
        self.update_params()

    def update_params(self):
        for w in self.param_frame.winfo_children(): w.destroy()
        self.sliders = {}
        params = {"gaussian": [("Kernel", 1, 51, 15), ("Sigma", 0, 150, 0)],
                  "median": [("Kernel", 1, 51, 15)],
                  "bilateral": [("Diameter", 1, 50, 15), ("SigmaColor", 10, 200, 75), ("SigmaSpace", 10, 200, 75)],
                  "sobel": [("Kernel", 1, 7, 3)],
                  "canny": [("LowThresh", 0, 500, 100), ("HighThresh", 0, 500, 200)],
                  "contrast": [("Alpha_x10", 1, 50, 15), ("Beta", -150, 150, 0)],
                  "clahe": [("Clip_x10", 5, 100, 20), ("TileSize", 2, 16, 8)]}
        for name, lo, hi, default in params.get(self.filter_var.get(), []):
            var = tk.IntVar(value=default)
            lbl = tk.Label(self.param_frame, text=f"{name}: {default}", anchor="w")
            lbl.pack(fill="x")
            tk.Scale(self.param_frame, from_=lo, to=hi, variable=var, orient="horizontal",
                     showvalue=False, command=lambda v, l=lbl, n=name: l.config(text=f"{n}: {v}")).pack(fill="x")
            self.sliders[name] = var

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path: return
        self.original = cv2.imread(path)
        if self.original is None: messagebox.showerror("Error", "Cannot read image"); return
        self.result = None
        self.show(self.c1, self.original, "o")
        self.c2.delete("all")
        self.status.config(text=f"Loaded: {os.path.basename(path)} ({self.original.shape[1]}x{self.original.shape[0]})")

    def show(self, canvas, img, tag):
        canvas.delete("all")
        h, w = img.shape[:2]
        cw, ch = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 300)
        scale = min(cw / w, ch / h, 1.0)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        tk_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor="center")
        if tag == "o": self.tk_orig = tk_img
        else: self.tk_res = tk_img

    def g(self, n): return self.sliders[n].get()
    def odd(self, v): return v if v % 2 == 1 else v + 1

    def apply_filter(self):
        if self.original is None: messagebox.showwarning("Warning", "Open an image first"); return
        img = self.original.copy()
        f = self.filter_var.get()
        if f == "gaussian":
            k = self.odd(self.g("Kernel"))
            result = cv2.GaussianBlur(img, (k, k), self.g("Sigma"))
        elif f == "median":
            result = cv2.medianBlur(img, self.odd(self.g("Kernel")))
        elif f == "bilateral":
            result = cv2.bilateralFilter(img, self.g("Diameter"), self.g("SigmaColor"), self.g("SigmaSpace"))
        elif f == "sobel":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            k = self.odd(self.g("Kernel"))
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
            result = cv2.cvtColor(np.uint8(np.clip(cv2.magnitude(sx, sy), 0, 255)), cv2.COLOR_GRAY2BGR)
        elif f == "canny":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            result = cv2.cvtColor(cv2.Canny(gray, self.g("LowThresh"), self.g("HighThresh")), cv2.COLOR_GRAY2BGR)
        elif f == "contrast":
            result = cv2.convertScaleAbs(img, alpha=self.g("Alpha_x10") / 10.0, beta=self.g("Beta"))
        elif f == "clahe":
            l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
            cl = cv2.createCLAHE(clipLimit=self.g("Clip_x10") / 10.0, tileGridSize=(self.g("TileSize"),) * 2)
            result = cv2.cvtColor(cv2.merge((cl.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        self.result = result
        self.show(self.c2, result, "r")
        self.status.config(text=f"Applied: {self.filter_var.get()}")

    def save_image(self):
        if self.result is None: messagebox.showwarning("Warning", "Apply a filter first"); return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path: cv2.imwrite(path, self.result); self.status.config(text=f"Saved: {os.path.basename(path)}")

if __name__ == "__main__":
    root = tk.Tk()
    ImageFilterApp(root)
    root.mainloop()