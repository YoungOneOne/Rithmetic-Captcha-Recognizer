"""Small Tkinter application for labeling raw or misclassified PNG files."""

import argparse
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk

from .config import HARD_DATA_DIR
from .data import normalize_label, validate_label


class LabelTool:
    def __init__(self, root: tk.Tk, directory: Path):
        self.root = root
        self.directory = directory.resolve()
        self.images: list[Path] = []
        root.title("Arithmetic CAPTCHA label tool")
        root.geometry("420x250")
        root.resizable(False, False)
        tk.Label(root, text=str(self.directory), wraplength=390).pack(pady=8)
        self.canvas = tk.Canvas(root, width=260, height=84, bg="lightgray")
        self.canvas.pack()
        self.status = tk.Label(root)
        self.status.pack(pady=5)
        self.entry = tk.Entry(root, font=("Arial", 18), justify="center")
        self.entry.pack()
        self.entry.bind("<Return>", self.save)
        self.refresh()

    def refresh(self):
        self.images = [
            path
            for path in sorted(self.directory.glob("*.png"))
            if "_" not in path.name or "__W__" in path.name
        ]
        self.entry.delete(0, tk.END)
        if not self.images:
            self.status.config(text="All images are labeled.", fg="green")
            self.canvas.delete("all")
            return
        path = self.images[0]
        with Image.open(path) as source:
            image = source.convert("RGB").resize((260, 84))
        photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.canvas.image = photo
        self.status.config(text=f"Remaining: {len(self.images)} | {path.name}")
        if "__W__" in path.name:
            self.entry.insert(0, path.name.split("__W__", 1)[0].replace("x", "*"))
        self.entry.focus_set()

    def save(self, _event=None):
        if not self.images:
            return
        label = normalize_label(self.entry.get())
        try:
            validate_label(label)
        except ValueError as exc:
            messagebox.showerror("Invalid label", str(exc))
            return
        source = self.images[0]
        image_id = source.name.split("__W__", 1)[1] if "__W__" in source.name else source.name
        destination = source.with_name(f"{label}_{image_id}")
        if destination.exists() and source != destination:
            messagebox.showerror("Rename failed", f"File already exists: {destination.name}")
            return
        os.rename(source, destination)
        self.refresh()


def main() -> int:
    parser = argparse.ArgumentParser(description="Label arithmetic CAPTCHA PNG files")
    parser.add_argument("directory", nargs="?", type=Path, default=HARD_DATA_DIR)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    LabelTool(root, args.directory)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
