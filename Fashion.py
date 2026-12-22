"""Tkinter interface: choose a style and season to generate an outfit."""
import json
import tkinter as tk
from tkinter import ttk, messagebox

from PIL import Image, ImageOps, ImageTk
from config import PROCESSED, METRICS
from outfit_generator import STYLES, SEASONS, load_catalog, generate_outfit

BG = "#F5F2ED"
INK = "#272C2A"
GREEN = "#31594C"
MUTED = "#65716B"


class FashionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Fashion Item Generator")
        self.geometry("900x600")
        self.minsize(760, 530)
        self.configure(bg=BG)
        self.style = tk.StringVar(value="Casual")
        self.season = tk.StringVar(value="Autumn")
        self.catalog = []
        self.photos = []
        self.build_ui()
        self.reload_catalog()

    def build_ui(self):
        ttk.Style(self).theme_use("clam")
        theme = ttk.Style(self)
        theme.configure("Generate.TButton", font=("Segoe UI", 11, "bold"),
                        background=GREEN, foreground="white", padding=(16, 11))
        theme.map("Generate.TButton", background=[("active", "#244639")])
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=32, pady=(27, 8))
        tk.Label(head, text="Fashion Item Generator", font=("Segoe UI", 25, "bold"),
                 bg=BG, fg=INK).pack(anchor="w")
        tk.Label(head, text="MobileNetV3  •  Fashionpedia",
                 font=("Segoe UI", 11), bg=BG, fg=MUTED).pack(anchor="w")
        controls = tk.Frame(self, bg=BG)
        controls.pack(fill="x", padx=32, pady=(13, 20))
        for column, (label, var, options) in enumerate([
            ("STYLE", self.style, STYLES), ("SEASON", self.season, SEASONS)
        ]):
            area = tk.Frame(controls, bg=BG)
            area.grid(row=0, column=column, sticky="ew", padx=(0, 15))
            controls.columnconfigure(column, weight=1)
            tk.Label(area, text=label, bg=BG, fg=MUTED,
                     font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 4))
            ttk.Combobox(area, textvariable=var, values=options, state="readonly",
                         font=("Segoe UI", 12)).pack(fill="x")
        ttk.Button(controls, text="Generate outfit", style="Generate.TButton",
                   command=self.generate).grid(row=0, column=2, sticky="s")
        self.heading = tk.Label(self, text="Your outfit", font=("Segoe UI", 17, "bold"),
                                bg=BG, fg=INK)
        self.heading.pack(anchor="w", padx=32)
        self.cards = tk.Frame(self, bg=BG)
        self.cards.pack(fill="both", expand=True, padx=29, pady=10)
        self.status = tk.StringVar()
        tk.Label(self, textvariable=self.status, font=("Segoe UI", 10), bg=BG, fg=MUTED,
                 wraplength=800, justify="left").pack(anchor="w", padx=32, pady=(0, 4))
        footer = tk.Frame(self, bg=BG)
        footer.pack(fill="x", padx=32, pady=(0, 17))
        tk.Label(footer, text="Style and season: category-based rules • Confidence: model softmax score",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left")
        ttk.Button(footer, text="Reload catalog", command=self.reload_catalog).pack(side="right")

    def reload_catalog(self):
        try:
            self.catalog = load_catalog()
            self.generate()
        except (OSError, ValueError, KeyError) as error:
            self.catalog = []
            self.clear_cards()
            self.status.set(str(error))
            self.heading.config(text="Setup required")

    def clear_cards(self):
        for widget in self.cards.winfo_children():
            widget.destroy()
        self.photos = []
        for column in range(4):
            self.cards.columnconfigure(column, weight=0, uniform="")

    def generate(self):
        if not self.catalog:
            messagebox.showwarning("No trained catalog",
                                   "Run preprocess_dataset.py, then train_model.py.")
            return
        outfit = generate_outfit(self.catalog, self.style.get(), self.season.get())
        self.clear_cards()
        self.heading.config(text=f"{self.style.get()} / {self.season.get()}")
        missing = 0
        for column, (slot, item) in enumerate(outfit):
            self.cards.columnconfigure(column, weight=1, uniform="cards")
            card = tk.Frame(self.cards, bg="white", highlightthickness=1,
                            highlightbackground="#DEDCD5", padx=12, pady=12)
            card.grid(row=0, column=column, sticky="nsew", padx=3)
            tk.Label(card, text=slot.upper(), bg="white", fg=MUTED,
                     font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 8))
            if item is None:
                missing += 1
                tk.Label(card, text="No matching\nitem", bg="white", fg=MUTED,
                         font=("Segoe UI", 12), pady=45).pack(expand=True)
                continue
            try:
                with Image.open(PROCESSED / item["path"]) as image:
                    display = ImageOps.contain(image.convert("RGB"), (155, 175))
                photo = ImageTk.PhotoImage(display)
                self.photos.append(photo)
                tk.Label(card, image=photo, bg="white").pack(pady=(0, 10))
            except OSError:
                tk.Label(card, text="Image unavailable", bg="white").pack(pady=25)
            tk.Label(card, text=item["prediction"], bg="white", fg=INK,
                     font=("Segoe UI", 14, "bold")).pack(anchor="w")
            tk.Label(card, text=f"Model score: {item['confidence']:.0%}", bg="white",
                     fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w")
        self.cards.rowconfigure(0, weight=1)
        accuracy = ""
        try:
            history = json.loads(METRICS.read_text(encoding="utf-8"))
            accuracy = f" • Best validation accuracy: {max(r['val_accuracy'] for r in history):.1%}"
        except (OSError, ValueError, KeyError):
            pass
        self.status.set(f"Catalog: {len(self.catalog)} classified crops{accuracy}"
                        + (f" • {missing} unavailable slot(s)." if missing else ""))


if __name__ == "__main__":
    FashionApp().mainloop()
