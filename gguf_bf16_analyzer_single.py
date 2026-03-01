#!/usr/bin/env python3
"""
GGUF BF16 Analyzer — AMD Strix Halo / Vulkan Kompatibilitätsprüfer
Erkennt BF16-Tensoren in GGUF-Dateien, die auf gfx1151 emuliert werden müssen.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import struct
import os
import threading
from collections import Counter

# ── GGUF Konstanten ────────────────────────────────────────────────────────────
GGUF_MAGIC = 0x46554747
BF16_TYPE_ID = 30

TENSOR_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q4_K_M",
    13: "Q5_K_M", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16",
}

# KV value type → (format_char, size) for struct.unpack
KV_FIXED_TYPES = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}

# ── GGUF Parser ────────────────────────────────────────────────────────────────
class GGUFParser:
    def __init__(self, path, progress_cb=None, log_cb=None):
        self.path = path
        self.progress_cb = progress_cb or (lambda p, m: None)
        self.log_cb = log_cb or (lambda m: None)

    def _read(self, f, fmt):
        size = struct.calcsize(fmt)
        data = f.read(size)
        if len(data) < size:
            raise EOFError("Unerwartetes Dateiende")
        return struct.unpack(fmt, data)[0]

    def _read_u8(self, f): return self._read(f, "<B")
    def _read_u32(self, f): return self._read(f, "<I")
    def _read_u64(self, f): return self._read(f, "<Q")

    def _read_string(self, f):
        length = self._read_u64(f)
        if length > 1_000_000:
            raise ValueError(f"String zu lang: {length}")
        return f.read(length).decode("utf-8", errors="replace")

    def _skip_value(self, f, vtype):
        if vtype in KV_FIXED_TYPES:
            fmt, size = KV_FIXED_TYPES[vtype]
            f.read(size)
        elif vtype == 8:  # STRING
            length = self._read_u64(f)
            f.read(length)
        elif vtype == 9:  # ARRAY
            elem_type = self._read_u32(f)
            count = self._read_u64(f)
            for _ in range(count):
                self._skip_value(f, elem_type)
        else:
            raise ValueError(f"Unbekannter KV-Typ: {vtype}")

    def parse(self):
        file_size = os.path.getsize(self.path)

        with open(self.path, "rb") as f:
            magic = self._read_u32(f)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Kein gültiges GGUF-File (Magic: 0x{magic:08X})")

            version = self._read_u32(f)
            n_tensors = self._read_u64(f)
            n_kv = self._read_u64(f)

            self.progress_cb(5, f"GGUF v{version} · {n_tensors} Tensoren · {n_kv} KV-Einträge")

            # KV-Pairs überspringen
            for i in range(n_kv):
                self._read_string(f)   # key
                vtype = self._read_u32(f)
                self._skip_value(f, vtype)
                if i % 50 == 0:
                    self.progress_cb(5 + int(i / n_kv * 45), f"KV-Einträge: {i}/{n_kv}")

            self.progress_cb(55, "Lese Tensor-Metadaten…")

            tensors = []
            for i in range(n_tensors):
                name = self._read_string(f)
                n_dims = self._read_u32(f)
                dims = [self._read_u64(f) for _ in range(n_dims)]
                ttype = self._read_u32(f)
                _offset = self._read_u64(f)
                tensors.append({"name": name, "type": ttype, "dims": dims})
                if i % 200 == 0:
                    self.progress_cb(55 + int(i / n_tensors * 43), f"Tensoren: {i}/{n_tensors}")

        self.progress_cb(100, "Analyse abgeschlossen.")
        return {"version": version, "n_tensors": n_tensors, "tensors": tensors, "file_size": file_size}


# ── GUI ────────────────────────────────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GGUF BF16 Analyzer — AMD Strix Halo")
        self.geometry("820x680")
        self.minsize(700, 500)
        self.configure(bg="#0a0c10")
        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        self.BG       = "#0a0c10"
        self.SURFACE  = "#111318"
        self.BORDER   = "#1e2229"
        self.ACCENT   = "#00e5ff"
        self.WARN     = "#ff6b35"
        self.OK       = "#39ff14"
        self.TEXT     = "#c8d0e0"
        self.MUTED    = "#556070"
        self.BRIGHT   = "#e8f0ff"

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor=self.BORDER,
                        background=self.ACCENT, thickness=4, borderwidth=0)
        style.configure("Treeview",
                        background=self.SURFACE, foreground=self.TEXT,
                        fieldbackground=self.SURFACE, borderwidth=0,
                        rowheight=26, font=("Courier New", 10))
        style.configure("Treeview.Heading",
                        background=self.BORDER, foreground=self.ACCENT,
                        font=("Courier New", 10, "bold"), borderwidth=0)
        style.map("Treeview", background=[("selected", "#1a2535")])

    def _label(self, parent, text, size=10, color=None, bold=False, **kw):
        weight = "bold" if bold else "normal"
        kw.setdefault("bg", self.BG)
        kw.setdefault("fg", color or self.TEXT)
        return tk.Label(parent, text=text,
                        font=("Courier New", size, weight), **kw)

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg="#0d1018", height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="⬡ GGUF BF16 Analyzer",
                 bg="#0d1018", fg=self.BRIGHT,
                 font=("Courier New", 14, "bold")).pack(side="left", padx=20, pady=14)
        tk.Label(hdr, text="AMD Strix Halo · Vulkan Compat Check",
                 bg="#0d1018", fg=self.MUTED,
                 font=("Courier New", 9)).pack(side="right", padx=20)

        # Separator
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")

        # Main frame
        main = tk.Frame(self, bg=self.BG)
        main.pack(fill="both", expand=True, padx=24, pady=20)

        # Drop / pick area
        pick_frame = tk.Frame(main, bg=self.SURFACE,
                              highlightbackground=self.BORDER,
                              highlightthickness=1)
        pick_frame.pack(fill="x", pady=(0, 16))

        tk.Label(pick_frame, text="⬡", bg=self.SURFACE,
                 fg=self.ACCENT, font=("Courier New", 28)).pack(pady=(18, 4))
        self._label(pick_frame, "GGUF-Datei wählen",
                    size=13, color=self.BRIGHT, bold=True,
                    bg=self.SURFACE).pack()
        self._label(pick_frame, "Tensor-Metadaten werden lokal analysiert · keine Daten werden übertragen",
                    size=9, color=self.MUTED, bg=self.SURFACE).pack(pady=(2, 12))

        btn = tk.Button(pick_frame, text="  DATEI ÖFFNEN  ",
                        bg=self.BG, fg=self.ACCENT,
                        activebackground=self.SURFACE, activeforeground=self.ACCENT,
                        font=("Courier New", 10, "bold"),
                        relief="flat", bd=0, cursor="hand2",
                        highlightbackground=self.ACCENT, highlightthickness=1,
                        command=self._pick_file)
        btn.pack(pady=(0, 18))

        # Progress
        self.prog_var = tk.DoubleVar()
        self.prog_bar = ttk.Progressbar(main, variable=self.prog_var,
                                        maximum=100, style="TProgressbar")
        self.prog_bar.pack(fill="x", pady=(0, 4))

        self.prog_label = tk.Label(main, text="", bg=self.BG, fg=self.MUTED,
                                   font=("Courier New", 9), anchor="w")
        self.prog_label.pack(fill="x", pady=(0, 16))

        # Results notebook
        self.nb = ttk.Notebook(main)

        # Tab 1: Übersicht
        self.tab_overview = tk.Frame(self.nb, bg=self.BG)
        self.nb.add(self.tab_overview, text=" ÜBERSICHT ")

        # Tab 2: Tensor-Typen
        self.tab_types = tk.Frame(self.nb, bg=self.BG)
        self.nb.add(self.tab_types, text=" TENSOR-TYPEN ")

        # Tab 3: BF16 Liste
        self.tab_bf16 = tk.Frame(self.nb, bg=self.BG)
        self.nb.add(self.tab_bf16, text=" BF16 TENSOREN ")

        # Tab 4: Empfehlungen
        self.tab_recs = tk.Frame(self.nb, bg=self.BG)
        self.nb.add(self.tab_recs, text=" EMPFEHLUNGEN ")

        style = ttk.Style()
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=self.SURFACE,
                        foreground=self.MUTED, font=("Courier New", 9, "bold"),
                        padding=(12, 6))
        style.map("TNotebook.Tab",
                  background=[("selected", self.BG)],
                  foreground=[("selected", self.ACCENT)])

        # Footer
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")
        tk.Label(self, text="BF16 Type-ID = 30  ·  Nur Metadaten werden gelesen",
                 bg=self.BG, fg=self.MUTED,
                 font=("Courier New", 8)).pack(pady=6)

    def _pick_file(self):
        path = filedialog.askopenfilename(
            title="GGUF-Datei auswählen",
            filetypes=[("GGUF-Dateien", "*.gguf"), ("Alle Dateien", "*.*")]
        )
        if path:
            self._start_analysis(path)

    def _start_analysis(self, path):
        self._clear_results()
        self.prog_var.set(0)
        self.prog_label.config(text=f"Analysiere: {os.path.basename(path)}")

        def run():
            try:
                parser = GGUFParser(path,
                    progress_cb=lambda p, m: self.after(0, self._update_progress, p, m),
                    log_cb=lambda m: self.after(0, self._update_progress, None, m))
                result = parser.parse()
                self.after(0, self._show_results, path, result)
            except Exception as e:
                self.after(0, messagebox.showerror, "Fehler", str(e))

        threading.Thread(target=run, daemon=True).start()

    def _update_progress(self, pct, msg):
        if pct is not None:
            self.prog_var.set(pct)
        self.prog_label.config(text=msg)

    def _clear_results(self):
        for tab in [self.tab_overview, self.tab_types, self.tab_bf16, self.tab_recs]:
            for w in tab.winfo_children():
                w.destroy()
        if self.nb.winfo_ismapped():
            self.nb.pack_forget()

    def _show_results(self, path, data):
        tensors = data["tensors"]
        bf16 = [t for t in tensors if t["type"] == BF16_TYPE_ID]
        has_bf16 = len(bf16) > 0
        total = len(tensors)
        bf16_pct = len(bf16) / total * 100 if total else 0
        type_counts = Counter(t["type"] for t in tensors)
        file_size = data["file_size"]

        def fmt_size(n):
            if n > 1e9: return f"{n/1e9:.1f} GB"
            if n > 1e6: return f"{n/1e6:.1f} MB"
            return f"{n/1e3:.0f} KB"

        # ── Tab 1: Übersicht ──────────────────────────────────────────────────
        t = self.tab_overview
        pad = dict(padx=16, pady=6)

        verdict_color = self.WARN if has_bf16 else self.OK
        verdict_text  = "⚠  BF16 GEFUNDEN — AMD PERFORMANCE BEEINTRÄCHTIGT" if has_bf16 \
                        else "✓  KEIN BF16 — VULKAN NATIV KOMPATIBEL"
        verdict_bg    = "#1a1008" if has_bf16 else "#0a150a"

        vf = tk.Frame(t, bg=verdict_bg, highlightbackground=verdict_color,
                      highlightthickness=2)
        vf.pack(fill="x", padx=16, pady=(16, 8))
        tk.Label(vf, text=verdict_text, bg=verdict_bg, fg=verdict_color,
                 font=("Courier New", 12, "bold")).pack(padx=16, pady=12)

        # Stats grid
        grid = tk.Frame(t, bg=self.BG)
        grid.pack(fill="x", padx=16, pady=4)
        stats = [
            ("GGUF VERSION", f"v{data['version']}", self.ACCENT),
            ("DATEIGRÖSSE",  fmt_size(file_size), self.TEXT),
            ("TENSOREN GESAMT", str(total), self.TEXT),
            ("BF16 TENSOREN",  str(len(bf16)), self.WARN if has_bf16 else self.OK),
            ("BF16 ANTEIL",   f"{bf16_pct:.1f}%", self.WARN if has_bf16 else self.OK),
            ("AMD VULKAN",    "EMULIERT ⚠" if has_bf16 else "NATIV ✓", verdict_color),
        ]
        for col, (label, value, color) in enumerate(stats):
            sf = tk.Frame(grid, bg=self.SURFACE, width=120,
                          highlightbackground=self.BORDER, highlightthickness=1)
            sf.grid(row=0, column=col, padx=4, pady=4, sticky="nsew")
            sf.grid_propagate(False)
            grid.columnconfigure(col, weight=1)
            tk.Label(sf, text=label, bg=self.SURFACE, fg=self.MUTED,
                     font=("Courier New", 7, "bold")).pack(pady=(10, 2))
            tk.Label(sf, text=value, bg=self.SURFACE, fg=color,
                     font=("Courier New", 13, "bold"), wraplength=100).pack(pady=(0, 10))

        # Filename
        tk.Label(t, text=f"Datei: {os.path.basename(path)}",
                 bg=self.BG, fg=self.MUTED,
                 font=("Courier New", 9), anchor="w").pack(fill="x", **pad)

        # ── Tab 2: Tensor-Typen ───────────────────────────────────────────────
        t2 = self.tab_types
        tk.Label(t2, text="Verteilung der Tensor-Typen",
                 bg=self.BG, fg=self.ACCENT,
                 font=("Courier New", 10, "bold")).pack(anchor="w", padx=16, pady=(14, 8))

        frame2 = tk.Frame(t2, bg=self.BG)
        frame2.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        tree = ttk.Treeview(frame2, columns=("type", "count", "pct", "amd"),
                            show="headings", selectmode="none")
        tree.heading("type",  text="TYP")
        tree.heading("count", text="ANZAHL")
        tree.heading("pct",   text="ANTEIL")
        tree.heading("amd",   text="AMD STATUS")
        tree.column("type",  width=130, anchor="w")
        tree.column("count", width=90,  anchor="center")
        tree.column("pct",   width=90,  anchor="center")
        tree.column("amd",   width=180, anchor="center")

        sb = ttk.Scrollbar(frame2, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        tree.tag_configure("bf16",  foreground=self.WARN)
        tree.tag_configure("f16",   foreground=self.OK)
        tree.tag_configure("other", foreground=self.TEXT)

        for type_id, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            name = TENSOR_TYPE_NAMES.get(type_id, f"TYPE_{type_id}")
            pct  = count / total * 100
            if type_id == BF16_TYPE_ID:
                status = "⚠ EMULIERT (langsam)"
                tag = "bf16"
            elif type_id == 1:
                status = "✓ NATIV (schnell)"
                tag = "f16"
            else:
                status = "✓ Unterstützt"
                tag = "other"
            tree.insert("", "end", values=(name, count, f"{pct:.1f}%", status), tags=(tag,))

        # ── Tab 3: BF16 Liste ─────────────────────────────────────────────────
        t3 = self.tab_bf16
        if not has_bf16:
            tk.Label(t3, text="✓  Keine BF16-Tensoren gefunden",
                     bg=self.BG, fg=self.OK,
                     font=("Courier New", 12, "bold")).pack(expand=True)
        else:
            tk.Label(t3, text=f"{len(bf16)} BF16-Tensoren gefunden:",
                     bg=self.BG, fg=self.WARN,
                     font=("Courier New", 10, "bold")).pack(anchor="w", padx=16, pady=(14, 8))

            frame3 = tk.Frame(t3, bg=self.BG)
            frame3.pack(fill="both", expand=True, padx=16, pady=(0, 16))

            tree3 = ttk.Treeview(frame3, columns=("name", "dims"), show="headings")
            tree3.heading("name", text="TENSOR NAME")
            tree3.heading("dims", text="DIMENSIONEN")
            tree3.column("name", width=460, anchor="w")
            tree3.column("dims", width=200, anchor="center")

            sb3 = ttk.Scrollbar(frame3, orient="vertical", command=tree3.yview)
            tree3.configure(yscrollcommand=sb3.set)
            tree3.pack(side="left", fill="both", expand=True)
            sb3.pack(side="right", fill="y")
            tree3.tag_configure("bf16", foreground=self.WARN)

            for t_info in bf16:
                dims_str = " × ".join(str(d) for d in t_info["dims"])
                tree3.insert("", "end", values=(t_info["name"], dims_str), tags=("bf16",))

        # ── Tab 4: Empfehlungen ───────────────────────────────────────────────
        t4 = self.tab_recs
        canvas = tk.Canvas(t4, bg=self.BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(t4, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=self.BG)
        canvas_win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_resize(e):
            canvas.itemconfig(canvas_win, width=e.width)
        canvas.bind("<Configure>", _on_resize)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        if has_bf16:
            recs = [
                (self.WARN, "⚠  KRITISCH — AMD Strix Halo (gfx1151)",
                 f"Dieses Modell enthält {len(bf16)} BF16-Tensoren ({bf16_pct:.1f}%). "
                 "Auf deiner GPU wird BF16 nicht nativ unterstützt (bf16: 0 im Vulkan-Backend). "
                 "Die Tensoren müssen emuliert werden → 50–100% Performanceverlust."),
                (self.ACCENT, "🔍  Alternative Quants suchen",
                 "Verwende Quants direkt vom Modell-Anbieter (z. B. Qwen3-Coder-GGUF von Qwen). "
                 "Diese enthalten oft keine BF16-Tensoren — im Gegensatz zu Unsloth oder LM Studio Quants."),
                (self.ACCENT, "⚡  Flash Attention deaktivieren",
                 "Deaktiviere Flash Attention für dieses Modell. FA vergrößert den BF16-Performance-Gap "
                 "erheblich, besonders bei langen Kontexten (24k–32k Token)."),
                (self.ACCENT, "📦  Empfohlene Formate",
                 "Suche nach Versionen mit ausschließlich: F16, Q4_K_M, Q5_K_M, Q6_K oder Q8_0 Tensoren. "
                 "Diese laufen nativ auf AMD-Hardware."),
                (self.MUTED, "🔧  Vulkan vs ROCm",
                 "Vulkan-Backend ist auf Strix Halo oft schneller als ROCm, besonders bei Token-Generation. "
                 "Mit einem kompatiblen Quant (kein BF16) kannst du Vulkan voll nutzen."),
            ]
        else:
            recs = [
                (self.OK, "✓  Für AMD Strix Halo optimal",
                 "Dieses Modell enthält keine BF16-Tensoren und läuft vollständig nativ auf dem "
                 "Vulkan-Backend. Keine Emulation notwendig."),
                (self.OK, "⚡  Flash Attention aktivieren",
                 "FA kann problemlos aktiviert werden — kein BF16-Bottleneck vorhanden. "
                 "Lange Kontexte (24k–32k Token) profitieren besonders davon."),
                (self.ACCENT, "🔧  Vulkan-Backend empfohlen",
                 "Vulkan ist auf Strix Halo oft schneller als ROCm, besonders bei Token-Generation. "
                 "Dieses Modell-Format ist ideal dafür."),
                (self.MUTED, "📈  Erwartete Performance",
                 "Du solltest 50–100% mehr Tokens/Sekunde sehen als bei äquivalenten BF16-Modellen, "
                 "da keine Emulation stattfindet."),
            ]

        for color, title, body in recs:
            rf = tk.Frame(inner, bg=self.SURFACE,
                          highlightbackground=color, highlightthickness=1)
            rf.pack(fill="x", padx=16, pady=6)
            tk.Label(rf, text=title, bg=self.SURFACE, fg=color,
                     font=("Courier New", 10, "bold"),
                     anchor="w").pack(fill="x", padx=14, pady=(12, 4))
            tk.Label(rf, text=body, bg=self.SURFACE, fg=self.TEXT,
                     font=("Courier New", 9), wraplength=680,
                     justify="left", anchor="w").pack(fill="x", padx=14, pady=(0, 12))

        # Show notebook
        self.nb.pack(fill="both", expand=True)
        self.prog_label.config(text=f"✓  {os.path.basename(path)} analysiert — {total} Tensoren, {len(bf16)} BF16")


if __name__ == "__main__":
    app = App()
    app.mainloop()
