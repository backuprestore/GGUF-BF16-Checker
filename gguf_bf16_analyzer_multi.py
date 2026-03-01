#!/usr/bin/env python3
"""
GGUF BF16 Analyzer — AMD Strix Halo / Vulkan Kompatibilitätsprüfer
Unterstützt mehrere Dateien gleichzeitig.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import struct
import os
import threading
from collections import Counter

# ── GGUF Konstanten ────────────────────────────────────────────────────────────
GGUF_MAGIC  = 0x46554747
BF16_TYPE_ID = 30

TENSOR_TYPE_NAMES = {
    0: "F32",  1: "F16",  2: "Q4_0",   3: "Q4_1",   6: "Q5_0",   7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K",  11: "Q3_K_S", 12: "Q4_K_M",
    13: "Q5_K_M", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16",
}

KV_FIXED_TYPES = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}

# ── Parser ─────────────────────────────────────────────────────────────────────
class GGUFParser:
    def __init__(self, path, progress_cb=None):
        self.path = path
        self.cb = progress_cb or (lambda p, m: None)

    def _read(self, f, fmt):
        n = struct.calcsize(fmt)
        d = f.read(n)
        if len(d) < n:
            raise EOFError("Unexpected end of file")
        return struct.unpack(fmt, d)[0]

    def _u32(self, f): return self._read(f, "<I")
    def _u64(self, f): return self._read(f, "<Q")

    def _string(self, f):
        n = self._u64(f)
        if n > 2_000_000:
            raise ValueError(f"String too long: {n}")
        return f.read(n).decode("utf-8", errors="replace")

    def _skip(self, f, vtype):
        if vtype in KV_FIXED_TYPES:
            f.read(KV_FIXED_TYPES[vtype][1])
        elif vtype == 8:
            f.read(self._u64(f))
        elif vtype == 9:
            et = self._u32(f); ct = self._u64(f)
            for _ in range(ct): self._skip(f, et)
        else:
            raise ValueError(f"Unknown KV type: {vtype}")

    def parse(self):
        fsize = os.path.getsize(self.path)
        with open(self.path, "rb") as f:
            magic = self._u32(f)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Not a valid GGUF file (magic=0x{magic:08X})")
            version  = self._u32(f)
            n_tensor = self._u64(f)
            n_kv     = self._u64(f)
            self.cb(5, f"GGUF v{version} · {n_tensor} tensors · {n_kv} KV entries")
            for i in range(n_kv):
                self._string(f); self._skip(f, self._u32(f))
                if i % 50 == 0:
                    self.cb(5 + int(i / n_kv * 45), f"KV: {i}/{n_kv}")
            self.cb(55, "Reading tensor metadata...")
            tensors = []
            for i in range(n_tensor):
                name  = self._string(f)
                ndims = self._u32(f)
                dims  = [self._u64(f) for _ in range(ndims)]
                ttype = self._u32(f)
                self._u64(f)  # offset
                tensors.append({"name": name, "type": ttype, "dims": dims})
                if i % 200 == 0:
                    self.cb(55 + int(i / n_tensor * 43), f"Tensors: {i}/{n_tensor}")
        self.cb(100, "Done.")
        return {"version": version, "tensors": tensors, "file_size": fsize}


# ── Helpers ────────────────────────────────────────────────────────────────────
def fmt_size(n):
    if n > 1e9: return f"{n/1e9:.1f} GB"
    if n > 1e6: return f"{n/1e6:.1f} MB"
    return f"{n/1e3:.0f} KB"


# ── App ────────────────────────────────────────────────────────────────────────
class App(tk.Tk):
    BG      = "#0a0c10"
    SURFACE = "#111318"
    PANEL   = "#0d1018"
    BORDER  = "#1e2229"
    ACCENT  = "#00e5ff"
    WARN    = "#ff6b35"
    OK      = "#39ff14"
    TEXT    = "#c8d0e0"
    MUTED   = "#4a5568"
    BRIGHT  = "#e8f0ff"
    SEL     = "#161d28"

    def __init__(self):
        super().__init__()
        self.title("GGUF BF16 Analyzer - AMD Strix Halo")
        self.geometry("1060x700")
        self.minsize(800, 520)
        self.configure(bg=self.BG)
        self._results = {}          # path -> data dict
        self._pending = 0
        self._current_path = None
        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TProgressbar", troughcolor=self.BORDER,
                    background=self.ACCENT, thickness=3, borderwidth=0)
        s.configure("Treeview",
                    background=self.SURFACE, foreground=self.TEXT,
                    fieldbackground=self.SURFACE, borderwidth=0,
                    rowheight=24, font=("Courier New", 10))
        s.configure("Treeview.Heading",
                    background=self.BORDER, foreground=self.ACCENT,
                    font=("Courier New", 9, "bold"), borderwidth=0)
        s.map("Treeview", background=[("selected", self.SEL)],
              foreground=[("selected", self.BRIGHT)])
        s.configure("TNotebook", background=self.BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=self.SURFACE,
                    foreground=self.MUTED, font=("Courier New", 9, "bold"),
                    padding=(12, 5))
        s.map("TNotebook.Tab",
              background=[("selected", self.BG)],
              foreground=[("selected", self.ACCENT)])

    # ── UI skeleton ────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=self.PANEL, height=50)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="GGUF BF16 Analyzer", bg=self.PANEL, fg=self.BRIGHT,
                 font=("Courier New", 13, "bold")).pack(side="left", padx=20, pady=14)
        tk.Label(hdr, text="AMD Strix Halo - Vulkan Compat", bg=self.PANEL, fg=self.MUTED,
                 font=("Courier New", 9)).pack(side="right", padx=20)
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")

        # Body
        body = tk.Frame(self, bg=self.BG)
        body.pack(fill="both", expand=True)

        # ── Left panel ─────────────────────────────────────────────────────────
        left = tk.Frame(body, bg=self.PANEL, width=260)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        tk.Frame(body, bg=self.BORDER, width=1).pack(side="left", fill="y")

        # Buttons
        btn_row = tk.Frame(left, bg=self.PANEL)
        btn_row.pack(fill="x", padx=10, pady=10)
        self._btn("ADD FILES", self.ACCENT, self._add_files, btn_row).pack(
            side="left", expand=True, fill="x", padx=(0, 4))
        self._btn("CLEAR", self.MUTED, self._clear_all, btn_row).pack(
            side="left", expand=True, fill="x")

        tk.Frame(left, bg=self.BORDER, height=1).pack(fill="x")

        # File listbox
        list_frame = tk.Frame(left, bg=self.PANEL)
        list_frame.pack(fill="both", expand=True)

        self.file_lb = tk.Listbox(
            list_frame, bg=self.PANEL, fg=self.TEXT,
            selectbackground=self.SEL, selectforeground=self.BRIGHT,
            font=("Courier New", 9), relief="flat", bd=0,
            highlightthickness=0, activestyle="none", cursor="hand2")
        lb_sb = ttk.Scrollbar(list_frame, orient="vertical", command=self.file_lb.yview)
        self.file_lb.configure(yscrollcommand=lb_sb.set)
        lb_sb.pack(side="right", fill="y")
        self.file_lb.pack(fill="both", expand=True)
        self.file_lb.bind("<<ListboxSelect>>", self._on_select)

        # Progress
        tk.Frame(left, bg=self.BORDER, height=1).pack(fill="x")
        prog_frame = tk.Frame(left, bg=self.PANEL)
        prog_frame.pack(fill="x", padx=10, pady=8)
        self.prog_var = tk.DoubleVar()
        ttk.Progressbar(prog_frame, variable=self.prog_var, maximum=100).pack(fill="x")
        self.prog_lbl = tk.Label(prog_frame, text="No files loaded", bg=self.PANEL,
                                 fg=self.MUTED, font=("Courier New", 8), anchor="w")
        self.prog_lbl.pack(fill="x", pady=(4, 0))

        # ── Right panel ─────────────────────────────────────────────────────────
        self.right = tk.Frame(body, bg=self.BG)
        self.right.pack(side="left", fill="both", expand=True)
        self._show_placeholder()

    def _btn(self, text, color, cmd, parent):
        return tk.Button(parent, text=text, bg=self.SURFACE, fg=color,
                         activebackground=self.BG, activeforeground=color,
                         font=("Courier New", 8, "bold"), relief="flat", bd=0,
                         highlightbackground=color, highlightthickness=1,
                         cursor="hand2", padx=8, pady=5, command=cmd)

    def _show_placeholder(self):
        for w in self.right.winfo_children(): w.destroy()
        f = tk.Frame(self.right, bg=self.BG)
        f.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(f, text="[ ]", bg=self.BG, fg=self.BORDER,
                 font=("Courier New", 36)).pack()
        tk.Label(f, text="Add GGUF files to begin", bg=self.BG, fg=self.MUTED,
                 font=("Courier New", 11)).pack(pady=(8, 0))
        tk.Label(f, text="Select multiple files at once", bg=self.BG, fg=self.MUTED,
                 font=("Courier New", 9)).pack()

    # ── File management ────────────────────────────────────────────────────────
    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select GGUF files",
            filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")]
        )
        new = [p for p in paths if p not in self._results]
        if not new:
            return
        for p in new:
            self._results[p] = None
        self._refresh_listbox()
        self._pending += len(new)
        for p in new:
            threading.Thread(target=self._parse_file, args=(p,), daemon=True).start()

    def _parse_file(self, path):
        try:
            def cb(pct, msg):
                self.after(0, self._progress_update, path, pct, msg)
            data = GGUFParser(path, cb).parse()
            self.after(0, self._file_done, path, data, None)
        except Exception as e:
            self.after(0, self._file_done, path, None, str(e))

    def _progress_update(self, path, pct, msg):
        name = os.path.basename(path)
        self.prog_var.set(pct)
        self.prog_lbl.config(text=f"{name[:28]}... {int(pct)}%")

    def _file_done(self, path, data, error):
        self._pending = max(0, self._pending - 1)
        self._results[path] = {"error": error} if error else data
        self._refresh_listbox()
        if self._pending == 0:
            total = len(self._results)
            ok = sum(1 for d in self._results.values()
                     if d and "tensors" in d and
                     not any(t["type"] == BF16_TYPE_ID for t in d["tensors"]))
            self.prog_var.set(100)
            self.prog_lbl.config(text=f"{total} file(s) done - {ok} BF16-free")
        if self._current_path == path or self._current_path is None:
            self._show_detail(path)

    def _refresh_listbox(self):
        sel = self.file_lb.curselection()
        self.file_lb.delete(0, "end")
        paths = list(self._results.keys())
        for i, path in enumerate(paths):
            data = self._results[path]
            name = os.path.basename(path)
            if len(name) > 28: name = name[:25] + "..."
            if data is None:
                icon, color = "o", self.MUTED
            elif "error" in data:
                icon, color = "x", self.WARN
            else:
                bf16_count = sum(1 for t in data["tensors"] if t["type"] == BF16_TYPE_ID)
                icon  = "!" if bf16_count else "v"
                color = self.WARN if bf16_count else self.OK
            self.file_lb.insert("end", f"  [{icon}]  {name}")
            self.file_lb.itemconfig(i, fg=color)
        # Restore selection
        if self._current_path and self._current_path in paths:
            idx = paths.index(self._current_path)
            self.file_lb.selection_set(idx)
        elif sel:
            try: self.file_lb.selection_set(sel[0])
            except: pass

    def _on_select(self, event):
        sel = self.file_lb.curselection()
        if not sel: return
        path = list(self._results.keys())[sel[0]]
        self._show_detail(path)

    def _clear_all(self):
        self._results.clear()
        self._current_path = None
        self.file_lb.delete(0, "end")
        self.prog_var.set(0)
        self.prog_lbl.config(text="No files loaded")
        self._show_placeholder()

    # ── Detail view ────────────────────────────────────────────────────────────
    def _show_detail(self, path):
        self._current_path = path
        for w in self.right.winfo_children(): w.destroy()
        data = self._results.get(path)

        if data is None:
            tk.Label(self.right, text="Parsing...", bg=self.BG, fg=self.MUTED,
                     font=("Courier New", 12)).place(relx=0.5, rely=0.5, anchor="center")
            return

        if "error" in data:
            tk.Label(self.right, text=f"Error: {data['error']}", bg=self.BG,
                     fg=self.WARN, font=("Courier New", 10),
                     wraplength=500).place(relx=0.5, rely=0.5, anchor="center")
            return

        tensors     = data["tensors"]
        bf16        = [t for t in tensors if t["type"] == BF16_TYPE_ID]
        has_bf16    = bool(bf16)
        total       = len(tensors)
        bf16_pct    = len(bf16) / total * 100 if total else 0
        type_counts = Counter(t["type"] for t in tensors)

        nb = ttk.Notebook(self.right)
        nb.pack(fill="both", expand=True)

        tab_ov  = tk.Frame(nb, bg=self.BG)
        tab_ty  = tk.Frame(nb, bg=self.BG)
        tab_bf  = tk.Frame(nb, bg=self.BG)
        tab_rec = tk.Frame(nb, bg=self.BG)
        nb.add(tab_ov,  text=" OVERVIEW ")
        nb.add(tab_ty,  text=" TENSOR TYPES ")
        nb.add(tab_bf,  text=f" BF16 ({len(bf16)}) ")
        nb.add(tab_rec, text=" RECOMMENDATIONS ")

        # ── Tab 1: Overview ────────────────────────────────────────────────────
        v_color = self.WARN if has_bf16 else self.OK
        v_bg    = "#1a1008" if has_bf16 else "#091309"
        v_text  = "[!] BF16 FOUND - AMD PERFORMANCE IMPACTED" if has_bf16 \
                  else "[v] NO BF16 - VULKAN NATIVE COMPATIBLE"

        vf = tk.Frame(tab_ov, bg=v_bg, highlightbackground=v_color, highlightthickness=2)
        vf.pack(fill="x", padx=16, pady=(16, 10))
        tk.Label(vf, text=v_text, bg=v_bg, fg=v_color,
                 font=("Courier New", 11, "bold")).pack(padx=16, pady=10)

        grid = tk.Frame(tab_ov, bg=self.BG)
        grid.pack(fill="x", padx=16, pady=(0, 10))
        stats = [
            ("FILE",       os.path.basename(path)[:20], self.TEXT),
            ("SIZE",       fmt_size(data["file_size"]), self.TEXT),
            ("GGUF VER",   f"v{data['version']}", self.ACCENT),
            ("TENSORS",    str(total), self.TEXT),
            ("BF16",       str(len(bf16)), self.WARN if has_bf16 else self.OK),
            ("AMD VULKAN", "EMULATED" if has_bf16 else "NATIVE", v_color),
        ]
        for col, (lbl, val, color) in enumerate(stats):
            sf = tk.Frame(grid, bg=self.SURFACE, width=110,
                          highlightbackground=self.BORDER, highlightthickness=1)
            sf.grid(row=0, column=col, padx=3, sticky="nsew")
            sf.grid_propagate(False)
            grid.columnconfigure(col, weight=1)
            tk.Label(sf, text=lbl, bg=self.SURFACE, fg=self.MUTED,
                     font=("Courier New", 7, "bold")).pack(pady=(8, 2))
            tk.Label(sf, text=val, bg=self.SURFACE, fg=color,
                     font=("Courier New", 11, "bold"), wraplength=100).pack(pady=(0, 8))

        # Type bars
        tk.Label(tab_ov, text="TYPE DISTRIBUTION", bg=self.BG, fg=self.ACCENT,
                 font=("Courier New", 8, "bold")).pack(anchor="w", padx=16, pady=(8, 4))
        bar_frame = tk.Frame(tab_ov, bg=self.BG)
        bar_frame.pack(fill="x", padx=16)
        max_c = max(type_counts.values()) if type_counts else 1
        for type_id, count in sorted(type_counts.items(), key=lambda x: -x[1])[:12]:
            name  = TENSOR_TYPE_NAMES.get(type_id, f"TYPE_{type_id}")
            pct   = count / total * 100
            bar_w = int(count / max_c * 280)
            is_bf = type_id == BF16_TYPE_ID
            color = self.WARN if is_bf else (self.OK if type_id == 1 else self.ACCENT)
            row = tk.Frame(bar_frame, bg=self.BG)
            row.pack(fill="x", pady=2)
            prefix = "[!] " if is_bf else "    "
            tk.Label(row, text=f"{prefix}{name}", bg=self.BG, fg=color,
                     font=("Courier New", 9), width=14, anchor="w").pack(side="left")
            bar_bg = tk.Frame(row, bg=self.BORDER, height=8, width=280)
            bar_bg.pack(side="left", padx=(4, 8))
            bar_bg.pack_propagate(False)
            tk.Frame(bar_bg, bg=color, height=8, width=max(2, bar_w)).pack(side="left")
            tk.Label(row, text=f"{count:,}  ({pct:.1f}%)", bg=self.BG, fg=self.MUTED,
                     font=("Courier New", 8)).pack(side="left")

        # ── Tab 2: Tensor types ────────────────────────────────────────────────
        tf = tk.Frame(tab_ty, bg=self.BG)
        tf.pack(fill="both", expand=True, padx=16, pady=12)
        tree = ttk.Treeview(tf, columns=("type", "count", "pct", "status"),
                            show="headings", selectmode="none")
        for col, w, label in [("type", 140, "TYPE"), ("count", 100, "COUNT"),
                               ("pct", 100, "SHARE"), ("status", 220, "AMD STATUS")]:
            tree.heading(col, text=label)
            tree.column(col, width=w, anchor="w" if col == "type" else "center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); tree.pack(fill="both", expand=True)
        tree.tag_configure("bf16", foreground=self.WARN)
        tree.tag_configure("f16",  foreground=self.OK)
        tree.tag_configure("ok",   foreground=self.TEXT)
        for type_id, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            name = TENSOR_TYPE_NAMES.get(type_id, f"TYPE_{type_id}")
            pct  = count / total * 100
            if type_id == BF16_TYPE_ID:
                status, tag = "[!] EMULATED - slow on AMD", "bf16"
            elif type_id == 1:
                status, tag = "[v] NATIVE - fast (FP16)", "f16"
            else:
                status, tag = "[v] Supported", "ok"
            tree.insert("", "end", values=(name, f"{count:,}", f"{pct:.1f}%", status),
                        tags=(tag,))

        # ── Tab 3: BF16 list ───────────────────────────────────────────────────
        if not has_bf16:
            tk.Label(tab_bf, text="[v]  No BF16 tensors found", bg=self.BG, fg=self.OK,
                     font=("Courier New", 13, "bold")).place(relx=0.5, rely=0.5, anchor="center")
        else:
            tk.Label(tab_bf, text=f"{len(bf16)} BF16 tensors - will be emulated on gfx1151:",
                     bg=self.BG, fg=self.WARN,
                     font=("Courier New", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 6))
            bf_frame = tk.Frame(tab_bf, bg=self.BG)
            bf_frame.pack(fill="both", expand=True, padx=16, pady=(0, 12))
            tree3 = ttk.Treeview(bf_frame, columns=("name", "dims"), show="headings")
            tree3.heading("name", text="TENSOR NAME"); tree3.column("name", width=460, anchor="w")
            tree3.heading("dims", text="SHAPE"); tree3.column("dims", width=200, anchor="center")
            sb3 = ttk.Scrollbar(bf_frame, orient="vertical", command=tree3.yview)
            tree3.configure(yscrollcommand=sb3.set)
            sb3.pack(side="right", fill="y"); tree3.pack(fill="both", expand=True)
            tree3.tag_configure("bf16", foreground=self.WARN)
            for ti in bf16:
                tree3.insert("", "end",
                             values=(ti["name"], " x ".join(str(d) for d in ti["dims"])),
                             tags=("bf16",))

        # ── Tab 4: Recommendations ─────────────────────────────────────────────
        canvas = tk.Canvas(tab_rec, bg=self.BG, highlightthickness=0)
        sb4 = ttk.Scrollbar(tab_rec, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb4.set)
        sb4.pack(side="right", fill="y"); canvas.pack(fill="both", expand=True)
        inner = tk.Frame(canvas, bg=self.BG)
        cwin  = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(cwin, width=e.width))
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))

        if has_bf16:
            recs = [
                (self.WARN, "[!]  CRITICAL - AMD Strix Halo (gfx1151)",
                 f"This model has {len(bf16)} BF16 tensors ({bf16_pct:.1f}%). "
                 "BF16 is NOT natively supported (bf16: 0 in Vulkan backend). "
                 "These tensors must be emulated -> expect 50-100% performance loss."),
                (self.ACCENT, ">>  Look for BF16-free quants",
                 "Use quants directly from the model author (e.g. Qwen3-Coder-GGUF from Qwen). "
                 "These typically contain no BF16 tensors, unlike Unsloth or LM Studio quants."),
                (self.ACCENT, ">>  Disable Flash Attention",
                 "Turn off Flash Attention for this model. FA amplifies the BF16 performance gap "
                 "significantly, especially at long contexts (24k-32k tokens)."),
                (self.ACCENT, ">>  Recommended formats",
                 "Look for versions using only: F16, Q4_K_M, Q5_K_M, Q6_K or Q8_0 tensors - "
                 "these run natively on AMD hardware."),
                (self.MUTED,  "--  Vulkan vs ROCm",
                 "Vulkan backend is often faster than ROCm on Strix Halo, especially for token "
                 "generation. With a compatible quant (no BF16) you can take full advantage of Vulkan."),
            ]
        else:
            recs = [
                (self.OK,     "[v]  Optimal for AMD Strix Halo",
                 "No BF16 tensors found. This model runs fully native on the Vulkan backend - "
                 "no emulation needed."),
                (self.OK,     ">>  Enable Flash Attention",
                 "Flash Attention can be safely enabled - no BF16 bottleneck present. "
                 "Long contexts (24k-32k tokens) benefit the most."),
                (self.ACCENT, ">>  Vulkan backend recommended",
                 "Vulkan is often faster than ROCm on Strix Halo, especially for token generation. "
                 "This model format is ideal for it."),
                (self.MUTED,  "--  Expected performance gain",
                 "You should see 50-100% more tokens/sec compared to equivalent BF16 models, "
                 "since no emulation takes place."),
            ]

        for color, title, body_text in recs:
            rf = tk.Frame(inner, bg=self.SURFACE,
                          highlightbackground=color, highlightthickness=1)
            rf.pack(fill="x", padx=16, pady=5)
            tk.Label(rf, text=title, bg=self.SURFACE, fg=color,
                     font=("Courier New", 10, "bold"),
                     anchor="w").pack(fill="x", padx=14, pady=(10, 3))
            tk.Label(rf, text=body_text, bg=self.SURFACE, fg=self.TEXT,
                     font=("Courier New", 9), wraplength=680,
                     justify="left", anchor="w").pack(fill="x", padx=14, pady=(0, 10))


if __name__ == "__main__":
    App().mainloop()
