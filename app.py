"""Face Finder - a small window for everyone: pick your photo folders, press Start, click the person you are
looking for, get all their photos. Everything runs on this PC; photos are only read, matches are copied to
the results folder. Headless self-test (used to check the exe): set FACEFINDER_SELFTEST=<settings.json>."""
import base64
import ctypes
import faulthandler
import io
import json
import multiprocessing
import os
import queue
import sys
import threading
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image

import pipeline
from pipeline import PREVIEW_HEAD, QUALITY, STRICTNESS, Person, Settings, UserError

TITLE = "Face Finder"
SETTINGS_FILE = pipeline.app_home() / "settings.json"


def load_settings() -> Settings:
    try:
        return Settings(**json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return Settings()


def save_settings(s: Settings) -> None:
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(asdict(s), indent=1), encoding="utf-8")
    except OSError:
        pass


def fmt_minutes(m: float) -> str:
    return "less than a minute" if m < 1 else f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} hours"


def preview_image(path: Path) -> tk.PhotoImage:
    """Contact sheet without its text header, as a Tk image (PNG via base64: no ImageTk needed)."""
    with Image.open(path) as im:
        im = im.crop((0, PREVIEW_HEAD, im.width, im.height))
        buf = io.BytesIO()
        im.save(buf, "PNG")
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()))


class Picker(tk.Toplevel):
    """'Who are you looking for?' - one card per person found, biggest group first."""
    def __init__(self, master, people: list[Person], on_ok, on_cancel) -> None:
        super().__init__(master)
        self.title(f"{TITLE} - who are you looking for?")
        self.geometry("930x720")
        self.minsize(600, 400)
        self.on_ok, self.on_cancel = on_ok, on_cancel
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.vars: dict[int, tk.BooleanVar] = {}
        self.cards: dict[int, tk.Frame] = {}
        self.images: list[tk.PhotoImage] = []

        ttk.Label(self, text="Click the person you are looking for", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(10, 0))
        ttk.Label(self, wraplength=880, justify="left", foreground="#555",
                  text="Each picture shows faces of one person found in your photos, the most common people first. "
                       "If the same person appears on several cards (different years, glasses, beard...), "
                       "click all of those cards. The number is how many photos the person is in.").pack(anchor="w", padx=12, pady=(0, 6))

        bottom = ttk.Frame(self, padding=10)
        bottom.pack(side="bottom", fill="x")
        self.ok_btn = ttk.Button(bottom, text="Copy the photos of the selected person", command=self.ok, state="disabled")
        self.ok_btn.pack(side="left")
        ttk.Button(bottom, text="Cancel", command=self.cancel).pack(side="left", padx=8)
        self.count = tk.StringVar(value="Nobody selected yet")
        ttk.Label(bottom, textvariable=self.count, foreground="#555").pack(side="left", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=6)
        self.canvas = tk.Canvas(body, highlightthickness=0)
        sb = ttk.Scrollbar(body, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        grid = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=grid, anchor="nw")
        grid.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        for i, p in enumerate(people):
            card = tk.Frame(grid, bg="#e4e4e4", padx=4, pady=4, cursor="hand2")
            card.grid(row=i // 2, column=i % 2, padx=6, pady=6)
            try:
                img = preview_image(p.preview)
            except OSError:
                continue
            self.images.append(img)
            var = tk.BooleanVar(value=False)
            var.trace_add("write", lambda *_a: self.refresh())
            self.vars[p.cluster_id] = var
            self.cards[p.cluster_id] = card
            pic = tk.Label(card, image=img, bd=0)
            pic.pack()
            cap = tk.Label(card, text=f"{p.photos:,} photos", bg="#e4e4e4", font=("Segoe UI", 10, "bold"))
            cap.pack(anchor="w")
            for w in (card, pic, cap):
                w.bind("<Button-1>", lambda _e, v=var: v.set(not v.get()))
        self.transient(master)
        self.grab_set()

    def refresh(self) -> None:
        chosen = [c for c, v in self.vars.items() if v.get()]
        for c, card in self.cards.items():
            colour = "#7db8f0" if self.vars[c].get() else "#e4e4e4"
            card.configure(bg=colour)
            for w in card.winfo_children():
                if isinstance(w, tk.Label) and not w.cget("image"):
                    w.configure(bg=colour)
        self.ok_btn.configure(state="normal" if chosen else "disabled")
        self.count.set(f"{len(chosen)} selected" if chosen else "Nobody selected yet")

    def ok(self) -> None:
        ids = [c for c, v in self.vars.items() if v.get()]
        self.destroy()
        self.on_ok(ids)

    def cancel(self) -> None:
        self.destroy()
        self.on_cancel()


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(TITLE)
        self.geometry("780x640")
        self.minsize(700, 600)
        self.events: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.result_dir: Path | None = None
        self.picker: Picker | None = None
        self._build(load_settings())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll)

    # ------------------------------------------------------------------ layout
    def _build(self, s: Settings) -> None:
        pad = ttk.Frame(self, padding=12)
        pad.pack(fill="both", expand=True)
        ttk.Label(pad, text="Find all photos of one person", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(pad, text="Everything stays on this computer. Your photos are only read, never changed or uploaded.",
                  foreground="#555").pack(anchor="w", pady=(0, 10))

        box = ttk.LabelFrame(pad, text="1.  Folders with your photos", padding=8)
        box.pack(fill="x", pady=(0, 8))
        ttk.Label(box, text="Every photo inside these folders (and their sub-folders) is checked. Add as many as you like.",
                  foreground="#555").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.dirs = tk.Listbox(box, height=5, activestyle="none", selectmode="extended")
        self.dirs.grid(row=1, column=0, sticky="ew")
        for d in s.photo_dirs:
            self.dirs.insert("end", d)
        btns = ttk.Frame(box)
        btns.grid(row=1, column=1, sticky="n", padx=(8, 0))
        ttk.Button(btns, text="Add folder…", command=self.add_dir).pack(fill="x")
        ttk.Button(btns, text="Remove", command=lambda: [self.dirs.delete(i) for i in reversed(self.dirs.curselection())]).pack(fill="x", pady=(4, 0))
        box.columnconfigure(0, weight=1)

        out = ttk.LabelFrame(pad, text="2.  Where should the results be saved?", padding=8)
        out.pack(fill="x", pady=(0, 8))
        self.out_var = tk.StringVar(value=s.out_dir)
        ttk.Entry(out, textvariable=self.out_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(out, text="Browse…", command=self.pick_out).grid(row=0, column=1, padx=(8, 0))
        out.columnconfigure(0, weight=1)

        opt = ttk.LabelFrame(pad, text="Options", padding=8)
        opt.pack(fill="x", pady=(0, 8))
        ttk.Label(opt, text="Scan speed:").grid(row=0, column=0, sticky="w")
        self.q_var = tk.StringVar(value=s.quality if s.quality in QUALITY else pipeline.default_quality())
        ttk.Combobox(opt, textvariable=self.q_var, values=list(QUALITY), state="readonly", width=30).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(opt, foreground="#555", text="Fast = quicker, but may miss very small faces."
                  + (" (Preselected: this PC has few cores.)" if pipeline.weak_cpu() else "")).grid(row=0, column=2, sticky="w")
        ttk.Label(opt, text="Copy photos that are:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.s_var = tk.StringVar(value=s.strictness if s.strictness in STRICTNESS else "Sure and likely (recommended)")
        ttk.Combobox(opt, textvariable=self.s_var, values=list(STRICTNESS), state="readonly", width=30).grid(row=1, column=1, sticky="w", padx=8, pady=(6, 0))
        ttk.Label(opt, text="More photos also means more wrong ones.", foreground="#555").grid(row=1, column=2, sticky="w", pady=(6, 0))

        row = ttk.Frame(pad)
        row.pack(fill="x", pady=(2, 6))
        self.start_btn = ttk.Button(row, text="Start", command=self.start)
        self.start_btn.pack(side="left")
        self.pause_btn = ttk.Button(row, text="Pause (progress is saved)", command=self.pause, state="disabled")
        self.pause_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(row, text="Open results folder", command=self.open_results, state="disabled")
        self.open_btn.pack(side="right")

        self.status = tk.StringVar(value="Ready. Add your photo folders, choose a results folder, then press Start.")
        ttk.Label(pad, textvariable=self.status, font=("Segoe UI", 10, "bold"), wraplength=730, justify="left").pack(anchor="w")
        self.bar = ttk.Progressbar(pad, maximum=100)
        self.bar.pack(fill="x", pady=4)
        self.detail = tk.StringVar(value="")
        ttk.Label(pad, textvariable=self.detail, foreground="#555", wraplength=730, justify="left").pack(anchor="w")

        logbox = ttk.LabelFrame(pad, text="Details", padding=4)
        logbox.pack(fill="both", expand=True, pady=(8, 0))
        self.log = tk.Text(logbox, height=6, wrap="word", state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(logbox, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ inputs
    def add_dir(self) -> None:
        d = filedialog.askdirectory(title="Choose a folder with photos", mustexist=True)
        if d and os.path.normpath(d) not in self.dirs.get(0, "end"):
            self.dirs.insert("end", os.path.normpath(d))

    def pick_out(self) -> None:
        d = filedialog.askdirectory(title="Choose where to save the results")
        if d:
            self.out_var.set(os.path.normpath(d))

    def settings(self) -> Settings:
        return Settings(list(self.dirs.get(0, "end")), self.out_var.get().strip(), self.q_var.get(), self.s_var.get())

    # ------------------------------------------------------------------ run control
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def busy_ui(self, scanning: bool = False) -> None:
        self.start_btn.configure(state="disabled")
        self.pause_btn.configure(state="normal" if scanning else "disabled")
        self.open_btn.configure(state="disabled")
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)

    def idle_ui(self) -> None:
        self.bar.stop()
        self.bar.configure(mode="determinate", value=0)
        self.start_btn.configure(state="normal")
        self.pause_btn.configure(state="disabled")

    def start(self) -> None:
        s = self.settings()
        try:
            pipeline.check_settings(s)
        except UserError as ex:
            messagebox.showwarning(TITLE, str(ex))
            return
        save_settings(s)
        self.result_dir = None
        self.detail.set("")
        self.busy_ui()
        self.launch(self.work_prepare, s)

    def launch(self, target, *args) -> None:
        self.worker = threading.Thread(target=target, args=args, daemon=True)
        self.worker.start()

    def pause(self) -> None:
        pipeline.request_pause()
        self.pause_btn.configure(state="disabled")
        self.status.set("Pausing - saving your progress...")

    def work_prepare(self, s: Settings) -> None:
        put = self.events.put
        try:
            status, people = pipeline.prepare(s, on_phase=lambda t: put(("phase", t)),
                                              on_progress=lambda *a: put(("progress", a)),
                                              on_text=lambda t: put(("log", t)))
            put(("paused",) if status == "paused" else ("choose", s, people))
        except UserError as ex:
            put(("error", str(ex)))
        except BaseException as ex:                                   # never let the thread die silently
            put(("error", f"Something unexpected went wrong: {type(ex).__name__}: {ex}"))

    def work_export(self, s: Settings, ids: list[int]) -> None:
        put = self.events.put
        try:
            path, n = pipeline.export_people(s, ids, on_phase=lambda t: put(("phase", t)), on_text=lambda t: put(("log", t)))
            put(("done", path, n))
        except UserError as ex:
            put(("error", str(ex)))
        except BaseException as ex:
            put(("error", f"Something unexpected went wrong: {type(ex).__name__}: {ex}"))

    def poll(self) -> None:
        try:
            while True:
                self.handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def handle(self, ev: tuple) -> None:
        kind = ev[0]
        if kind == "log":
            self.log.configure(state="normal")
            self.log.insert("end", ev[1].replace("\r", ""))
            self.log.see("end")
            self.log.configure(state="disabled")
        elif kind == "phase":
            self.status.set(ev[1])
            scanning = ev[1].startswith("Looking")
            self.pause_btn.configure(state="normal" if scanning else "disabled")
            if not scanning:
                self.bar.configure(mode="indeterminate")
                self.bar.start(12)
        elif kind == "progress":
            done, total, rate, faces, errors, eta = ev[1]
            self.bar.stop()
            self.bar.configure(mode="determinate", value=100 * done / max(total, 1))
            self.status.set(f"Looking at your photos: {done:,} of {total:,}")
            self.detail.set(f"About {fmt_minutes(eta)} left  •  {rate:.1f} photos per second  •  {faces:,} faces seen"
                            + (f"  •  {errors} unreadable files skipped" if errors else ""))
        elif kind == "paused":
            self.idle_ui()
            self.start_btn.configure(text="Resume")
            self.status.set("Paused. Your progress is saved - press Resume (now or on another day) to continue.")
        elif kind == "choose":
            self.idle_ui()
            self.start_btn.configure(text="Start")
            _, s, people = ev
            self.status.set("Scan finished. Now tell me who you are looking for.")
            self.detail.set("")
            self.picker = Picker(self, people, lambda ids: self.begin_export(s, ids),
                                 lambda: self.status.set("Press Start to choose the person (nothing has to be scanned again)."))
        elif kind == "done":
            self.idle_ui()
            _, path, n = ev
            self.result_dir = path
            self.open_btn.configure(state="normal")
            self.bar.configure(value=100)
            if n:
                self.status.set(f"Done! {n:,} photos were copied to: {path}")
                self.detail.set("Open the folder and sort by Name, descending: the best matches come first. The number in "
                                "front of each file name is the match (1.000 = certain). Stop looking where it gets bad.")
            else:
                self.status.set("Done - but no photos were copied.")
                self.detail.set("Try 'Also uncertain ones' under Options, or choose more cards of this person.")
        elif kind == "error":
            self.idle_ui()
            self.status.set("Stopped.")
            messagebox.showerror(TITLE, ev[1])

    def begin_export(self, s: Settings, ids: list[int]) -> None:
        self.busy_ui()
        self.status.set("Copying the matching photos...")
        self.launch(self.work_export, s, ids)

    def open_results(self) -> None:
        if self.result_dir and self.result_dir.exists():
            os.startfile(self.result_dir)

    def on_close(self) -> None:
        if not self.running():
            self.destroy()
            return
        if messagebox.askyesno(TITLE, "Face Finder is still working.\n\nStop and close? Your progress is saved - "
                                      "next time press Start to continue where it stopped."):
            pipeline.request_pause()
            self.status.set("Closing - saving your progress...")
            self.after(200, self.close_when_idle)

    def close_when_idle(self) -> None:
        if self.running():
            self.after(200, self.close_when_idle)
        else:
            self.destroy()


def selftest(settings_json: str) -> int:
    """Headless run of the whole job without the window (used to check the built exe): scan, pick the biggest
    person, copy. Writes a one-line summary to <results folder>\\selftest.txt."""
    s = Settings(**json.loads(Path(settings_json).read_text(encoding="utf-8-sig")))
    out = Path(s.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        status, people = pipeline.prepare(s)
        if status != "choose":
            raise UserError(f"status {status}")
        path, n = pipeline.export_people(s, [people[0].cluster_id])
        msg = f"OK people={len(people)} biggest={people[0].photos}photos result={path} copied={n}"
        code = 0
    except Exception as ex:
        msg = f"FAILED {type(ex).__name__}: {ex}"
        code = 1
    (out / "selftest.txt").write_text(msg, encoding="utf-8")
    return code


def valid_std_handles() -> None:
    """The windowed exe has no console: sys.stdout/stderr are None and the C-level handles are invalid, which makes
    onnxruntime crash while loading. Point stdin/stdout/stderr at NUL (prints still reach the log via pipeline)."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    nul_out, nul_in = open(os.devnull, "w"), open(os.devnull, "r")
    for fd, f in ((0, nul_in), (1, nul_out), (2, nul_out)):
        try:
            os.dup2(f.fileno(), fd)
        except OSError:
            pass
    sys.stdin, sys.stdout, sys.stderr = sys.stdin or nul_in, sys.stdout or nul_out, sys.stderr or nul_out


def main() -> None:
    multiprocessing.freeze_support()
    valid_std_handles()
    try:                                                    # a hard crash (native library) leaves its Python stack in crash.txt
        pipeline.app_home().mkdir(parents=True, exist_ok=True)
        faulthandler.enable(open(pipeline.app_home() / "crash.txt", "w"))
    except OSError:
        pass
    if os.environ.get("FACEFINDER_SELFTEST"):
        sys.exit(selftest(os.environ["FACEFINDER_SELFTEST"]))
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)      # sharp text on high-DPI screens
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal: the PC stays usable while scanning
    except (AttributeError, OSError):
        pass
    App().mainloop()


if __name__ == "__main__":
    main()
