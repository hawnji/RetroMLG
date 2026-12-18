"""Non-destructive save management. Display labels never change model or state paths."""
from __future__ import annotations

import os
import threading
import tkinter as tk
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import filedialog, messagebox, simpledialog, ttk

from src.runs import SavedModel, list_models, model_config, model_steps
from src.ui import theme


def label(store, run):
    custom = store.get("run_labels", {}).get(run.as_posix())
    if custom:
        return custom
    try:
        stamp = datetime.strptime(run.name[:15], "%Y%m%d-%H%M%S")
        return stamp.strftime("%b %d, %Y  %H:%M:%S") + run.name[15:]
    except ValueError:
        return run.name


def backup(run, destination):
    """Publish a checked local archive. Never put the archive inside the run being copied."""
    run, destination = Path(run).resolve(), Path(destination).resolve()
    if destination.is_relative_to(run):
        raise ValueError("Choose a folder outside this training run.")
    if destination.exists():
        raise FileExistsError("Choose a new filename so the existing backup is preserved.")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "backup.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for file in run.rglob("*"):
                if file.is_file() and file.resolve().is_relative_to(run):
                    z.write(file, file.relative_to(run.parent.parent))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise OSError("Could not verify the backup.")
        if os.name == "nt":
            archive.rename(destination)
        else:
            os.link(archive, destination)


class SaveManager:
    def __init__(self, home):
        self.home, self.app = home, home.app
        self.win = win = tk.Toplevel(self.app.root)
        win.title("Saved AIs")
        win.transient(self.app.root)
        win.grab_set()
        win.minsize(660, 420)
        win.geometry("760x490")
        win.bind("<Escape>", lambda e: win.destroy())
        body = ttk.Frame(win, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=home.title + "   /   Saved AIs", font=theme.heading_font(14)).pack(anchor="w")
        self.combo = ttk.Combobox(body, state="readonly", width=36)
        self.combo.pack(fill="x", pady=10)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.select())
        self.runs = list(home.runs)
        tools = ttk.Frame(body)
        tools.pack(fill="x")
        self.pin = ttk.Button(tools, command=self.toggle)
        self.pin.pack(side="left")
        for text, action in (("Rename", self.rename), ("Back up ZIP", self.export),
                             ("Open folder", lambda: self.app.open_folder(self.run))):
            ttk.Button(tools, text=text, command=action).pack(side="left", padx=(8, 0))
        self.tree = ttk.Treeview(body, show="headings", columns=("kind", "steps", "start", "when"), height=6)
        for key, text, width in (("kind", "Save", 125), ("steps", "Training steps", 120),
                                 ("start", "Starting point", 135), ("when", "Saved", 165)):
            self.tree.heading(key, text=text, anchor="w")
            self.tree.column(key, width=width, anchor="w")
        scroll = ttk.Scrollbar(body, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        row = ttk.Frame(body)
        row.pack(side="bottom", fill="x")
        ttk.Button(row, text="Use this AI", command=self.use).pack(side="left")
        ttk.Button(row, text="Watch save", command=self.watch).pack(side="left", padx=8)
        ttk.Button(row, text="Progress", command=self.graph).pack(side="left")
        self.resume = ttk.Button(row, text="Train from save", style="Accent.TButton", command=self.train)
        self.resume.pack(side="right")
        self.note = ttk.Label(body, style="Muted.TLabel", wraplength=610)
        self.note.pack(side="bottom", anchor="w", pady=(0, 12))
        self.tree.pack(side="left", fill="both", expand=True, pady=12)
        scroll.pack(side="right", fill="y", pady=12)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.explain())
        self.select(home.selected_run() or self.runs[0])

    def select(self, run=None):
        self.run = run or self.runs[self.combo.current()]
        self.combo.configure(values=[label(self.app.store, p) for p in self.runs])
        self.combo.current(self.runs.index(self.run))
        self.pin.configure(text="Unpin" if self.run.as_posix() in self.app.store.get("pins", []) else "Pin to top")
        self.models = list_models(self.run)
        best = self.run / "best_model.zip"
        steps = model_steps(best)
        if steps is not None:
            self.models.append(SavedModel(best, steps, False))
        self.tree.delete(*self.tree.get_children())
        for i, model in enumerate(self.models):
            cfg = model_config(model.path, self.run)
            state = cfg.get("state")
            start = f"{len(state)} positions" if isinstance(state, list) else Path(state).stem if state else "Default"
            date = datetime.fromtimestamp(model.path.stat().st_mtime).strftime("%b %d, %Y  %H:%M")
            kind = "Best tested" if model.path.name == "best_model.zip" else "Final" if model.final else "Checkpoint"
            self.tree.insert("", "end", iid=str(i), values=(kind + (" • latest" if not i else ""),
                                                           f"{model.steps:,}", start, date))
        if self.models:
            self.tree.selection_set("0")
        self.explain()

    def explain(self):
        latest = self.tree.selection() == ("0",)
        self.note.configure(text="The latest save continues this AI." if latest else
                            "Training from an earlier save creates a separate AI. All later saves are kept.")
        self.resume.configure(state="disabled" if self.home.busy else "normal")

    def rename(self):
        title = simpledialog.askstring("Rename AI", "Display name", initialvalue=label(self.app.store, self.run),
                                       parent=self.win)
        if title is None or not title.strip():
            return
        names = dict(self.app.store.get("run_labels", {}))
        names[self.run.as_posix()] = title.strip()[:48]
        self.app.store.set("run_labels", names)
        self.changed()

    def toggle(self):
        pins = set(self.app.store.get("pins", []))
        pins.symmetric_difference_update([self.run.as_posix()])
        self.app.store.set("pins", sorted(pins))
        self.changed()

    def changed(self):
        self.app.store.save()
        self.home.refresh()
        self.select(self.run)

    def use(self):
        if self.run in self.home.runs:
            self.home.history.current(self.home.runs.index(self.run))
            self.home.update_actions()
        self.win.destroy()

    def graph(self):
        self.use()
        self.app.open_graphs(self.run)

    def watch(self):
        if self.tree.selection():
            path = self.models[int(self.tree.selection()[0])].path
            self.app.start("Watch save", "play", "--model", str(path))
            self.win.destroy()

    def train(self):
        if self.tree.selection():
            model = self.models[int(self.tree.selection()[0])]
            self.use()
            self.home.begin(checkpoint=model.path)

    def export(self):
        if self.home.busy:
            messagebox.showinfo("Back up", "Save and stop training first to capture a complete run.", parent=self.win)
            return
        run = self.run
        target = filedialog.asksaveasfilename(parent=self.win, defaultextension=".zip",
                                              initialfile=f"{run.parent.name}-{run.name}.zip")
        if not target:
            return
        self.note.configure(text="Writing and verifying backup...")
        def done(message):
            if self.win.winfo_exists():
                self.note.configure(text=message)
            self.app.write(message + "\n")
        def work():
            try:
                backup(run, target)
                message = f"Backup verified at {target}"
            except (OSError, ValueError, zipfile.BadZipFile) as e:
                message = f"Backup failed. {e}"
            self.app.ui_queue.put((done, message))
        threading.Thread(target=work, daemon=False).start()
