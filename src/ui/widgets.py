"""Small Tk helpers for the launcher: hover tooltips and option forms built from src.ui.options specs."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from src.ui.options import Opt, coerce, fmt_steps
from src.ui.theme import mono_font


class Tooltip:
    """Shows `text` in a small box after the mouse rests on `widget` for half a second."""

    def __init__(self, widget, text: str, delay: int = 450, wrap: int = 340):
        self.widget, self.text, self.delay, self.wrap = widget, text, delay, wrap
        self.tip = self.job = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._cancel()
        self.job = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None

    def _show(self):
        if self.tip or not self.text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        from src.ui import theme
        t = theme.current
        tk.Label(tw, text=self.text, justify="left", wraplength=self.wrap,
                 background=t.tip_bg if t else "#ffffe0", foreground=t.tip_fg if t else "#000000",
                 relief="solid" if not t else "flat", borderwidth=1 if not t else 0,
                 padx=10 if t else 6, pady=7 if t else 4).pack()

    def _hide(self, _e=None):
        self._cancel()
        if self.tip:
            self.tip.destroy()
            self.tip = None


def tip(widget, text: str):
    Tooltip(widget, text)
    return widget


def help_icon(parent, text: str, style: str = "Help.TLabel"):
    """A little (?) that explains on hover."""
    lab = ttk.Label(parent, text="(?)", style=style, cursor="question_arrow")
    Tooltip(lab, text)
    return lab


class ChoiceBox(ttk.Combobox):
    """Read-only dropdown that shows friendly labels; `.value` is the underlying CLI value."""

    def __init__(self, parent, choices: dict, value=None, width=44, on_change=None):
        self.choices = dict(choices)
        self._rev = {v: k for k, v in self.choices.items()}
        super().__init__(parent, values=list(self.choices.values()), state="readonly", width=width)
        self.on_change = on_change
        self.bind("<<ComboboxSelected>>", lambda _e: self.on_change and self.on_change())
        self.value = value if value in self.choices else next(iter(self.choices))

    @property
    def value(self):
        return self._rev.get(self.get())

    @value.setter
    def value(self, v):
        if v in self.choices:
            self.set(self.choices[v])


class OptionForm:
    """Rows of labelled widgets for a list of Opt specs, with tooltips. Advanced options go in a section
    that opens with a 'More options' toggle. get() returns raw values; values() validates them."""

    def __init__(self, parent, opts: list[Opt], start_row: int = 0, on_change=None, advanced_later=False):
        self.opts = opts
        self.vars: dict[str, tk.Variable] = {}
        self.widgets: dict[str, tk.Widget] = {}
        self.on_change = on_change
        row = start_row
        for o in opts:
            if not o.advanced:
                self._add(parent, row, o)
                row += 1
        self.next_row = row
        self.adv_frame = None
        if not advanced_later:
            self.add_advanced(parent, row)

    def add_advanced(self, parent, row: int) -> int:
        """Put the 'More options' toggle (and its hidden rows) at `row`. Returns the next free row."""
        adv = [o for o in self.opts if o.advanced]
        if not adv:
            return row
        self.adv_open = False
        self.adv_btn = ttk.Button(parent, text="\u25B8 More options", command=self._toggle)
        self.adv_btn.grid(row=row, column=0, sticky="w", pady=(6, 2))
        tip(self.adv_btn, "Fine-tuning settings. The defaults are fine for most runs.")
        self.adv_frame = ttk.Frame(parent)
        self.adv_row = row + 1
        for i, o in enumerate(adv):
            self._add(self.adv_frame, i, o)
        self.next_row = row + 2
        return self.next_row

    def _toggle(self, show: bool | None = None):
        self.adv_open = (not self.adv_open) if show is None else show
        if self.adv_open:
            self.adv_frame.grid(row=self.adv_row, column=0, columnspan=3, sticky="w", padx=(16, 0))
            self.adv_btn.configure(text="\u25BE Fewer options")
        else:
            self.adv_frame.grid_remove()
            self.adv_btn.configure(text="\u25B8 More options")

    def _changed(self, *_a):
        if self.on_change:
            self.on_change()

    def _add(self, parent, row, o: Opt):
        if o.kind == "bool":
            var = tk.BooleanVar(value=o.default)
            w = ttk.Checkbutton(parent, text=o.label, variable=var, command=self._changed)
            w.grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
            help_icon(parent, o.tip).grid(row=row, column=2, sticky="w")
        else:
            lab = ttk.Label(parent, text=o.label)
            lab.grid(row=row, column=0, sticky="w", pady=2)
            tip(lab, o.tip)
            if o.kind == "choice":
                w = ChoiceBox(parent, o.choices, o.default, on_change=self._changed)
                var = None
            else:
                var = tk.StringVar(value=self._fmt(o, o.default))
                if o.values:
                    w = ttk.Combobox(parent, textvariable=var, values=list(o.values), width=10)
                    w.bind("<<ComboboxSelected>>", self._changed)
                elif o.kind == "int" and o.hi is not None and o.hi <= 64:
                    w = ttk.Spinbox(parent, from_=o.lo or 0, to=o.hi, textvariable=var, width=8,
                                    command=self._changed)
                else:
                    w = ttk.Entry(parent, textvariable=var, width=12)
            w.grid(row=row, column=1, sticky="w", padx=6, pady=2)
            help_icon(parent, o.tip).grid(row=row, column=2, sticky="w")
        tip(w, o.tip)
        self.vars[o.key] = var
        self.widgets[o.key] = w

    @staticmethod
    def _fmt(o: Opt, v) -> str:
        if o.kind == "steps":
            return fmt_steps(v)
        if o.kind == "float":
            return f"{float(v):g}"
        return str(v)

    def get(self) -> dict:
        """Current values as typed where possible (bad text is kept as text so values() can report it)."""
        out = {}
        for o in self.opts:
            raw = self.widgets[o.key].value if o.kind == "choice" else self.vars[o.key].get()
            try:
                out[o.key] = coerce(o, raw)
            except ValueError:
                out[o.key] = raw
        return out

    def values(self) -> dict:
        """Validated values. Raises ValueError with a message naming the option."""
        return {o.key: coerce(o, self.widgets[o.key].value if o.kind == "choice" else self.vars[o.key].get())
                for o in self.opts}

    def set(self, values: dict) -> None:
        for o in self.opts:
            if o.key not in values:
                continue
            v = values[o.key]
            if o.kind == "choice":
                self.widgets[o.key].value = v
            elif o.kind == "bool":
                self.vars[o.key].set(bool(v))
            else:
                try:
                    self.vars[o.key].set(self._fmt(o, coerce(o, v)))
                except ValueError:
                    self.vars[o.key].set(str(v))


def text_window(master, title: str, text: str, copy_label: str = "Copy"):
    """Small window with selectable text and a Copy button (used by Show command)."""
    win = tk.Toplevel(master)
    win.title(title)
    win.transient(master)
    t = tk.Text(win, height=min(12, text.count("\n") + 3), width=90, wrap="word", font=mono_font(11))
    t.insert("1.0", text)
    t.configure(state="disabled")
    t.pack(fill="both", expand=True, padx=8, pady=8)
    bar = ttk.Frame(win)
    bar.pack(fill="x", padx=8, pady=(0, 8))

    def copy():
        win.clipboard_clear()
        win.clipboard_append(text)
        btn.configure(text="Copied")

    btn = ttk.Button(bar, text=copy_label, command=copy)
    btn.pack(side="left")
    ttk.Button(bar, text="Close", command=win.destroy).pack(side="right")
    return win
