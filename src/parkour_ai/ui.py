"""Compact desktop control deck for capture, review, training, and inference."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from parkour_ai.review import SessionReviewer, TimelineReviewer
from parkour_ai.services import ProjectService

BG = "#eef2f7"
CARD = "#ffffff"
SIDEBAR = "#0b1220"
SIDEBAR_ACTIVE = "#1d4ed8"
SIDEBAR_TEXT = "#cbd5e1"
SIDEBAR_MUTED = "#64748b"
TEXT = "#0f172a"
MUTED = "#64748b"
ACCENT = "#2563eb"
ACCENT_DARK = "#1d4ed8"
SUCCESS = "#059669"
DANGER = "#dc2626"
WARN = "#d97706"
BORDER = "#d8e1ec"
CONSOLE = "#0b1220"
SOFT = "#f1f5f9"

ACTION_META = {
    "left": ("←", "LEFT", "#2563eb"),
    "right": ("→", "RIGHT", "#7c3aed"),
    "jump": ("↑", "JUMP", "#059669"),
    "slide": ("↓", "SLIDE", "#d97706"),
    "nothing": ("·", "IDLE", "#64748b"),
}


class LogView(tk.Frame):
    """Compact dark terminal with a live-status strip."""

    def __init__(self, master, title: str = "LIVE OUTPUT", **kwargs) -> None:
        super().__init__(master, bg=CONSOLE, **kwargs)
        strip = tk.Frame(self, bg="#111c30", height=24)
        strip.pack(fill="x")
        strip.pack_propagate(False)
        tk.Label(
            strip,
            text=f"● {title}",
            bg="#111c30",
            fg="#60a5fa",
            font=("Segoe UI", 8, "bold"),
            padx=9,
        ).pack(side="left")
        tk.Label(
            strip,
            text="STDOUT / STDERR",
            bg="#111c30",
            fg="#475569",
            font=("Consolas", 7),
            padx=9,
        ).pack(side="right")
        body = tk.Frame(self, bg=CONSOLE)
        body.pack(fill="both", expand=True)
        self.text = tk.Text(
            body,
            bg=CONSOLE,
            fg="#cbd5e1",
            insertbackground="#93c5fd",
            relief="flat",
            wrap="word",
            font=("Consolas", 8),
            padx=9,
            pady=6,
            height=8,
        )
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.text.configure(state="disabled")

    def set_lines(self, lines: list[str]) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", "\n".join(lines[-300:]))
        self.text.see("end")
        self.text.configure(state="disabled")


class ProcessPanel(tk.Frame):
    """Shared process header, action bar, and live log chrome."""

    def __init__(
        self,
        master,
        name: str,
        icon: str,
        title: str,
        description: str,
        service: ProjectService,
    ) -> None:
        super().__init__(master, bg=BG)
        self.name = name
        self.service = service
        self.log_count = -1

        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", pady=(0, 5))
        tk.Label(header, text=icon, bg=BG, fg=ACCENT, font=("Segoe UI Symbol", 16, "bold")).pack(
            side="left", padx=(0, 7)
        )
        tk.Label(header, text=title, bg=BG, fg=TEXT, font=("Segoe UI", 15, "bold")).pack(side="left")
        self.state = tk.StringVar(value="○ IDLE")
        self.badge = tk.Label(
            header,
            textvariable=self.state,
            bg="#e2e8f0",
            fg=MUTED,
            padx=8,
            pady=2,
            font=("Segoe UI", 7, "bold"),
        )
        self.badge.pack(side="right")
        self.header_actions = tk.Frame(header, bg=BG)
        self.header_actions.pack(side="right", padx=(0, 8))

        tk.Label(
            self,
            text=description,
            bg=BG,
            fg=MUTED,
            justify="left",
            font=("Segoe UI", 8),
            wraplength=810,
        ).pack(fill="x", pady=(0, 7))

        self.buttons = tk.Frame(self, bg=BG)
        self.buttons.pack(fill="x", pady=(0, 7))
        self.log = LogView(self)
        self.log.pack(fill="both", expand=True)

    def button(self, text: str, command, color: str = ACCENT) -> tk.Button:
        button = tk.Button(
            self.buttons,
            text=text,
            command=command,
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            relief="flat",
            padx=11,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            borderwidth=0,
        )
        button.pack(side="left", padx=(0, 6))
        return button

    def header_button(self, text: str, command) -> tk.Button:
        button = tk.Button(
            self.header_actions,
            text=text,
            command=command,
            bg=SOFT,
            fg=TEXT,
            activebackground="#e2e8f0",
            activeforeground=TEXT,
            relief="flat",
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            borderwidth=0,
        )
        button.pack(side="left", padx=(4, 0))
        return button

    def set_running(self, running: bool) -> None:
        self.state.set("● RUNNING" if running else "○ IDLE")
        self.badge.configure(
            bg="#dcfce7" if running else "#e2e8f0",
            fg=SUCCESS if running else MUTED,
        )

    def refresh_log(self) -> None:
        lines = self.service.logs(self.name)
        if len(lines) != self.log_count:
            self.log_count = len(lines)
            self.log.set_lines(lines)


class ParkourUI:
    def __init__(self, root: tk.Tk, service: ProjectService) -> None:
        self.root = root
        self.service = service
        self.root.title("PARKOUR AI · Control Deck")
        self.root.geometry("1000x690")
        self.root.minsize(900, 620)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        self._nav_buttons: dict[str, tk.Button] = {}
        self._pages: dict[str, tk.Frame] = {}
        self._process_panels: dict[str, ProcessPanel] = {}
        self._last_status_refresh = 0.0
        self._was_running: dict[str, bool] = {}
        self._action_vars: dict[str, tk.StringVar] = {}
        self._action_bars: dict[str, tk.DoubleVar] = {}

        self._setup_style()
        self._build_shell()
        self._build_overview()
        self._build_collect()
        self._build_review()
        self._build_train()
        self._build_inference()
        self._build_settings()
        self.show_page("overview")
        self._bind_shortcuts()
        self._refresh_status(force=True)
        self.root.after(350, self._poll)

    # ------------------------------------------------------------------ style

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 9))
        style.configure(
            "Treeview",
            background=CARD,
            fieldbackground=CARD,
            foreground=TEXT,
            rowheight=24,
            font=("Segoe UI", 8),
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 8, "bold"),
            background="#e8eef9",
            foreground="#334155",
            relief="flat",
        )
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", TEXT)])
        style.configure("TButton", font=("Segoe UI", 8), padding=(8, 4))
        style.configure(
            "Signal.Horizontal.TProgressbar",
            troughcolor="#e8eef9",
            background=ACCENT,
            thickness=4,
            borderwidth=0,
        )

    # ------------------------------------------------------------------- shell

    def _build_shell(self) -> None:
        header = tk.Frame(self.root, bg=CARD, height=66)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="◈",
            bg=CARD,
            fg=ACCENT,
            font=("Segoe UI Symbol", 22, "bold"),
        ).pack(side="left", padx=(18, 6))
        left = tk.Frame(header, bg=CARD)
        left.pack(side="left", pady=8)
        tk.Label(left, text="PARKOUR AI", bg=CARD, fg=TEXT, font=("Segoe UI", 19, "bold")).pack(anchor="w")
        tk.Label(
            left,
            text="BEHAVIOR CLONING CONTROL DECK",
            bg=CARD,
            fg=MUTED,
            font=("Consolas", 7),
        ).pack(anchor="w")

        right = tk.Frame(header, bg=CARD)
        right.pack(side="right", padx=18)
        self.header_model = tk.StringVar(value="◈ reading best.pt …")
        tk.Label(
            right,
            textvariable=self.header_model,
            bg="#eff6ff",
            fg=ACCENT_DARK,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
        ).pack(side="right", padx=(8, 0))
        self.header_state = tk.StringVar(value="● READY")
        tk.Label(
            right,
            textvariable=self.header_state,
            bg="#ecfdf5",
            fg=SUCCESS,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
        ).pack(side="right")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)
        sidebar = tk.Frame(body, bg=SIDEBAR, width=168)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Label(
            sidebar,
            text="WORKSPACE",
            bg=SIDEBAR,
            fg=SIDEBAR_MUTED,
            font=("Consolas", 7, "bold"),
        ).pack(anchor="w", padx=16, pady=(16, 6))
        for name, icon, label in [
            ("overview", "⌂", "Overview"),
            ("collect", "◉", "Capture"),
            ("review", "▤", "Review"),
            ("train", "◈", "Train"),
            ("inference", "▶", "Deploy"),
            ("settings", "⚙", "Settings"),
        ]:
            button = tk.Button(
                sidebar,
                text=f"  {icon}   {label}",
                anchor="w",
                command=lambda page=name: self.show_page(page),
                bg=SIDEBAR,
                fg=SIDEBAR_TEXT,
                activebackground=SIDEBAR_ACTIVE,
                activeforeground="white",
                relief="flat",
                padx=12,
                pady=9,
                font=("Segoe UI", 9),
                cursor="hand2",
                borderwidth=0,
            )
            button.pack(fill="x", padx=7, pady=1)
            self._nav_buttons[name] = button

        footer = tk.Frame(sidebar, bg=SIDEBAR)
        footer.pack(side="bottom", fill="x", padx=14, pady=14)
        self.sidebar_mode = tk.StringVar(value="● AUTO-FOCUS ON")
        tk.Label(
            footer,
            textvariable=self.sidebar_mode,
            bg=SIDEBAR,
            fg="#34d399" if self.service.auto_focus else SIDEBAR_MUTED,
            font=("Consolas", 7, "bold"),
        ).pack(anchor="w")
        tk.Label(
            footer,
            text="MuMu is activated automatically.\nForeground is optional for ADB play.",
            bg=SIDEBAR,
            fg=SIDEBAR_MUTED,
            justify="left",
            font=("Segoe UI", 7),
        ).pack(anchor="w", pady=(4, 0))

        self.content = tk.Frame(body, bg=BG)
        self.content.pack(side="left", fill="both", expand=True, padx=16, pady=12)

    def _bind_shortcuts(self) -> None:
        pages = ("overview", "collect", "review", "train", "inference", "settings")
        for index, name in enumerate(pages, start=1):
            self.root.bind(f"<Control-Key-{index}>", lambda _event, page=name: self.show_page(page))
        self.root.bind("<F5>", lambda _event: self._refresh_all())

    def _page(self, name: str) -> tk.Frame:
        frame = tk.Frame(self.content, bg=BG)
        self._pages[name] = frame
        return frame

    def show_page(self, name: str) -> None:
        for page in self._pages.values():
            page.pack_forget()
        self._pages[name].pack(fill="both", expand=True)
        for key, button in self._nav_buttons.items():
            button.configure(
                bg=SIDEBAR_ACTIVE if key == name else SIDEBAR,
                fg="white" if key == name else SIDEBAR_TEXT,
            )

    # --------------------------------------------------------------- widgets

    def _card(self, master, **pack) -> tk.Frame:
        card = tk.Frame(master, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        if pack:
            card.pack(**pack)
        return card

    def _page_header(
        self,
        page: tk.Frame,
        icon: str,
        title: str,
        subtitle: str,
        buttons: list[tuple[str, Any]] | None = None,
    ) -> tk.Frame:
        header = tk.Frame(page, bg=BG)
        header.pack(fill="x", pady=(0, 7))
        tk.Label(header, text=icon, bg=BG, fg=ACCENT, font=("Segoe UI Symbol", 16, "bold")).pack(
            side="left", padx=(0, 6)
        )
        text = tk.Frame(header, bg=BG)
        text.pack(side="left")
        tk.Label(text, text=title, bg=BG, fg=TEXT, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(text, text=subtitle, bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        if buttons:
            actions = tk.Frame(header, bg=BG)
            actions.pack(side="right")
            for label, command in buttons:
                self._button(actions, label, command, soft=True).pack(side="left", padx=(5, 0))
        return header

    @staticmethod
    def _button(
        master,
        text: str,
        command,
        *,
        color: str = ACCENT,
        soft: bool = False,
        small: bool = False,
    ) -> tk.Button:
        return tk.Button(
            master,
            text=text,
            command=command,
            bg=SOFT if soft else color,
            fg=TEXT if soft else "white",
            activebackground="#e2e8f0" if soft else color,
            activeforeground=TEXT if soft else "white",
            relief="flat",
            padx=8 if small else 11,
            pady=3 if small else 5,
            font=("Segoe UI", 7 if small else 9, "bold"),
            cursor="hand2",
            borderwidth=0,
        )

    def _chip(self, master, text: str, color: str = "#e2e8f0", fg: str = "#334155") -> tk.Label:
        return tk.Label(
            master,
            text=text,
            bg=color,
            fg=fg,
            font=("Consolas", 7, "bold"),
            padx=6,
            pady=2,
        )

    # -------------------------------------------------------------- overview

    def _build_overview(self) -> None:
        page = self._page("overview")
        self._page_header(
            page,
            "⌂",
            "Overview",
            "Capture demonstrations, curate labels, train, and deploy from one place.",
            [("↻ REFRESH", self._refresh_all)],
        )

        cards = tk.Frame(page, bg=BG)
        cards.pack(fill="x")
        self.overview_sessions = tk.StringVar(value="—")
        self.overview_samples = tk.StringVar(value="—")
        self.overview_model = tk.StringVar(value="—")
        self.overview_score = tk.StringVar(value="—")
        specs = [
            ("▣", "SESSIONS", self.overview_sessions, ACCENT),
            ("◉", "SAMPLES", self.overview_samples, "#7c3aed"),
            ("◈", "BEST MODEL", self.overview_model, SUCCESS),
            ("⚡", "MACRO F1", self.overview_score, WARN),
        ]
        for index, (icon, label, variable, color) in enumerate(specs):
            card = self._card(cards, side="left", fill="x", expand=True, padx=(0, 8) if index < 3 else 0)
            row = tk.Frame(card, bg=CARD)
            row.pack(fill="x", padx=11, pady=(8, 0))
            tk.Label(row, text=icon, bg=CARD, fg=color, font=("Segoe UI Symbol", 11, "bold")).pack(side="left")
            tk.Label(row, text=label, bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(
                side="left", padx=(5, 0)
            )
            tk.Label(
                card,
                textvariable=variable,
                bg=CARD,
                fg=TEXT,
                font=("Segoe UI", 17, "bold"),
            ).pack(anchor="w", padx=11, pady=(1, 8))

        quick = self._card(page, fill="x", pady=(8, 0))
        top = tk.Frame(quick, bg=CARD)
        top.pack(fill="x", padx=11, pady=(7, 4))
        tk.Label(top, text="QUICK ACTIONS", bg=CARD, fg=TEXT, font=("Consolas", 8, "bold")).pack(side="left")
        self.quick_status = tk.StringVar(value="")
        tk.Label(top, textvariable=self.quick_status, bg=CARD, fg=MUTED, font=("Segoe UI", 7)).pack(
            side="right"
        )
        bar = tk.Frame(quick, bg=CARD)
        bar.pack(fill="x", padx=11, pady=(0, 9))
        for text, command, color in [
            ("◉ CAPTURE", lambda: self.show_page("collect"), ACCENT),
            ("▤ REVIEW", lambda: self.show_page("review"), "#7c3aed"),
            ("◈ TRAIN", lambda: self.show_page("train"), SUCCESS),
            ("▷ DRY RUN", self._start_play_dry, "#0891b2"),
            ("⌖ FOCUS MUMU", self._focus_game, "#475569"),
            ("■ STOP ALL", self._stop_all, DANGER),
        ]:
            self._button(bar, text, command, color=color).pack(side="left", padx=(0, 5))

        columns = tk.Frame(page, bg=BG)
        columns.pack(fill="both", expand=True, pady=(8, 0))
        columns.grid_columnconfigure(0, weight=3)
        columns.grid_columnconfigure(1, weight=2)
        columns.grid_rowconfigure(0, weight=1)

        pipeline = self._card(columns)
        pipeline.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(
            pipeline, text="PIPELINE", bg=CARD, fg=TEXT, font=("Consolas", 8, "bold")
        ).pack(anchor="w", padx=11, pady=(7, 4))
        steps = tk.Frame(pipeline, bg=CARD)
        steps.pack(fill="both", expand=True, padx=7, pady=(0, 8))
        for index, (number, title, detail) in enumerate(
            [
                ("01", "CAPTURE", "A / D / W / S demos"),
                ("02", "REVIEW", "Keep or drop frames"),
                ("03", "TRAIN", "Auto-resume best.pt"),
                ("04", "DEPLOY", "Dry-run, then live"),
            ]
        ):
            item = tk.Frame(steps, bg=CARD)
            item.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(
                item,
                text=number,
                bg="#dbeafe",
                fg=ACCENT_DARK,
                font=("Consolas", 8, "bold"),
                padx=6,
                pady=1,
            ).pack(anchor="w")
            tk.Label(item, text=title, bg=CARD, fg=TEXT, font=("Segoe UI", 9, "bold")).pack(
                anchor="w", pady=(4, 1)
            )
            tk.Label(
                item,
                text=detail,
                bg=CARD,
                fg=MUTED,
                justify="left",
                wraplength=125,
                font=("Segoe UI", 7),
            ).pack(anchor="w")

        signal = self._card(columns)
        signal.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            signal, text="ACTION SIGNAL", bg=CARD, fg=TEXT, font=("Consolas", 8, "bold")
        ).pack(anchor="w", padx=11, pady=(7, 4))
        for action, (symbol, label, color) in ACTION_META.items():
            row = tk.Frame(signal, bg=CARD)
            row.pack(fill="x", padx=11, pady=1)
            tk.Label(row, text=f"{symbol} {label}", bg=CARD, fg=color, width=8, anchor="w", font=("Consolas", 7, "bold")).pack(side="left")
            variable = tk.StringVar(value="0")
            tk.Label(row, textvariable=variable, bg=CARD, fg=TEXT, font=("Consolas", 7)).pack(side="right")
            bar_var = tk.DoubleVar(value=0.0)
            bar = ttk.Progressbar(row, variable=bar_var, maximum=1.0, style="Signal.Horizontal.TProgressbar")
            bar.pack(side="left", fill="x", expand=True, padx=5)
            self._action_vars[action] = variable
            self._action_bars[action] = bar_var
        self.status_line = tk.StringVar(value="Waiting for data…")
        tk.Label(
            signal,
            textvariable=self.status_line,
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 7),
            wraplength=260,
            justify="left",
        ).pack(anchor="w", padx=11, pady=(5, 7))

    # --------------------------------------------------------------- capture

    def _build_collect(self) -> None:
        page = self._page("collect")
        self._page_header(
            page,
            "◉",
            "Capture",
            "Record keyboard demonstrations and automatic idle labels at 25 FPS.",
            [("⌖ FOCUS MUMU", self._focus_game), ("▤ DATA", self._open_data)],
        )
        keymap = self._card(page, fill="x", pady=(0, 7))
        row = tk.Frame(keymap, bg=CARD)
        row.pack(fill="x", padx=10, pady=6)
        tk.Label(row, text="KEYMAP", bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(side="left", padx=(0, 8))
        for text, fg in [
            ("A ← LEFT", "#1d4ed8"),
            ("D → RIGHT", "#6d28d9"),
            ("W ↑ JUMP", "#047857"),
            ("S ↓ SLIDE", "#b45309"),
            ("SPACE PAUSE", "#334155"),
            ("F9 COLLISION", "#be123c"),
            ("F10 UNDO MARK", "#334155"),
            ("F11 UNDO SAMPLE", "#7c3aed"),
            ("ESC STOP", "#334155"),
            ("NO KEY = IDLE", "#475569"),
        ]:
            self._chip(row, text, fg=fg).pack(side="left", padx=(0, 4))

        panel = ProcessPanel(
            page,
            "collect",
            "◉",
            "Session recorder",
            "Auto-focus activates MuMu when capture starts. Keep the game window visible and play normally; "
            "idle is inferred automatically, so no N key is needed.",
            self.service,
        )
        panel.pack(fill="both", expand=True)
        panel.button("▶ START CAPTURE", self._start_collect, SUCCESS)
        panel.button("↶ UNDO LAST SAMPLE", self._undo_last_sample, "#7c3aed")
        panel.button("■ STOP", self._stop_collect, DANGER)
        panel.button("⌖ FOCUS MUMU", self._focus_game, "#475569")
        panel.button("▤ OPEN DATA", self._open_data, "#64748b")
        self.undo_status = tk.StringVar(value="")
        tk.Label(
            panel.buttons,
            textvariable=self.undo_status,
            bg=BG,
            fg="#7c3aed",
            font=("Consolas", 7, "bold"),
        ).pack(side="left", padx=(8, 0))
        self._process_panels["collect"] = panel

    # ---------------------------------------------------------------- review

    def _build_review(self) -> None:
        page = self._page("review")
        self._page_header(
            page,
            "▤",
            "Review",
            "Curation is reversible: reject writes an event, never deletes PNG files.",
            [("↻ REFRESH", self._refresh_sessions), ("▤ DATA", self._open_data)],
        )
        note = self._card(page, fill="x", pady=(0, 7))
        tk.Label(
            note,
            text="Double-click a session to review one card at a time. Use the idle filter to clean menus, "
            "loading screens, and game-over frames.",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=10, pady=6)

        columns = ("session", "time", "samples", "actions", "source", "rejected")
        frame = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        frame.pack(fill="both", expand=True)
        self.session_tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        headings = {
            "session": "SESSION",
            "time": "CAPTURED",
            "samples": "SAMPLES",
            "actions": "ACTIONS",
            "source": "SOURCE",
            "rejected": "REJECTED",
        }
        widths = {"session": 205, "time": 120, "samples": 65, "actions": 245, "source": 90, "rejected": 70}
        for column in columns:
            self.session_tree.heading(column, text=headings[column])
            self.session_tree.column(
                column,
                width=widths[column],
                anchor="w" if column in {"session", "actions"} else "center",
            )
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.session_tree.yview)
        self.session_tree.configure(yscrollcommand=scroll.set)
        self.session_tree.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)
        scroll.pack(side="right", fill="y")
        self.session_tree.bind("<Double-1>", lambda _event: self._open_review())

        bar = tk.Frame(page, bg=BG)
        bar.pack(fill="x", pady=(7, 0))
        self._button(bar, "▤ REVIEW SAMPLES", self._open_review, color="#7c3aed").pack(side="left")
        self._button(bar, "〰 TIMELINE", self._open_timeline, soft=True).pack(side="left", padx=5)
        self.review_status = tk.StringVar(value="")
        tk.Label(bar, textvariable=self.review_status, bg=BG, fg=MUTED, font=("Consolas", 7, "bold")).pack(
            side="right"
        )
        self._refresh_sessions()

    # ----------------------------------------------------------------- train

    def _build_train(self) -> None:
        page = self._page("train")
        self._page_header(
            page,
            "◈",
            "Train",
            "ResNet18 behavioral cloning with session-level validation and class balancing.",
            [("▤ ARTIFACTS", self._open_artifacts)],
        )
        model_card = self._card(page, fill="x", pady=(0, 7))
        top = tk.Frame(model_card, bg=CARD)
        top.pack(fill="x", padx=10, pady=(7, 3))
        tk.Label(top, text="◈", bg=CARD, fg=ACCENT, font=("Segoe UI Symbol", 12, "bold")).pack(side="left")
        tk.Label(top, text="ACTIVE CHECKPOINT", bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(
            side="left", padx=(5, 0)
        )
        self.train_model_info = tk.StringVar(value="artifacts/best.pt")
        tk.Label(top, textvariable=self.train_model_info, bg=CARD, fg=TEXT, font=("Segoe UI", 8, "bold")).pack(
            side="right"
        )
        metrics = tk.Frame(model_card, bg=CARD)
        metrics.pack(fill="x", padx=10, pady=(0, 7))
        self.train_f1 = tk.StringVar(value="—")
        self.train_acc = tk.StringVar(value="—")
        self.train_size = tk.StringVar(value="—")
        for label, variable, color in [
            ("MACRO F1", self.train_f1, WARN),
            ("ACCURACY", self.train_acc, SUCCESS),
            ("SIZE", self.train_size, ACCENT),
        ]:
            block = tk.Frame(metrics, bg=CARD)
            block.pack(side="left", padx=(0, 18))
            tk.Label(block, text=label, bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(anchor="w")
            tk.Label(block, textvariable=variable, bg=CARD, fg=color, font=("Segoe UI", 11, "bold")).pack(
                anchor="w"
            )

        self.rl_status = tk.StringVar(value="○ IDLE")
        rl_card = self._card(page, fill="x", pady=(0, 7))
        rl_row = tk.Frame(rl_card, bg=CARD)
        rl_row.pack(fill="x", padx=10, pady=6)
        tk.Label(rl_row, text="RL", bg=CARD, fg="#7c3aed", font=("Segoe UI Symbol", 10, "bold")).pack(side="left")
        tk.Label(rl_row, text="PPO FINE-TUNE", bg=CARD, fg=TEXT, font=("Consolas", 8, "bold")).pack(
            side="left", padx=(5, 8)
        )
        tk.Label(rl_row, textvariable=self.rl_status, bg=CARD, fg=MUTED,
                 font=("Consolas", 7, "bold")).pack(side="left")
        self._button(rl_row, "▤ LOG", self._show_rl_log, soft=True, small=True).pack(side="right", padx=(4, 0))
        self._button(rl_row, "■ STOP", self._stop_rl, color=DANGER, small=True).pack(side="right", padx=(4, 0))
        self._button(rl_row, "▶ START PPO", self._start_rl, color="#7c3aed", small=True).pack(side="right")

        panel = ProcessPanel(
            page,
            "train",
            "◈",
            "Training run",
            "Auto-resume from best.pt; only the best validation epoch is kept. When the validation "
            "session changes, weights are reused but scoring restarts on the new dataset.",
            self.service,
        )
        panel.pack(fill="both", expand=True)
        panel.button("▶ START TRAINING", self._start_train, SUCCESS)
        panel.button("■ STOP", self._stop_train, DANGER)
        panel.button("▤ OPEN ARTIFACTS", self._open_artifacts, "#64748b")
        self._process_panels["train"] = panel

    # ------------------------------------------------------------- inference

    def _build_inference(self) -> None:
        page = self._page("inference")
        self._page_header(
            page,
            "▶",
            "Deploy",
            "Pick the runtime, then launch a dry-run or live session. Backend changes apply to the next launch.",
            [("⌖ FOCUS MUMU", self._focus_game), ("▤ ARTIFACTS", self._open_artifacts)],
        )

        self.play_backend = tk.StringVar(value=self.service.play_backend)
        self.ov_precision = tk.StringVar(value=self.service.ov_precision)
        self.ir_status = tk.StringVar(value="checking IR…")
        self.export_state = tk.StringVar(value="")
        self.backend_buttons: dict[str, tk.Button] = {}
        self.precision_buttons: dict[str, tk.Button] = {}

        runtime = self._card(page, fill="x", pady=(0, 7))
        first = tk.Frame(runtime, bg=CARD)
        first.pack(fill="x", padx=10, pady=(7, 3))
        tk.Label(first, text="INFERENCE BACKEND", bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(
            side="left", padx=(0, 8)
        )
        for value, label in (("torch", "⚡ TORCH · CUDA"), ("openvino", "◉ OPENVINO · CPU")):
            button = tk.Button(
                first,
                text=label,
                command=lambda item=value: self._set_backend(item),
                relief="flat",
                padx=9,
                pady=4,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                borderwidth=0,
            )
            button.pack(side="left", padx=(0, 4))
            self.backend_buttons[value] = button

        second = tk.Frame(runtime, bg=CARD)
        second.pack(fill="x", padx=10, pady=(0, 7))
        tk.Label(second, text="OV PRECISION", bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(
            side="left", padx=(0, 8)
        )
        for value, label in (("int8", "INT8 · FAST"), ("fp32", "FP32 · EXACT")):
            button = tk.Button(
                second,
                text=label,
                command=lambda item=value: self._set_precision(item),
                relief="flat",
                padx=8,
                pady=3,
                font=("Segoe UI", 7, "bold"),
                cursor="hand2",
                borderwidth=0,
            )
            button.pack(side="left", padx=(0, 4))
            self.precision_buttons[value] = button
        tk.Label(
            second, textvariable=self.ir_status, bg=CARD, fg=MUTED, font=("Segoe UI", 7)
        ).pack(side="left", padx=(8, 0))
        self._button(second, "⇩ EXPORT IR", self._start_export_ir, color="#7c3aed", small=True).pack(
            side="right", padx=(4, 0)
        )
        self._button(second, "▤ IR DIR", self._open_ir_folder, soft=True, small=True).pack(
            side="right", padx=(4, 0)
        )
        self._button(second, "▤ EXPORT LOG", self._show_export_log, soft=True, small=True).pack(side="right")
        tk.Label(
            second, textvariable=self.export_state, bg=CARD, fg="#7c3aed", font=("Consolas", 7, "bold")
        ).pack(side="right", padx=(0, 6))

        modes = self._card(page, fill="x", pady=(0, 7))
        row = tk.Frame(modes, bg=CARD)
        row.pack(fill="x", padx=10, pady=6)
        tk.Label(row, text="OUTPUT MODE", bg=CARD, fg=MUTED, font=("Consolas", 7, "bold")).pack(
            side="left", padx=(0, 8)
        )
        self._chip(row, "▷ DRY RUN · NO INPUT", fg="#0e7490").pack(side="left", padx=(0, 4))
        self._chip(row, "⚡ LIVE · KEYBOARD INPUT", fg="#b91c1c").pack(side="left", padx=(0, 4))
        self._chip(row, "⌖ AUTO-FOCUS · BEST EFFORT", fg="#334155").pack(side="left")

        panel = ProcessPanel(
            page,
            "play",
            "▶",
            "Policy runtime",
            "Dry-run prints predictions without input. Live execution sends keyboard actions; "
            "make sure the game is already running. OpenVINO runs on CPU; Torch uses CUDA.",
            self.service,
        )
        panel.pack(fill="both", expand=True)
        panel.button("▷ DRY RUN", self._start_play_dry, "#0891b2")
        panel.button("⚡ LIVE EXECUTE", self._start_play_execute, DANGER)
        panel.button("■ STOP", self._stop_play, "#475569")
        panel.button("⌖ FOCUS MUMU", self._focus_game, "#64748b")
        self._process_panels["play"] = panel
        self._refresh_backend_buttons()
        self._refresh_openvino_status(self.service.openvino_status())

    def _refresh_backend_buttons(self) -> None:
        for value, button in self.backend_buttons.items():
            active = self.play_backend.get() == value
            button.configure(
                bg=ACCENT if active else SOFT,
                fg="white" if active else TEXT,
                activebackground=ACCENT if active else "#e2e8f0",
                activeforeground="white" if active else TEXT,
            )
        ov_active = self.play_backend.get() == "openvino"
        for value, button in self.precision_buttons.items():
            active = self.ov_precision.get() == value
            button.configure(
                bg="#7c3aed" if active and ov_active else (SOFT if not active else "#c4b5fd"),
                fg="white" if active else TEXT,
                state="normal" if ov_active else "disabled",
                activebackground="#7c3aed" if active else "#e2e8f0",
                activeforeground="white" if active else TEXT,
            )

    def _set_backend(self, value: str) -> None:
        self.play_backend.set(value)
        self._refresh_backend_buttons()

    def _set_precision(self, value: str) -> None:
        self.play_backend.set("openvino")
        self.ov_precision.set(value)
        self._refresh_backend_buttons()

    def _refresh_openvino_status(self, status: dict | None = None) -> None:
        status = status or self.service.openvino_status()
        files = status.get("files", {})
        int8 = files.get("int8", {}).get("exists")
        fp32 = files.get("fp32", {}).get("exists")
        self.ir_status.set(f"INT8 {'✓' if int8 else '✗'}  FP32 {'✓' if fp32 else '✗'}")
        if status.get("export_running"):
            self.export_state.set("EXPORTING…")
        elif int8 or fp32:
            self.export_state.set("IR READY")
        else:
            self.export_state.set("NO IR")

    def _start_export_ir(self) -> None:
        try:
            self.service.start("export_openvino", precision="both")
        except Exception as exc:
            messagebox.showerror("IR export failed", str(exc), parent=self.root)
            return
        self.export_state.set("EXPORTING…")
        self._sync_process_state()

    def _open_ir_folder(self) -> None:
        try:
            self.service.open_openvino_folder()
        except Exception as exc:
            messagebox.showerror("Open folder failed", str(exc), parent=self.root)

    def _show_export_log(self) -> None:
        top = tk.Toplevel(self.root)
        top.title("OpenVINO export log")
        top.geometry("760x420")
        top.configure(bg=BG)
        view = LogView(top, "OPENVINO EXPORT")
        view.pack(fill="both", expand=True, padx=10, pady=10)

        def poll() -> None:
            if not top.winfo_exists():
                return
            view.set_lines(self.service.logs("export_openvino")[-300:])
            top.after(500, poll)

        poll()

    # --------------------------------------------------------------- settings

    def _build_settings(self) -> None:
        page = self._page("settings")
        self._page_header(
            page,
            "⚙",
            "Settings",
            "Editable defaults saved to config.yaml. Restart running tasks to apply changes.",
        )
        self.setting_vars: dict[str, tk.StringVar] = {
            key: tk.StringVar() for key in (
                "screenshot", "control", "adb_serial", "backend", "ov_precision",
                "confidence_threshold", "play_interval_ms", "collector_interval_ms",
                "training_epochs",
            )
        }

        card = self._card(page, fill="x", pady=(0, 8))
        tk.Label(card, text="RUNTIME", bg=CARD, fg=TEXT, font=("Consolas", 8, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w", padx=12, pady=(9, 6)
        )

        def add_field(row: int, column: int, label: str, key: str, values=None, width=16):
            tk.Label(card, text=label, bg=CARD, fg=MUTED, font=("Segoe UI", 8)).grid(
                row=row, column=column, sticky="w", padx=(12, 6), pady=4
            )
            if values:
                widget = ttk.Combobox(card, textvariable=self.setting_vars[key], values=list(values),
                                      state="readonly", width=width)
            else:
                widget = tk.Entry(card, textvariable=self.setting_vars[key], width=width,
                                  bg=SOFT, relief="flat", font=("Consolas", 9))
            widget.grid(row=row, column=column + 1, sticky="w", padx=(0, 18), pady=4)

        add_field(1, 0, "Capture source", "screenshot", ("window", "scrcpy"))
        add_field(1, 2, "Control", "control", ("keyboard", "maatouch"))
        add_field(2, 0, "ADB serial", "adb_serial", width=22)
        add_field(2, 2, "Inference backend", "backend", ("torch", "openvino"))
        add_field(3, 0, "OpenVINO precision", "ov_precision", ("int8", "fp32"))
        add_field(3, 2, "Confidence threshold", "confidence_threshold")
        add_field(4, 0, "Play interval (ms)", "play_interval_ms")
        add_field(4, 2, "Collector interval (ms)", "collector_interval_ms")
        add_field(5, 0, "Training epochs", "training_epochs")

        note = self._card(page, fill="x", pady=(0, 8))
        tk.Label(
            note,
            text="Capture source must match the data used to train best.pt. Switching window ↔ scrcpy "
                 "requires collecting new data and retraining. Empty ADB serial auto-selects the only device.",
            bg=CARD, fg=MUTED, justify="left", wraplength=860, font=("Segoe UI", 8),
        ).pack(anchor="w", padx=12, pady=8)

        bar = tk.Frame(page, bg=BG)
        bar.pack(fill="x")
        self._button(bar, "✓ SAVE SETTINGS", self._save_settings, color=SUCCESS).pack(side="left")
        self._button(bar, "↻ RELOAD", self._load_settings_form, soft=True).pack(side="left", padx=6)
        self.settings_status = tk.StringVar(value="")
        tk.Label(bar, textvariable=self.settings_status, bg=BG, fg=MUTED,
                 font=("Consolas", 8, "bold")).pack(side="left", padx=10)
        self._load_settings_form()

    def _load_settings_form(self) -> None:
        values = self.service.settings()
        for key, variable in self.setting_vars.items():
            variable.set(str(values.get(key, "")))
        self.settings_status.set("loaded")

    def _save_settings(self) -> None:
        raw = {key: variable.get().strip() for key, variable in self.setting_vars.items()}
        try:
            values = {
                "screenshot": raw["screenshot"],
                "control": raw["control"],
                "adb_serial": raw["adb_serial"],
                "backend": raw["backend"],
                "ov_precision": raw["ov_precision"],
                "confidence_threshold": float(raw["confidence_threshold"]),
                "play_interval_ms": int(raw["play_interval_ms"]),
                "collector_interval_ms": int(raw["collector_interval_ms"]),
                "training_epochs": int(raw["training_epochs"]),
            }
            saved = self.service.update_settings(values)
        except Exception as exc:
            messagebox.showerror("Settings not saved", str(exc), parent=self.root)
            return
        self.play_backend.set(saved["backend"])
        self.ov_precision.set(saved["ov_precision"])
        self._refresh_backend_buttons()
        self.settings_status.set("saved · restart tasks to apply")
        model = self.service.status().get("best_model", {})
        sources = {str(item).casefold() for item in (model.get("observation_sources") or [])}
        if sources and saved["screenshot"].casefold() not in sources:
            messagebox.showwarning(
                "Capture source mismatch",
                f"best.pt was trained on {sorted(sources)}. Collect new data with "
                f"{saved['screenshot']!r} before deploying it.",
                parent=self.root,
            )

    # --------------------------------------------------------------- actions

    def _run_start(
        self,
        name: str,
        execute: bool = False,
        *,
        backend: str | None = None,
        precision: str | None = None,
    ) -> None:
        if name in {"collect", "play"} and self.service.auto_focus:
            if self.service.focus_game():
                self.quick_status.set("MuMu focused.")
                self.root.update_idletasks()
                time.sleep(0.15)
        try:
            self.service.start(name, execute=execute, backend=backend, precision=precision)
        except Exception as exc:
            messagebox.showerror("Start failed", str(exc), parent=self.root)
            return
        self._sync_process_state()
        self._poll()

    def _start_collect(self) -> None:
        self._run_start("collect")

    def _stop_collect(self) -> None:
        self.service.stop("collect")
        self._refresh_sessions()
        self._sync_process_state()

    def _undo_last_sample(self) -> None:
        if not self.service.request_undo_last_sample():
            self.undo_status.set("not collecting")
            return
        self.undo_status.set("undo requested…")
        self.root.after(1500, lambda: self.undo_status.set("check log for result"))

    def _start_train(self) -> None:
        self._run_start("train")

    def _stop_train(self) -> None:
        self.service.stop("train")
        self._sync_process_state()
        self._refresh_status(force=True)

    def _start_rl(self) -> None:
        try:
            self.service.focus_game()
            self.service.start("train_rl")
        except Exception as exc:
            messagebox.showerror("RL start failed", str(exc), parent=self.root)
            return
        self._sync_process_state()

    def _stop_rl(self) -> None:
        self.service.stop("train_rl")
        self._sync_process_state()

    def _show_rl_log(self) -> None:
        top = tk.Toplevel(self.root)
        top.title("PPO training log")
        top.geometry("760x420")
        top.configure(bg=BG)
        view = LogView(top, "PPO TRAINING")
        view.pack(fill="both", expand=True, padx=10, pady=10)

        def poll() -> None:
            if not top.winfo_exists():
                return
            view.set_lines(self.service.logs("train_rl")[-300:])
            top.after(500, poll)

        poll()

    def _start_play_dry(self) -> None:
        self._run_start(
            "play",
            execute=False,
            backend=self.play_backend.get(),
            precision=self.ov_precision.get(),
        )

    def _start_play_execute(self) -> None:
        backend = self.play_backend.get()
        precision = self.ov_precision.get()
        runtime = "OpenVINO CPU" if backend == "openvino" else "PyTorch CUDA"
        if not messagebox.askyesno(
            "Live execute",
            f"Runtime: {runtime}" + (f" ({precision.upper()})" if backend == "openvino" else "") + "\n"
            "The model will send real keyboard actions to the game.\n"
            "Make sure the game is already running and MuMu stays focused.\n\nContinue?",
            parent=self.root,
        ):
            return
        self._run_start("play", execute=True, backend=backend, precision=precision)

    def _stop_play(self) -> None:
        self.service.stop("play")
        self._sync_process_state()

    def _stop_all(self) -> None:
        self.service.stop_all()
        self._refresh_sessions()
        self._refresh_status(force=True)
        self.quick_status.set("All processes stopped.")

    def _focus_game(self) -> None:
        try:
            focused = self.service.focus_game()
        except Exception as exc:
            messagebox.showerror("Focus failed", str(exc), parent=self.root)
            return
        self.quick_status.set("MuMu focused." if focused else "MuMu window not found.")

    def _open_data(self) -> None:
        try:
            self.service.open_data_folder()
        except Exception as exc:
            messagebox.showerror("Open folder failed", str(exc), parent=self.root)

    def _open_artifacts(self) -> None:
        try:
            self.service.open_artifacts_folder()
        except Exception as exc:
            messagebox.showerror("Open folder failed", str(exc), parent=self.root)

    # --------------------------------------------------------------- refresh

    def _refresh_all(self) -> None:
        self._refresh_sessions()
        self._refresh_status(force=True)
        self.quick_status.set("Refreshed.")

    def _refresh_status(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_status_refresh < 2.0:
            return
        self._last_status_refresh = now
        try:
            status = self.service.status()
        except Exception as exc:
            self.status_line.set(f"Status error: {exc}")
            return
        self.overview_sessions.set(str(status["sessions"]))
        self.overview_samples.set(str(status["samples"]))
        best = status["best_model"]
        if best.get("exists"):
            self.overview_model.set("best.pt")
            macro_f1 = best.get("macro_f1")
            accuracy = best.get("accuracy")
            self.overview_score.set(f"{float(macro_f1):.3f}" if macro_f1 is not None else "—")
            self.header_model.set(
                f"◈ best.pt · F1 {float(macro_f1 or 0):.3f} · ACC {float(accuracy or 0):.3f}"
            )
            self.train_model_info.set(f"artifacts/best.pt · {best.get('size_mb')} MB")
            self.train_f1.set(f"{float(macro_f1 or 0):.3f}")
            self.train_acc.set(f"{float(accuracy or 0):.3f}")
            self.train_size.set(f"{best.get('size_mb')} MB")
        else:
            self.overview_model.set("none")
            self.overview_score.set("—")
            self.header_model.set("◈ best.pt not found")
            self.train_model_info.set(str(self.service.best_model_path))
            self.train_f1.set("—")
            self.train_acc.set("—")
            self.train_size.set("—")

        actions = status.get("actions", {})
        maximum = max([int(actions.get(name, 0)) for name in ACTION_META] + [1])
        for action, variable in self._action_vars.items():
            count = int(actions.get(action, 0))
            variable.set(str(count))
            self._action_bars[action].set(count / maximum)
        self.status_line.set(
            "left {left} · right {right} · jump {jump} · slide {slide} · idle {nothing}".format(
                **{name: actions.get(name, 0) for name in ACTION_META}
            )
        )
        self.sidebar_mode.set("● AUTO-FOCUS ON" if status.get("auto_focus", True) else "○ AUTO-FOCUS OFF")
        self._refresh_openvino_status(status.get("openvino"))
        self._sync_process_state()

    def _refresh_sessions(self) -> None:
        sessions = self.service.sessions()
        self.session_tree.delete(*self.session_tree.get_children())
        self.session_infos = sessions
        for index, info in enumerate(sessions):
            actions = ", ".join(f"{name}:{count}" for name, count in sorted(info.actions.items()))
            sources = ", ".join(f"{name}:{count}" for name, count in sorted(info.capture_sources.items()))
            self.session_tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    info.name,
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(info.modified)),
                    info.total,
                    actions,
                    sources,
                    info.rejected,
                ),
            )
        self.review_status.set(
            f"{len(sessions)} SESSIONS" if sessions else "NO CAPTURE SESSIONS YET"
        )

    def _selected_session(self):
        selection = self.session_tree.selection()
        if not selection:
            messagebox.showinfo("Select a session", "Pick a capture session first.", parent=self.root)
            return None
        return self.session_infos[int(selection[0])]

    def _open_review(self) -> None:
        info = self._selected_session()
        if info is None:
            return
        top = tk.Toplevel(self.root)
        top.transient(self.root)
        SessionReviewer(info.path, root=top)

    def _open_timeline(self) -> None:
        info = self._selected_session()
        if info is None:
            return
        top = tk.Toplevel(self.root)
        top.transient(self.root)
        TimelineReviewer(info.path, root=top)

    def _sync_process_state(self) -> None:
        running = self.service.running()
        any_running = False
        for name, panel in self._process_panels.items():
            now = bool(running.get(name))
            was = self._was_running.get(name, False)
            panel.set_running(now)
            self._was_running[name] = now
            any_running = any_running or now
            if name == "collect" and was and not now:
                self._refresh_sessions()
                self._refresh_status(force=True)
            if name == "play" and was and not now:
                self._refresh_status(force=True)
        rl_running = bool(running.get("train_rl"))
        self.rl_status.set("● RUNNING" if rl_running else "○ IDLE")
        any_running = any_running or rl_running
        export_running = bool(running.get("export_openvino"))
        was_export = self._was_running.get("export_openvino", False)
        self._was_running["export_openvino"] = export_running
        any_running = any_running or export_running
        if export_running:
            self.export_state.set("EXPORTING…")
        elif was_export:
            self._refresh_openvino_status()
        self.header_state.set("● RUNNING" if any_running else "● READY")
        for panel in self._process_panels.values():
            panel.refresh_log()

    def _poll(self) -> None:
        try:
            self._refresh_status()
            self._sync_process_state()
        finally:
            self.root.after(900, self._poll)

    def _close(self) -> None:
        self.service.shutdown()
        self.root.destroy()


def run_ui(config_path: str | Path = "config.yaml") -> None:
    root = tk.Tk()
    service = ProjectService(config_path)
    ParkourUI(root, service)
    root.mainloop()


if __name__ == "__main__":
    run_ui()
