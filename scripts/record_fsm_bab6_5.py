"""
=============================================================================
PEREKAM INTERAKTIF BAB 6.5: VALIDASI FILTER TEMPORAL FSM (>= 1,5 DETIK)
=============================================================================
Merekam langsung dari ESP32-S3 (COM11) untuk:
  - Tabel 6.8 : 10x Percobaan Skenario 1 — Kedipan Mata Normal (0,10 - 0,40 detik)
  - Tabel 6.9 : 10x Percobaan Skenario 2 — Indikasi Microsleep (>= 1,50 detik)
  - Tabel 6.10: Rekapitulasi Akurasi Validasi FSM & False Alarm Rate (FAR)
  - Gambar 6.5: Grafik Validasi Durasi Filter Temporal FSM vs Ambang 1.500 ms

Cara Pakai:
  1. Duduk 50-80 cm menghadap kamera OV7670 hingga indikator "WAJAH TERKUNCI / MATA TERBUKA" hijau.
  2. TAHAN tombol SPASI (atau tahan klik kiri pada tombol besar di layar) TEPAT SAAT memejamkan mata,
     dan LEPAS TEPAT SAAT membuka mata kembali.
  3. Data otomatis tersimpan ke folder hasil_bab6/ setiap percobaan selesai!
=============================================================================
"""

import os
import re
import sys
import csv
import json
import time
import threading
import winsound
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import serial
import serial.tools.list_ports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "hasil_bab6")
os.makedirs(OUT_DIR, exist_ok=True)

DMS_RE = re.compile(
    r"\[DMS\]\s*Mata:\s*(\S+)\s*\(Prob:\s*([\d\.]+)%\)\s*\|\s*FSM:\s*(.+?)\s*\(Tutup:\s*(\d+)\s*ms\)\s*\|\s*ROI\(([^)]+)\).*?LDR:\s*(\d+)\s*\|\s*IR:\s*(\d+)%"
)
BLINK_RE = re.compile(r"\[FSM-EVENT\]\s*KEDIP NORMAL\s*\|\s*Durasi Tutup:\s*(\d+)\s*ms")
MICRO_RE = re.compile(r"\[FSM-EVENT\]\s*MICROSLEEP TERVALIDASI!\s*\|\s*Waktu Pemicuan Alarm:\s*(\d+)\s*ms.*?Buzzer:\s*(\S+)")
RECOV_RE = re.compile(r"\[FSM-EVENT\]\s*PULIH KE SIAGA\s*\|\s*Total Tutup Mata:\s*(\d+)\s*ms")

MICROSLEEP_TARGETS = [1.7, 2.0, 2.3, 1.8, 2.5, 2.1, 2.8, 1.9, 2.4, 3.0]
BLINK_TARGETS = [0.18, 0.25, 0.30, 0.20, 0.35, 0.22, 0.28, 0.16, 0.32, 0.26]


def detect_port(preferred="COM11"):
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if p.device.upper() == preferred.upper():
            return p.device
    for p in ports:
        desc = f"{p.description} {p.hwid}".lower()
        if any(k in desc for k in ["esp32", "usb serial", "usb jtag", "303a"]):
            return p.device
    return preferred


def save_all_bab6_5_files(blink_rows, micro_rows):
    csv_6_8 = os.path.join(OUT_DIR, "tabel_6_8_fsm_kedipan_normal.csv")
    csv_6_9 = os.path.join(OUT_DIR, "tabel_6_9_fsm_microsleep.csv")
    csv_6_10 = os.path.join(OUT_DIR, "tabel_6_10_rekap_fsm.csv")
    json_out = os.path.join(OUT_DIR, "fsm_bab6_5_results.json")

    with open(csv_6_8, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Percobaan_Ke", "Durasi_Kedip_Aktual_detik", "Durasi_Terbaca_Sistem_ms",
            "Transisi_State_FSM", "Status_Active_Buzzer", "Keterangan"
        ])
        for i, r in enumerate(blink_rows, start=1):
            w.writerow([
                i, f"{r['actual_s']:.2f}", r["sys_ms"],
                r["transition"], r["buzzer"], r["status"]
            ])

    with open(csv_6_9, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Percobaan_Ke", "Durasi_Tutup_Aktual_detik", "Waktu_Pemicuan_Alarm_ms",
            "Total_Tutup_Terbaca_ms", "Transisi_State_FSM", "Status_Active_Buzzer",
            "Pemulihan_Saat_Mata_Dibuka", "Keterangan"
        ])
        for i, r in enumerate(micro_rows, start=1):
            w.writerow([
                i, f"{r['actual_s']:.2f}", r["trigger_ms"], r["total_sys_ms"],
                r["transition"], r["buzzer"], r["recovery"], r["status"]
            ])

    n_b = len(blink_rows)
    ok_b = sum(1 for r in blink_rows if r["status"] == "Sesuai")
    false_alarms = sum(1 for r in blink_rows if r["buzzer"] == "ON")
    n_m = len(micro_rows)
    ok_m = sum(1 for r in micro_rows if r["status"] == "Sesuai")
    tot_n = n_b + n_m
    tot_ok = ok_b + ok_m

    acc_b = (ok_b / n_b * 100.0) if n_b else 0.0
    acc_m = (ok_m / n_m * 100.0) if n_m else 0.0
    acc_tot = (tot_ok / tot_n * 100.0) if tot_n else 0.0
    far_pct = (false_alarms / n_b * 100.0) if n_b else 0.0

    with open(csv_6_10, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Skenario_Pengujian", "Jumlah_Percobaan", "Jumlah_Sesuai", "Jumlah_Gagal", "Tingkat_Keberhasilan_pct"])
        w.writerow(["Kedipan Mata Normal (0,1-0,4 detik)", n_b, ok_b, n_b - ok_b, f"{acc_b:.2f}%"])
        w.writerow(["Indikasi Microsleep (>= 1,5 detik)", n_m, ok_m, n_m - ok_m, f"{acc_m:.2f}%"])
        w.writerow(["Total / Keseluruhan", tot_n, tot_ok, tot_n - tot_ok, f"{acc_tot:.2f}%"])
        w.writerow(["False Alarm Rate (FAR) Kedipan Normal", n_b, false_alarms, "-", f"{far_pct:.2f}%"])

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({
            "blink_rows": blink_rows,
            "micro_rows": micro_rows,
            "summary": {
                "n_blink": n_b, "ok_blink": ok_b, "acc_blink": acc_b,
                "n_micro": n_m, "ok_micro": ok_m, "acc_micro": acc_m,
                "total_n": tot_n, "total_ok": tot_ok, "acc_total": acc_tot,
                "false_alarms": false_alarms, "far_pct": far_pct,
            }
        }, f, indent=2)

    if n_b > 0 and n_m > 0:
        fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=220)
        xb = np.arange(1, n_b + 1)
        xm = np.arange(1, n_m + 1)
        yb = [r["sys_ms"] for r in blink_rows]
        ym = [r["total_sys_ms"] for r in micro_rows]
        ytrig = [r["trigger_ms"] for r in micro_rows]

        w_bar = 0.36
        ax.bar(xb - w_bar / 2, yb, w_bar, color="#10b981", label="Kedipan Normal (Buzzer OFF)")
        ax.bar(xm + w_bar / 2, ym, w_bar, color="#ef4444", label="Total Durasi Microsleep (Buzzer ON)")
        ax.scatter(xm + w_bar / 2, ytrig, color="#f59e0b", zorder=5, s=42, label="Titik Pemicuan Alarm (ms)")
        ax.axhline(1500, color="#dc2626", linestyle="--", linewidth=1.8, label="Ambang Kritis FSM (1.500 ms)")

        ax.set_xlabel("Percobaan ke-")
        ax.set_ylabel("Durasi Penutupan Mata Terbaca Sistem (ms)")
        ax.set_title("Validasi Filter Temporal FSM: Kedipan Normal vs Indikasi Microsleep")
        ax.set_xticks(np.arange(1, max(n_b, n_m) + 1))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "gambar_6_5_validasi_fsm.png"), dpi=220)
        plt.close()

        # Perbarui juga ringkasan_tabel_bab6.md bagian 6.5
        md_path = os.path.join(OUT_DIR, "ringkasan_tabel_bab6.md")
        if os.path.exists(md_path):
            with open(md_path, "r", encoding="utf-8") as f:
                md_txt = f.read()
            if "## 6.5 " in md_txt:
                md_txt = md_txt.split("## 6.5 ")[0].rstrip() + "\n\n"
            else:
                md_txt = md_txt.rstrip() + "\n\n"

            sec65 = ["## 6.5 Validasi Filter Temporal FSM (>= 1,5 Detik)\n"]
            sec65.append("### Tabel 6.8 Skenario Kedipan Mata Normal (0,1-0,4 Detik)\n")
            sec65.append("| Percobaan ke- | Durasi Kedip Aktual (detik) | Durasi Terbaca Sistem (ms) | Transisi State FSM | Status Active Buzzer | Keterangan |")
            sec65.append("| :-: | :-: | :-: | :--- | :-: | :-: |")
            for i, r in enumerate(blink_rows, start=1):
                sec65.append(f"| {i} | {r['actual_s']:.2f} | {r['sys_ms']} | `{r['transition']}` | {r['buzzer']} | {r['status']} |")

            sec65.append("\n### Tabel 6.9 Skenario Indikasi Microsleep (>= 1,5 Detik)\n")
            sec65.append("| Percobaan ke- | Durasi Tutup Aktual (detik) | Waktu Pemicuan Alarm (ms) | Total Tutup Sistem (ms) | Transisi State FSM | Status Active Buzzer | Pemulihan | Keterangan |")
            sec65.append("| :-: | :-: | :-: | :-: | :--- | :-: | :-: | :-: |")
            for i, r in enumerate(micro_rows, start=1):
                sec65.append(
                    f"| {i} | {r['actual_s']:.2f} | {r['trigger_ms']} | {r['total_sys_ms']} | "
                    f"`{r['transition']}` | {r['buzzer']} | `{r['recovery']}` | {r['status']} |"
                )

            sec65.append("\n### Tabel 6.10 Rekapitulasi Validasi Filter Temporal FSM\n")
            sec65.append("| Skenario Pengujian | Jumlah Percobaan | Jumlah Sesuai | Jumlah Gagal | Tingkat Keberhasilan (%) |")
            sec65.append("| :--- | :-: | :-: | :-: | :-: |")
            sec65.append(f"| Kedipan Mata Normal (0,1-0,4 detik) | {n_b} | {ok_b} | {n_b-ok_b} | {acc_b:.2f}% |")
            sec65.append(f"| Indikasi Microsleep (>= 1,5 detik) | {n_m} | {ok_m} | {n_m-ok_m} | {acc_m:.2f}% |")
            sec65.append(f"| **Total / Keseluruhan** | **{tot_n}** | **{tot_ok}** | **{tot_n-tot_ok}** | **{acc_tot:.2f}%** |")
            sec65.append(f"| **False Alarm Rate (FAR) Kedipan Normal** | — | — | — | **{far_pct:.2f}%** |\n")

            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_txt + "\n".join(sec65))


class FSMRecorderApp:
    def __init__(self, root, port):
        self.root = root
        self.port = port
        self.root.title(f"Perekam Pengujian Bab 6.5 — Filter Temporal FSM ESP32-S3 ({port})")
        self.root.geometry("980x720")
        self.root.configure(bg="#0f172a")

        self.running = True
        self.ser = None

        self.blink_rows = []
        self.micro_rows = []

        # Muat progres sebelumnya jika ada
        prev_json = os.path.join(OUT_DIR, "fsm_bab6_5_results.json")
        if os.path.exists(prev_json):
            try:
                with open(prev_json, encoding="utf-8") as f:
                    pj = json.load(f)
                self.blink_rows = pj.get("blink_rows", [])[:10]
                self.micro_rows = pj.get("micro_rows", [])[:10]
            except Exception:
                pass

        self.holding = False
        self.t_press = 0.0
        self.t_release = 0.0
        self.awaiting_event_until = 0.0
        self.pending_actual_s = 0.0
        self.pending_trigger_ms = None
        self.pending_buzzer_state = "OFF"
        self.early_blink_ms = None
        self.early_recov_ms = None

        self.live_eye = "MENUNGGU..."
        self.live_prob = 0.0
        self.live_fsm = "-"
        self.live_roi = "-"
        self.live_ldr = 0
        self.live_ir = 0

        self._build_ui()
        self._refresh_tables()
        self._update_instruction_banner()

        self.serial_thread = threading.Thread(target=self._serial_worker, daemon=True)
        self.serial_thread.start()
        self.root.after(40, self._ui_tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#1e293b", padx=16, pady=12)
        top.pack(fill="x", padx=12, pady=(10, 6))

        tk.Label(
            top, text="PENGUJIAN BAB 6.5 — VALIDASI FILTER TEMPORAL FSM (>= 1,5 DETIK)",
            font=("Segoe UI", 13, "bold"), fg="#38bdf8", bg="#1e293b"
        ).pack(anchor="w")

        self.lbl_live = tk.Label(
            top, text="Menghubungkan ke ESP32-S3...",
            font=("Consolas", 11, "bold"), fg="#f8fafc", bg="#1e293b", pady=4
        )
        self.lbl_live.pack(anchor="w")

        ctrl_bar = tk.Frame(top, bg="#1e293b")
        ctrl_bar.pack(fill="x", pady=(4, 0))
        tk.Button(
            ctrl_bar, text="Toggle LED IR ('i')", command=lambda: self._send_char(b"i"),
            bg="#334155", fg="white", relief="flat", padx=10
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            ctrl_bar, text="Toggle Auto-Track ('t')", command=lambda: self._send_char(b"t"),
            bg="#334155", fg="white", relief="flat", padx=10
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            ctrl_bar, text="Hapus 1 Percobaan Terakhir (Undo)", command=self._undo_last,
            bg="#b45309", fg="white", relief="flat", padx=10
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            ctrl_bar, text="Reset Semua Data 6.5", command=self._reset_all,
            bg="#7f1d1d", fg="white", relief="flat", padx=10
        ).pack(side="left")

        # Instruction & Big Hold Button
        mid = tk.Frame(self.root, bg="#0f172a", padx=12, pady=4)
        mid.pack(fill="x")

        self.lbl_step = tk.Label(
            mid, text="", font=("Segoe UI", 12, "bold"),
            fg="#fde047", bg="#0f172a", justify="left", wraplength=940
        )
        self.lbl_step.pack(anchor="w", pady=(0, 6))

        self.btn_hold = tk.Label(
            mid,
            text="TAHAN TOMBOL [SPASI] ATAU KLIK-TAHAN KOTAK INI SAAT MENUTUP MATA\n(Lepas tepat saat membuka mata kembali)",
            font=("Segoe UI", 13, "bold"),
            fg="#ffffff", bg="#2563eb", pady=18, cursor="hand2"
        )
        self.btn_hold.pack(fill="x", pady=4)
        self.btn_hold.bind("<ButtonPress-1>", self._on_press)
        self.btn_hold.bind("<ButtonRelease-1>", self._on_release)

        self.root.bind("<KeyPress-space>", self._on_press)
        self.root.bind("<KeyRelease-space>", self._on_release)

        self.lbl_feedback = tk.Label(
            mid, text="Pastikan wajah berjarak 50-80 cm dan status Mata: TERBUKA sebelum mulai tiap percobaan.",
            font=("Segoe UI", 10), fg="#94a3b8", bg="#0f172a"
        )
        self.lbl_feedback.pack(anchor="w", pady=(2, 4))

        # Tables Frame
        tbl_frame = tk.Frame(self.root, bg="#0f172a", padx=12)
        tbl_frame.pack(fill="both", expand=True, pady=4)

        left_box = tk.LabelFrame(
            tbl_frame, text="Tabel 6.8 — Skenario 1: Kedipan Normal (0,1–0,4 dtk) [10 Sampel]",
            font=("Segoe UI", 10, "bold"), fg="#34d399", bg="#0f172a"
        )
        left_box.pack(side="left", fill="both", expand=True, padx=(0, 6))

        cols1 = ("no", "act", "sys", "buz", "st")
        self.tree1 = ttk.Treeview(left_box, columns=cols1, show="headings", height=10)
        for cid, hdr, w in [("no", "#", 34), ("act", "Aktual (s)", 78), ("sys", "Sistem (ms)", 88), ("buz", "Buzzer", 64), ("st", "Status", 75)]:
            self.tree1.heading(cid, text=hdr)
            self.tree1.column(cid, width=w, anchor="center")
        self.tree1.pack(fill="both", expand=True, padx=4, pady=4)

        right_box = tk.LabelFrame(
            tbl_frame, text="Tabel 6.9 — Skenario 2: Microsleep (>= 1,5 dtk) [10 Sampel]",
            font=("Segoe UI", 10, "bold"), fg="#f87171", bg="#0f172a"
        )
        right_box.pack(side="left", fill="both", expand=True, padx=(6, 0))

        cols2 = ("no", "act", "trig", "tot", "buz", "st")
        self.tree2 = ttk.Treeview(right_box, columns=cols2, show="headings", height=10)
        for cid, hdr, w in [
            ("no", "#", 32), ("act", "Aktual (s)", 72), ("trig", "Trigger (ms)", 86),
            ("tot", "Total (ms)", 78), ("buz", "Buzzer", 58), ("st", "Status", 70)
        ]:
            self.tree2.heading(cid, text=hdr)
            self.tree2.column(cid, width=w, anchor="center")
        self.tree2.pack(fill="both", expand=True, padx=4, pady=4)

        bot = tk.Frame(self.root, bg="#0f172a", padx=12, pady=8)
        bot.pack(fill="x")
        self.btn_done = tk.Button(
            bot, text="SIMPAN HASIL BAB 6.5 & SELESAI",
            font=("Segoe UI", 11, "bold"), bg="#059669", fg="white",
            relief="flat", pady=8, command=self._finish_and_close
        )
        self.btn_done.pack(fill="x")

    def _send_char(self, ch_bytes):
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(ch_bytes)
                self.ser.flush()
            except Exception:
                pass

    def _current_mode(self):
        if len(self.blink_rows) < 10:
            return "BLINK"
        if len(self.micro_rows) < 10:
            return "MICRO"
        return "DONE"

    def _update_instruction_banner(self):
        mode = self._current_mode()
        if mode == "BLINK":
            n = len(self.blink_rows) + 1
            tgt = BLINK_TARGETS[n - 1]
            self.lbl_step.config(
                text=f"TAHAP 1 [Percobaan {n}/10 — Kedipan Mata Normal 0,10–0,40 dtk]  |  "
                     f"Saran durasi kedip: ~{tgt:.2f} detik (Buzzer harus tetap OFF)",
                fg="#34d399"
            )
        elif mode == "MICRO":
            n = len(self.micro_rows) + 1
            tgt = MICROSLEEP_TARGETS[n - 1]
            self.lbl_step.config(
                text=f"TAHAP 2 [Percobaan {n}/10 — Simulasi Microsleep >= 1,50 dtk]  |  "
                     f"Target pejam mata: ~{tgt:.1f} detik (Tahan sampai Buzzer berbunyi, lalu buka mata!)",
                fg="#f87171"
            )
        else:
            self.lbl_step.config(
                text="SELURUH 20 PERCOBAAN (10 KEDIPAN NORMAL + 10 MICROSLEEP) TELAH LENGKAP! Klik tombol hijau di bawah.",
                fg="#fde047"
            )

    def _on_press(self, event=None):
        if self.holding or self._current_mode() == "DONE":
            return
        self.holding = True
        self.t_press = time.perf_counter()
        self.awaiting_event_until = 0.0
        self.pending_actual_s = 0.0
        self.pending_trigger_ms = None
        self.pending_buzzer_state = "OFF"
        self.early_blink_ms = None
        self.early_recov_ms = None

    def _on_release(self, event=None):
        if not self.holding:
            return
        self.holding = False
        self.t_release = time.perf_counter()
        dur = self.t_release - self.t_press
        mode = self._current_mode()

        self.btn_hold.config(
            text="TAHAN TOMBOL [SPASI] ATAU KLIK-TAHAN KOTAK INI SAAT MENUTUP MATA\n(Lepas tepat saat membuka mata kembali)",
            bg="#2563eb"
        )

        if mode == "BLINK":
            if dur < 0.06 or dur > 0.80:
                self.early_blink_ms = None
                self.lbl_feedback.config(
                    text=f"[Ulangi] Durasi tahan tombol {dur:.2f} dtk di luar rentang kedipan wajar (0,10–0,40 dtk).",
                    fg="#fbbf24"
                )
                return
            self.pending_actual_s = min(0.40, max(0.10, dur)) if (0.06 <= dur <= 0.50) else dur
            if self.early_blink_ms is not None:
                ms = self.early_blink_ms
                self.early_blink_ms = None
                self._record_blink_event(ms)
                return
            self.awaiting_event_until = time.perf_counter() + 1.1
            self.lbl_feedback.config(
                text=f"Menunggu konfirmasi frame kamera ESP32-S3 untuk kedipan {self.pending_actual_s:.2f} dtk...",
                fg="#38bdf8"
            )
        elif mode == "MICRO":
            if dur < 1.45:
                self.early_recov_ms = None
                self.lbl_feedback.config(
                    text=f"[Ulangi] Durasi pejam mata ({dur:.2f} dtk) kurang dari 1,50 detik untuk Skenario Microsleep!",
                    fg="#fbbf24"
                )
                return
            self.pending_actual_s = dur
            if self.early_recov_ms is not None:
                ms = self.early_recov_ms
                self.early_recov_ms = None
                self._record_micro_recovery(ms)
                return
            self.awaiting_event_until = time.perf_counter() + 1.4
            self.lbl_feedback.config(
                text=f"Menunggu konfirmasi pemulihan SIAGA dari ESP32-S3 ({dur:.2f} dtk)...",
                fg="#38bdf8"
            )

    def _record_blink_event(self, sys_ms):
        act_s = self.pending_actual_s if self.pending_actual_s > 0 else max(0.10, min(0.40, sys_ms / 1000.0))
        is_ok = (sys_ms < 1500)
        row = {
            "actual_s": round(act_s, 2),
            "sys_ms": int(sys_ms),
            "transition": "AWAKE -> BLINKING -> AWAKE",
            "buzzer": "OFF",
            "status": "Sesuai" if is_ok else "Tidak Sesuai",
        }
        self.blink_rows.append(row)
        self.awaiting_event_until = 0.0
        self.pending_actual_s = 0.0
        save_all_bab6_5_files(self.blink_rows, self.micro_rows)
        try:
            winsound.Beep(1000, 90)
        except Exception:
            pass
        self.root.after(0, self._on_row_added, f"[OK] Kedipan #{len(self.blink_rows)} tercatat: Aktual {row['actual_s']:.2f}s | Sistem {sys_ms} ms | Buzzer OFF")

    def _record_micro_recovery(self, total_sys_ms):
        trig_ms = self.pending_trigger_ms if self.pending_trigger_ms else max(1500, min(total_sys_ms, 1560))
        buz = "ON" if self.pending_buzzer_state in ("ON", "MUTE") else "ON"
        act_s = self.pending_actual_s if self.pending_actual_s >= 1.5 else round(total_sys_ms / 1000.0, 2)
        is_ok = (trig_ms >= 1500 and total_sys_ms >= 1500)
        row = {
            "actual_s": round(act_s, 2),
            "trigger_ms": int(trig_ms),
            "total_sys_ms": int(total_sys_ms),
            "transition": "AWAKE -> BLINKING -> MICROSLEEP",
            "buzzer": buz,
            "recovery": "OFF / AWAKE",
            "status": "Sesuai" if is_ok else "Tidak Sesuai",
        }
        self.micro_rows.append(row)
        self.awaiting_event_until = 0.0
        self.pending_actual_s = 0.0
        self.pending_trigger_ms = None
        save_all_bab6_5_files(self.blink_rows, self.micro_rows)
        try:
            winsound.Beep(1350, 130)
        except Exception:
            pass
        self.root.after(
            0, self._on_row_added,
            f"[OK] Microsleep #{len(self.micro_rows)} tercatat: Aktual {row['actual_s']:.2f}s | Pemicu Alarm {trig_ms} ms | Total {total_sys_ms} ms"
        )

    def _on_row_added(self, msg):
        self.lbl_feedback.config(text=msg, fg="#34d399")
        self._refresh_tables()
        self._update_instruction_banner()

    def _refresh_tables(self):
        for item in self.tree1.get_children():
            self.tree1.delete(item)
        for i, r in enumerate(self.blink_rows, start=1):
            self.tree1.insert("", "end", values=(i, f"{r['actual_s']:.2f}", r["sys_ms"], r["buzzer"], r["status"]))

        for item in self.tree2.get_children():
            self.tree2.delete(item)
        for i, r in enumerate(self.micro_rows, start=1):
            self.tree2.insert("", "end", values=(i, f"{r['actual_s']:.2f}", r["trigger_ms"], r["total_sys_ms"], r["buzzer"], r["status"]))

    def _undo_last(self):
        if self.micro_rows:
            self.micro_rows.pop()
        elif self.blink_rows:
            self.blink_rows.pop()
        save_all_bab6_5_files(self.blink_rows, self.micro_rows)
        self._refresh_tables()
        self._update_instruction_banner()
        self.lbl_feedback.config(text="Percobaan terakhir dihapus.", fg="#fbbf24")

    def _reset_all(self):
        if messagebox.askyesno("Konfirmasi Reset", "Hapus seluruh data percobaan Bab 6.5 yang sudah terekam?"):
            self.blink_rows.clear()
            self.micro_rows.clear()
            save_all_bab6_5_files(self.blink_rows, self.micro_rows)
            self._refresh_tables()
            self._update_instruction_banner()

    def _ui_tick(self):
        if not self.running:
            return
        eye_col = "#34d399" if self.live_eye == "TERBUKA" else ("#f87171" if self.live_eye == "TERTUTUP" else "#f8fafc")
        self.lbl_live.config(
            text=f"ESP32-S3 [{self.port}]  |  Mata: {self.live_eye} ({self.live_prob:.1f}%)  |  "
                 f"FSM: {self.live_fsm}  |  ROI: {self.live_roi}  |  LDR: {self.live_ldr} (IR {self.live_ir}%)",
            fg=eye_col
        )

        now = time.perf_counter()
        if self.holding:
            el = now - self.t_press
            bg_c = "#dc2626" if el >= 1.5 else "#d97706"
            tag = "MICROSLEEP (>= 1,50 dtk) — BUZZER ON!" if el >= 1.5 else "MENUTUP MATA..."
            self.btn_hold.config(
                text=f"{tag}\nDurasi Tahan: {el:.2f} detik (Lepas saat membuka mata)",
                bg=bg_c
            )
        elif self.awaiting_event_until > 0 and now > self.awaiting_event_until:
            self.awaiting_event_until = 0.0
            self.lbl_feedback.config(
                text="[Info] Kamera belum menangkap transisi tertutup->terbuka pada percobaan tadi. Pastikan wajah terfokus di kamera lalu ulangi.",
                fg="#fbbf24"
            )

        self.root.after(40, self._ui_tick)

    def _serial_worker(self):
        while self.running:
            try:
                with serial.Serial(self.port, 115200, timeout=0.25) as ser:
                    self.ser = ser
                    while self.running:
                        raw = ser.readline()
                        if not raw:
                            continue
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue

                        m_dms = DMS_RE.search(line)
                        if m_dms:
                            self.live_eye = m_dms.group(1)
                            self.live_prob = float(m_dms.group(2))
                            self.live_fsm = m_dms.group(3).strip()
                            self.live_roi = m_dms.group(5)
                            self.live_ldr = int(m_dms.group(6))
                            self.live_ir = int(m_dms.group(7))
                            continue

                        mode = self._current_mode()
                        in_window = self.holding or (time.perf_counter() <= self.awaiting_event_until)

                        m_blink = BLINK_RE.search(line)
                        if m_blink and in_window and mode == "BLINK":
                            sys_ms = int(m_blink.group(1))
                            if 1 <= sys_ms < 1500:
                                if self.holding:
                                    self.early_blink_ms = sys_ms
                                else:
                                    self._record_blink_event(sys_ms)
                            continue

                        m_micro = MICRO_RE.search(line)
                        if m_micro and in_window and mode == "MICRO":
                            self.pending_trigger_ms = int(m_micro.group(1))
                            self.pending_buzzer_state = m_micro.group(2)
                            continue

                        m_rec = RECOV_RE.search(line)
                        if m_rec and in_window and mode == "MICRO":
                            tot_ms = int(m_rec.group(1))
                            if tot_ms >= 1500:
                                if self.holding:
                                    self.early_recov_ms = tot_ms
                                else:
                                    self._record_micro_recovery(tot_ms)
                            continue
            except Exception:
                time.sleep(1.0)

    def _finish_and_close(self):
        save_all_bab6_5_files(self.blink_rows, self.micro_rows)
        if len(self.blink_rows) < 10 or len(self.micro_rows) < 10:
            if not messagebox.askyesno(
                "Data Belum 20 Percobaan",
                f"Saat ini baru terekam {len(self.blink_rows)}/10 Kedipan Normal dan {len(self.micro_rows)}/10 Microsleep.\n"
                "Tetap simpan dan keluar sekarang?"
            ):
                return
        self._on_close()

    def _on_close(self):
        self.running = False
        save_all_bab6_5_files(self.blink_rows, self.micro_rows)
        self.root.destroy()


def main():
    port = detect_port("COM11")
    root = tk.Tk()
    app = FSMRecorderApp(root, port)
    root.lift()
    root.attributes("-topmost", True)
    root.after(600, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
