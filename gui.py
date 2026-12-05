"""Modern GUI for the GA-Evolved Neural Network."""
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None

from data_digits import load_dataset
from digits_model import make_digits_net, load_best_flat, save_best_flat
from ga_new import run_ga
from image_processor import load_and_preprocess_image

# --- COLOR PALETTE (Dark Theme) ---
BG = "#1e1e1e"
FG = "#ffffff"
ACCENT = "#4c72b0"
PANEL = "#2d2d2d"

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Neuroevolution Number Guesser")
        self.root.geometry("1200x800")
        self.root.configure(bg=BG)

        # --- STATE ---
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.hist = []
        self.best_flat = None
        self.current_image = None
        self.current_shape = (8, 8)
        self.data = None
        
        self._setup_theme()
        self._build_ui()
        self.load_data()  # Default load
        
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)

    def _setup_theme(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("TLabelframe", background=BG, foreground=FG)
        style.configure("TLabelframe.Label", background=BG, foreground=ACCENT, font=("Arial", 11, "bold"))
        style.configure("TButton", background=PANEL, foreground=FG, borderwidth=0)
        style.map("TButton", background=[("active", ACCENT)])
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG)

    def _build_ui(self):
        # --- LEFT SIDEBAR ---
        sidebar = ttk.Frame(self.root, width=250)
        sidebar.pack(side="left", fill="y", padx=10, pady=10)
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="DATASET", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))
        self.dataset_var = tk.StringVar(value="sklearn")
        self.dataset_combo = ttk.Combobox(sidebar, textvariable=self.dataset_var, state="readonly",
                                    values=["sklearn (8x8)", "uci (32x32)", "mnist (28x28)"])
        self.dataset_combo.pack(fill="x", pady=(0, 15))
        self.dataset_combo.bind("<<ComboboxSelected>>", lambda e: self.load_data())

        ttk.Label(sidebar, text="GA SETTINGS", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))
        self.settings = {}
        for label, key, default in [("Population", "pop", 100), ("Generations", "gens", 800), 
                                    ("Elitism", "elite", 5), ("Mutation", "mut", 0.02), ("Patience", "pat", 100)]:
            row = ttk.Frame(sidebar)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label).pack(side="left")
            var = tk.DoubleVar(value=default) if isinstance(default, float) else tk.IntVar(value=default)
            ttk.Spinbox(row, from_=0, to=2000, textvariable=var, width=8).pack(side="right")
            self.settings[key] = var

        self.btn_train = ttk.Button(sidebar, text="▶ START EVOLUTION", command=self.start_ga)
        self.btn_train.pack(fill="x", pady=(20, 5))
        self.btn_stop = ttk.Button(sidebar, text="⏹ STOP", command=self.stop_ga, state="disabled")
        self.btn_stop.pack(fill="x", pady=5)
        
        self.acc_var = tk.StringVar(value="Test Acc: -")
        ttk.Label(sidebar, textvariable=self.acc_var, font=("Arial", 14, "bold"), foreground=ACCENT).pack(pady=20)

        # --- RIGHT STAGE ---
        stage = ttk.Frame(self.root)
        stage.pack(side="left", fill="both", expand=True, padx=10, pady=10)

        # Top: Image + Prediction
        top_frame = ttk.Frame(stage)
        top_frame.pack(fill="both", expand=True)
        
        self.fig_img = Figure(figsize=(4, 4), dpi=100, facecolor=BG)
        self.ax_img = self.fig_img.add_subplot(111)
        self.ax_img.set_facecolor(BG)
        self.ax_img.axis("off")
        self.cv_img = FigureCanvasTkAgg(self.fig_img, master=top_frame)
        self.cv_img.get_tk_widget().pack(side="left", fill="both", expand=True)

        self.fig_pred = Figure(figsize=(4, 4), dpi=100, facecolor=BG)
        self.ax_pred = self.fig_pred.add_subplot(111)
        self.ax_pred.set_facecolor(BG)
        self.ax_pred.tick_params(colors=FG)
        for spine in self.ax_pred.spines.values(): spine.set_color(FG)
        self.cv_pred = FigureCanvasTkAgg(self.fig_pred, master=top_frame)
        self.cv_pred.get_tk_widget().pack(side="left", fill="both", expand=True)

        # Bottom: Evolution Graph
        self.fig_ga = Figure(figsize=(8, 2.5), dpi=100, facecolor=BG)
        self.ax_ga = self.fig_ga.add_subplot(111)
        self.ax_ga.set_facecolor(BG)
        self.ax_ga.tick_params(colors=FG)
        self.ax_ga.set_title("Evolution Progress", color=FG)
        for spine in self.ax_ga.spines.values(): spine.set_color(FG)
        self.cv_ga = FigureCanvasTkAgg(self.fig_ga, master=stage)
        self.cv_ga.get_tk_widget().pack(fill="x", pady=(10, 0))

        # Bottom control bar
        ctrl_bar = ttk.Frame(stage)
        ctrl_bar.pack(fill="x", pady=5)
        ttk.Button(ctrl_bar, text="📁 Upload Photo", command=self.upload_photo).pack(side="left")
        ttk.Button(ctrl_bar, text="🎲 Random Test Digit", command=self.random_digit).pack(side="left", padx=10)

    def load_data(self):
        """Load dataset based on dropdown and build dynamic network."""
        selection = self.dataset_var.get()
        if selection.startswith("sklearn"):
            name = "sklearn"
        elif selection.startswith("uci"):
            name = "uci"
        elif selection.startswith("mnist"):
            name = "mnist"
        else:
            return

        self.data, self.current_shape = load_dataset(name)
        input_dim = self.current_shape[0] * self.current_shape[1]
        self.nn = make_digits_net(input_dim=input_dim)

        self.best_flat = load_best_flat(name, self.current_shape)

        self.ax_img.clear()
        self.ax_img.axis("off")
        self.cv_img.draw_idle()
        self.ax_pred.clear()
        self.cv_pred.draw_idle()
        self.acc_var.set(f"Test Acc: -")
        self.ax_ga.clear()
        self.cv_ga.draw_idle()

        if self.best_flat is not None:
            X_te, y_te = self.data["test"]
            acc = self.nn.accuracy(X_te, y_te, self.best_flat)

            self.acc_var.set(f"Test Acc: {acc:.1%}")
            self._display_sample()

    def start_ga(self):
        self.stop_event.clear()
        self.hist = []
        self.ax_ga.clear()
        self.cv_ga.draw_idle()
        self.btn_train.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.acc_var.set("Evolving...")
        
        params = {k: v.get() for k, v in self.settings.items()}
        X_tr, y_tr = self.data["train"]
        
        threading.Thread(target=self._worker, args=(params, X_tr, y_tr), daemon=True).start()
    
    def stop_ga(self):
        self.stop_event.set()
        self.acc_var.set("Stopping...")

    def _worker(self, p, X_tr, y_tr):
        t0 = time.time()
        def on_gen(entry, chrom):
            if self.stop_event.is_set():
                raise RuntimeError("stopped")
            self.q.put(("gen", entry, time.time() - t0))
        
        try:
            best_flat, _ = run_ga(
                self.nn, X_tr, y_tr,
                pop_size=int(p["pop"]), generations=int(p["gens"]), elite=int(p["elite"]),
                mut_rate=p["mut"], patience=int(p["pat"]), seed=0, on_generation=on_gen
            )
            self.q.put(("done", best_flat, time.time() - t0))
        except RuntimeError:
            self.q.put(("stopped", time.time() - t0))

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "gen":
                    self._on_gen(*msg[1:])
                elif msg[0] == "done":
                    self._on_done(*msg[1:])
                elif msg[0] == "stopped":
                    self.btn_train.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.acc_var.set("Stopped.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _on_gen(self, entry, elapsed):
        self.hist.append(entry)
        g = [h["gen"] for h in self.hist]
        self.ax_ga.clear()
        self.ax_ga.plot(g, [h["best"] for h in self.hist], color="#4c72b0", label="Best")
        self.ax_ga.plot(g, [h["mean"] for h in self.hist], color="#dd8452", linestyle="--", label="Mean")
        self.ax_ga.set_title(f"Evolution Progress (Gen {entry['gen']})", color=FG)
        self.ax_ga.legend(facecolor=BG, labelcolor=FG)
        self.cv_ga.draw_idle()

    def _on_done(self, best_flat, elapsed):
        self.btn_train.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.best_flat = best_flat
        
        # Calculate test accuracy
        X_te, y_te = self.data["test"]
        acc = self.nn.accuracy(X_te, y_te, best_flat)
        self.acc_var.set(f"Test Acc: {acc:.1%}")
        
        name = "sklearn" if self.dataset_var.get().startswith("sklearn") else "uci"
        save_best_flat(best_flat, name, self.current_shape)
        self._display_sample()

    def _display_sample(self):
        """Show a random test sample and its prediction."""
        if self.best_flat is None: return
        X_te, y_te = self.data["test"]
        idx = np.random.randint(len(X_te))
        self.current_image = X_te[idx].reshape(self.current_shape)
        self._update_visuals(self.current_image, int(y_te[idx]))

    def random_digit(self):
        self._display_sample()

    def upload_photo(self):
        if self.best_flat is None:
            messagebox.showinfo("Wait", "Train a model first!")
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if not path: return
        
        try:
            size = self.current_shape[0]
            # Your image_processor needs to take a target size argument
            flat_array = load_and_preprocess_image(path, size=size)
            self.current_image = flat_array.reshape(self.current_shape)
            self._update_visuals(self.current_image, None)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _update_visuals(self, img_array, true_label):
        """Draw the image and prediction bars."""
        self.ax_img.clear()
        self.ax_img.imshow(img_array, cmap="gray_r")
        self.ax_img.axis("off")
        self.cv_img.draw_idle()

        if self.best_flat is not None:
            flat = img_array.flatten()
            probs = self.nn.forward(flat, self.best_flat)
            pred = int(np.argmax(probs))
            
            self.ax_pred.clear()
            colors = ["#4c72b0"] * 10
            colors[pred] = "#dd8452"
            self.ax_pred.bar(range(10), probs, color=colors)
            self.ax_pred.set_ylim(0, 1)
            self.ax_pred.set_xticks(range(10))
            title = f"Predicted: {pred} ({probs[pred]:.0%})"
            if true_label is not None:
                title += " ✓" if pred == true_label else f" ✗ (True: {true_label})"
            self.ax_pred.set_title(title, color=FG)
            self.cv_pred.draw_idle()

    def _on_close(self):
        self.stop_event.set()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()