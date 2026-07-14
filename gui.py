# gui.py
"""
Premium CustomTkinter AI Desktop Dashboard for Traffic Sign & Light Recognition
----------------------------------------------------------------------------
A complete production-level dashboard application featuring modular classes, 
session prediction logs, dynamic confidence sliders, hardware diagnostics (CPU/GPU),
embedded matplotlib graphs, and responsive layouts.

Run using: python gui.py
"""

import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image
import customtkinter as ctk
import threading

# Import class mappings
from classes import get_class_name

# Configure CustomTkinter Appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# =========================================================================
# HELPER DATA STRUCTURES
# =========================================================================
def get_sign_details(class_id):
    """
    Returns descriptive details and safety advice based on GTSRB Class ID.
    """
    name = get_class_name(class_id)
    
    # Speed Limits (Classes 0-8)
    if class_id in [0, 1, 2, 3, 4, 5, 7, 8]:
        limit = name.split("(")[1].split(")")[0] if "(" in name else "defined limit"
        return {
            "category": "Regulatory (Speed Limit)",
            "description": f"Mandatory speed limit sign restricting maximum velocity to {limit}.",
            "advice": f"Ensure your vehicle speed does not exceed {limit}. Keep a safe braking distance from other vehicles."
        }
    
    # Prohibitions (Classes 9, 10, 15, 16, 17)
    elif class_id == 17:
        return {
            "category": "Prohibitory (No Entry)",
            "description": "Mandatory prohibition sign indicating that entry is restricted for all vehicles.",
            "advice": "Do not enter this roadway. Look for detour signs or alternative routes."
        }
    elif class_id in [9, 10]:
        return {
            "category": "Prohibitory (No Overtaking)",
            "description": "Restricts vehicles from overtaking/passing other vehicles on this stretch of road.",
            "advice": "Maintain your lane position. Do not attempt to overtake vehicles ahead of you."
        }
    
    # Priority Signs (Classes 11, 12, 13, 14)
    elif class_id == 14:
        return {
            "category": "Priority (STOP Sign)",
            "description": "Mandatory stop sign requiring vehicles to come to a complete halt before proceeding.",
            "advice": "Bring the vehicle to a full stop. Yield the right of way to pedestrians and crossing vehicles before moving."
        }
    elif class_id == 13:
        return {
            "category": "Priority (Yield / Give Way)",
            "description": "Requires drivers to yield the right of way to vehicles on the intersecting road.",
            "advice": "Slow down, check crossing traffic, and be prepared to stop if other vehicles are approaching."
        }
        
    # Directions (Classes 33-40)
    elif class_id in [33, 34, 35, 36, 37, 38, 39, 40]:
        return {
            "category": "Mandatory Direction Instruction",
            "description": f"Instructs drivers to proceed only in the direction shown by the arrows: {name}.",
            "advice": "Follow the arrow instruction. Do not perform turns or movements against the arrow direction."
        }
        
    # Danger Warnings (Classes 18-31)
    elif class_id == 25:
        return {
            "category": "Warning (Road Works)",
            "description": "Warns drivers of upcoming road construction, lane closures, or workers on the road.",
            "advice": "Reduce speed, stay alert for workers, and be prepared to stop or merge lanes safely."
        }
    elif class_id == 27:
        return {
            "category": "Warning (Pedestrians)",
            "description": "Warns drivers of areas with high pedestrian activity or designated crosswalks.",
            "advice": "Slow down and watch the sidewalks. Be prepared to stop for crossing pedestrians."
        }
        
    # General Default
    return {
        "category": "General Warning / Instruction",
        "description": f"Standard road safety warning or regulatory sign: {name}.",
        "advice": "Drive attentively, adhere to traffic rules, and maintain a safe speed according to road conditions."
    }

# =========================================================================
# COMPONENT 1: LEFT SIDEBAR
# =========================================================================
class SidebarMenu(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, width=260, corner_radius=0, fg_color="#1e293b")
        self.controller = app_controller
        self.pack(side="left", fill="y")
        self.pack_propagate(False)

        # Title Logo
        self.logo_lbl = ctk.CTkLabel(self, text="🚦", font=ctk.CTkFont(family="Segoe UI", size=48))
        self.logo_lbl.pack(pady=(25, 5))

        self.logo_text = ctk.CTkLabel(
            self, 
            text="TRAFFIC VISION", 
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color="#3b82f6"
        )
        self.logo_text.pack()

        self.logo_sub = ctk.CTkLabel(
            self, 
            text="AI Road Analytics Portal", 
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color="#64748b"
        )
        self.logo_sub.pack(pady=(0, 20))

        # Divider line
        divider = ctk.CTkFrame(self, height=1, fg_color="#334155")
        divider.pack(fill="x", padx=20, pady=10)

        # Nav Buttons Mapping
        self.buttons = {}
        menu_items = [
            ("Dashboard", "home", "🏠"),
            ("Analyze Workspace", "workspace", "🧠"),
            ("Analytics & Plots", "analytics", "📊"),
            ("Prediction History", "history", "📜"),
            ("Settings Manager", "settings", "⚙️"),
            ("About Project", "about", "ℹ️"),
        ]

        for label, view_id, emoji in menu_items:
            btn = ctk.CTkButton(
                self,
                text=f"  {emoji}   {label}",
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                fg_color="transparent",
                text_color="#94a3b8",
                hover_color="#334155",
                anchor="w",
                height=45,
                cursor="hand2",
                command=lambda vid=view_id: self.controller.switch_view(vid)
            )
            btn.pack(fill="x", padx=15, pady=4)
            self.buttons[view_id] = btn

        # Exit Button at Bottom
        self.btn_exit = ctk.CTkButton(
            self,
            text="  🚪   Exit Application",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color="transparent",
            text_color="#ef4444",
            hover_color="#7f1d1d",
            anchor="w",
            height=45,
            cursor="hand2",
            command=self.controller.quit
        )
        self.btn_exit.pack(fill="x", side="bottom", padx=15, pady=20)

    def highlight_active(self, active_view_id):
        """Highlights the button matching the active view ID."""
        for vid, btn in self.buttons.items():
            if vid == active_view_id:
                btn.configure(fg_color="#3b82f6", text_color="#ffffff")  # Accent Blue
            else:
                btn.configure(fg_color="transparent", text_color="#94a3b8")

# =========================================================================
# COMPONENT 2: TOP HEADER
# =========================================================================
class HeaderBar(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, height=80, corner_radius=0, fg_color="#1e293b")
        self.controller = app_controller
        self.pack(side="top", fill="x")
        self.pack_propagate(False)

        # Left Info
        top_title = ctk.CTkLabel(
            self,
            text="Traffic Sign Recognition using CNN",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color="#f8fafc"
        )
        top_title.pack(side="left", padx=(30, 5), pady=(12, 0))

        top_sub = ctk.CTkLabel(
            self,
            text="AI Powered Road Safety System",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color="#64748b"
        )
        top_sub.place(x=30, y=44)

        # Right Info Widgets
        self.right_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.right_frame.pack(side="right", padx=30, fill="y")

        # User Avatar Indicator
        user_avatar = ctk.CTkLabel(
            self.right_frame,
            text="👤 Admin",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color="#ffffff",
            fg_color="#3b82f6",
            corner_radius=20,
            padx=12,
            pady=6,
            height=28
        )
        user_avatar.pack(side="right", padx=5, pady=25)

        # System Clock Label
        self.clock_lbl = ctk.CTkLabel(
            self.right_frame,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color="#cbd5e1",
            bg_color="transparent"
        )
        self.clock_lbl.pack(side="right", padx=15, pady=25)

        # TensorFlow Version Badge
        self.tf_lbl = ctk.CTkLabel(
            self.right_frame,
            text=f"TF: {self.controller.tf_version}",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color="#94a3b8",
            fg_color="#0f172a",
            corner_radius=5,
            padx=8,
            pady=4
        )
        self.tf_lbl.pack(side="right", padx=10, pady=25)

        # Model Status Pill
        self.model_status_badge = ctk.CTkLabel(
            self.right_frame,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color="#ffffff",
            corner_radius=20,
            padx=15,
            pady=6,
            height=28
        )
        self.model_status_badge.pack(side="right", padx=10, pady=25)
        self.update_status(self.controller.model_status)

        # Start Clock loop
        self.update_clock()

    def update_clock(self):
        current_time = time.strftime('%H:%M:%S')
        self.clock_lbl.configure(text=current_time)
        self.after(1000, self.update_clock)

    def update_status(self, status):
        """Updates the visual appearance of the CNN loaded pill."""
        if status == "LOADED":
            self.model_status_badge.configure(text="🟢 CNN Model Loaded", fg_color="#10b981", text_color="#ffffff")
        elif status == "LOADING":
            self.model_status_badge.configure(text="🟡 Loading CNN Model...", fg_color="#fbbf24", text_color="#1e293b")
        else:
            self.model_status_badge.configure(text="🔴 CNN Model Missing", fg_color="#ef4444", text_color="#ffffff")

# =========================================================================
# COMPONENT 3: HOME DASHBOARD VIEW
# =========================================================================
class DashboardView(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = app_controller

        # --- Top Metric Cards ---
        kpi_frame = ctk.CTkFrame(self, fg_color="transparent")
        kpi_frame.pack(fill="x", pady=10)
        
        kpi_frame.columnconfigure(0, weight=1, uniform="kpi")
        kpi_frame.columnconfigure(1, weight=1, uniform="kpi")
        kpi_frame.columnconfigure(2, weight=1, uniform="kpi")

        # Card 1: Dataset Summary
        c1 = ctk.CTkFrame(kpi_frame, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155", height=120)
        c1.grid(row=0, column=0, padx=8, sticky="ew")
        c1.grid_propagate(False)
        ctk.CTkLabel(c1, text="📁  GTSRB DATASET SUMMARY", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#94a3b8").pack(anchor="w", padx=20, pady=(15, 2))
        ctk.CTkLabel(c1, text="43 Sign Classes", font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), text_color="#3b82f6").pack(anchor="w", padx=20)
        ctk.CTkLabel(c1, text="50,000+ Total High-Res Images", font=ctk.CTkFont(family="Segoe UI", size=9), text_color="#64748b").pack(anchor="w", padx=20)

        # Card 2: Model Specifications
        c2 = ctk.CTkFrame(kpi_frame, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155", height=120)
        c2.grid(row=0, column=1, padx=8, sticky="ew")
        c2.grid_propagate(False)
        ctk.CTkLabel(c2, text="🧠  CURRENT CNN MODEL STATS", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#94a3b8").pack(anchor="w", padx=20, pady=(15, 2))
        
        if self.controller.model_status == "LOADED":
            accuracy_text = "96.21% (Test Set)"
            status_sub = "Model inference ready for execution"
        elif self.controller.model_status == "LOADING":
            accuracy_text = "Loading Model..."
            status_sub = "CNN model loading in background"
        else:
            accuracy_text = "N/A"
            status_sub = "CNN model file not found!"
            
        ctk.CTkLabel(c2, text=accuracy_text, font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), text_color="#10b981").pack(anchor="w", padx=20)
        ctk.CTkLabel(c2, text="Optimized 5 Training Epochs Run", font=ctk.CTkFont(family="Segoe UI", size=9), text_color="#64748b").pack(anchor="w", padx=20)

        # Card 3: Diagnostics Hardware Status
        c3 = ctk.CTkFrame(kpi_frame, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155", height=120)
        c3.grid(row=0, column=2, padx=8, sticky="ew")
        c3.grid_propagate(False)
        ctk.CTkLabel(c3, text="💻  HARDWARE DIAGNOSTICS", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#94a3b8").pack(anchor="w", padx=20, pady=(15, 2))
        
        if self.controller.model_status == "LOADING":
            device_status = "Scanning HW..."
        else:
            device_status = "GPU ACTIVE" if self.controller.gpu_active else "CPU PIPELINE"
        
        ctk.CTkLabel(c3, text=device_status, font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), text_color="#818cf8").pack(anchor="w", padx=20)
        ctk.CTkLabel(c3, text=status_sub, font=ctk.CTkFont(family="Segoe UI", size=9), text_color="#64748b").pack(anchor="w", padx=20)

        # --- Middle Panel: Graph Section & Model Statistics Table ---
        middle_grid = ctk.CTkFrame(self, fg_color="transparent")
        middle_grid.pack(fill="x", pady=15)
        middle_grid.columnconfigure(0, weight=6, uniform="mid_grid")
        middle_grid.columnconfigure(1, weight=4, uniform="mid_grid")

        # 1. Matplotlib curve embed
        graph_box = ctk.CTkFrame(middle_grid, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155", height=325)
        graph_box.grid(row=0, column=0, padx=8, sticky="ew")
        graph_box.grid_propagate(False)
        ctk.CTkLabel(graph_box, text="📈  Training Performance Curve (Accuracy vs Loss)", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#f8fafc").pack(anchor="w", padx=20, pady=15)
        
        plot_path = "training_history.png"
        if os.path.exists(plot_path):
            try:
                pil_plot = Image.open(plot_path)
                ctk_plot = ctk.CTkImage(light_image=pil_plot, dark_image=pil_plot, size=(600, 220))
                plot_lbl = ctk.CTkLabel(graph_box, image=ctk_plot, text="")
                plot_lbl.image = ctk_plot
                plot_lbl.pack(pady=5)
            except Exception as e:
                ctk.CTkLabel(graph_box, text=f"Error displaying graph: {e}", text_color="#ef4444").pack(pady=50)
        else:
            ctk.CTkLabel(graph_box, text="Performance graphs will appear here once model runs.\nRun 'Train CNN Model' to generate training_history.png.", font=ctk.CTkFont(family="Segoe UI", size=10, slant="italic"), text_color="#64748b").pack(expand=True, pady=40)

        # 2. Model Statistics details panel
        stats_box = ctk.CTkFrame(middle_grid, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155", height=325)
        stats_box.grid(row=0, column=1, padx=8, sticky="ew")
        stats_box.grid_propagate(False)
        ctk.CTkLabel(stats_box, text="🧠  CNN Evaluation Metrics", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#f8fafc").pack(anchor="w", padx=20, pady=15)

        stats_rows = [
            ("Model Accuracy (Test)", "96.21%"),
            ("Model Loss (Test)", "0.1456"),
            ("Validation Accuracy", "99.43%"),
            ("Validation Loss", "0.0249"),
            ("Total Classes", "43 Labels"),
            ("Saved Model Size", "2.9 MB"),
            ("Confidence Threshold", f"{self.controller.confidence_threshold:.1f}%")
        ]

        for s_lbl, s_val in stats_rows:
            row_f = ctk.CTkFrame(stats_box, fg_color="transparent", height=28)
            row_f.pack(fill="x", padx=20, pady=1)
            row_f.pack_propagate(False)
            ctk.CTkLabel(row_f, text=s_lbl, font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8").pack(side="left")
            ctk.CTkLabel(row_f, text=s_val, font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#e2e8f0").pack(side="right")

        # --- Bottom Panel: Recent Predictions Table ---
        self.recent_box = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        self.recent_box.pack(fill="x", pady=15)
        self.draw_recent_table()

    def draw_recent_table(self):
        """Redraws the predictions table widget on the dashboard."""
        for widget in self.recent_box.winfo_children():
            widget.destroy()

        ctk.CTkLabel(self.recent_box, text="📋  Recent Predictions Log", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#f8fafc").pack(anchor="w", padx=20, pady=(15, 10))

        # Render Header
        hdr_frame = ctk.CTkFrame(self.recent_box, fg_color="#0f172a", height=35)
        hdr_frame.pack(fill="x", padx=20, pady=5)
        hdr_frame.pack_propagate(False)
        
        hdr_frame.columnconfigure(0, weight=2, uniform="tbl")
        hdr_frame.columnconfigure(1, weight=4, uniform="tbl")
        hdr_frame.columnconfigure(2, weight=2, uniform="tbl")
        hdr_frame.columnconfigure(3, weight=2, uniform="tbl")

        ctk.CTkLabel(hdr_frame, text="File Name", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=0, padx=10, sticky="w", pady=6)
        ctk.CTkLabel(hdr_frame, text="Predicted Output Result", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=1, padx=10, sticky="w", pady=6)
        ctk.CTkLabel(hdr_frame, text="Match Conf %", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=2, padx=10, sticky="w", pady=6)
        ctk.CTkLabel(hdr_frame, text="Inference speed", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=3, padx=10, sticky="w", pady=6)

        # Dynamic Content
        if len(self.controller.recent_predictions) == 0:
            lbl_empty = ctk.CTkLabel(self.recent_box, text="No prediction runs made yet in this session.", font=ctk.CTkFont(family="Segoe UI", size=10, slant="italic"), text_color="#64748b")
            lbl_empty.pack(pady=20)
        else:
            # Display last 3
            for idx, item in enumerate(reversed(self.controller.recent_predictions[-3:])):
                row_bg = "#1e293b" if idx % 2 == 0 else "#162031"
                row_frame = ctk.CTkFrame(self.recent_box, fg_color=row_bg, height=40)
                row_frame.pack(fill="x", padx=20, pady=2)
                row_frame.pack_propagate(False)
                
                row_frame.columnconfigure(0, weight=2, uniform="tbl")
                row_frame.columnconfigure(1, weight=4, uniform="tbl")
                row_frame.columnconfigure(2, weight=2, uniform="tbl")
                row_frame.columnconfigure(3, weight=2, uniform="tbl")

                ctk.CTkLabel(row_frame, text=item["file"][:24], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#e2e8f0").grid(row=0, column=0, padx=10, sticky="w", pady=8)
                ctk.CTkLabel(row_frame, text=item["class"], font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#3b82f6").grid(row=0, column=1, padx=10, sticky="w", pady=8)
                ctk.CTkLabel(row_frame, text=item["conf"], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#10b981").grid(row=0, column=2, padx=10, sticky="w", pady=8)
                ctk.CTkLabel(row_frame, text=item["time"], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#cbd5e1").grid(row=0, column=3, padx=10, sticky="w", pady=8)

# =========================================================================
# COMPONENT 4: ANALYZE WORKSPACE VIEW
# =========================================================================
class WorkspaceView(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = app_controller

        # Column Layout Splits
        self.columnconfigure(0, weight=6, uniform="wk")  # Left: File preview
        self.columnconfigure(1, weight=5, uniform="wk")  # Right: Results
        self.rowconfigure(0, weight=1)

        # --- Left Panel: Upload Area & Preview ---
        left_card = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        left_card.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        ctk.CTkLabel(left_card, text="📁  Target Upload Zone", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f8fafc").pack(anchor="w", pady=(0, 10))

        # Frame representing upload box
        self.preview_box = ctk.CTkFrame(left_card, fg_color="#0f172a", corner_radius=10, border_width=1, border_color="#334155")
        self.preview_box.pack(fill="both", expand=True, pady=10)
        self.preview_box.pack_propagate(False)

        self.placeholder_lbl = ctk.CTkLabel(
            self.preview_box,
            text="📥\n\nDrag & drop or upload traffic images\n\nSupports PNG, JPG, JPEG formats",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#64748b"
        )
        self.placeholder_lbl.pack(expand=True)

        self.image_canvas_lbl = ctk.CTkLabel(self.preview_box, text="", fg_color="transparent")

        # Action Buttons
        ctrl_frame = ctk.CTkFrame(left_card, fg_color="transparent")
        ctrl_frame.pack(fill="x", pady=5)

        self.btn_upload = ctk.CTkButton(
            ctrl_frame,
            text="Upload Image",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#334155",
            hover_color="#475569",
            height=42,
            cursor="hand2",
            command=self.upload_image
        )
        self.btn_upload.pack(side="left", fill="x", expand=True, padx=5)

        self.btn_predict = ctk.CTkButton(
            ctrl_frame,
            text="Predict Class Output",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#3b82f6",
            hover_color="#2563eb",
            height=42,
            cursor="hand2",
            command=self.run_predictions_pipeline
        )
        self.btn_predict.pack(side="left", fill="x", expand=True, padx=5)

        # Progress bar
        self.pbar = ctk.CTkProgressBar(left_card, height=8, progress_color="#3b82f6", fg_color="#0f172a")
        self.pbar.pack(fill="x", pady=10)
        self.pbar.set(0)

        # --- Right Panel: Settings & Detailed Output Result ---
        right_card = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        right_card.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        # Segmented selector for Sign CNN vs Light CV Mode
        ctk.CTkLabel(right_card, text="⚙️  Analyzer Configurations", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f8fafc").pack(anchor="w", pady=(0, 5))
        
        self.mode_btn = ctk.CTkSegmentedButton(
            right_card,
            values=["Traffic Signs (CNN)", "Traffic Lights (CV)"],
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#0f172a",
            selected_color="#3b82f6",
            height=35,
            command=self.on_mode_change
        )
        self.mode_btn.set("Traffic Signs (CNN)" if self.controller.mode_var == "sign" else "Traffic Lights (CV)")
        self.mode_btn.pack(fill="x", pady=10)

        # LED status block
        led_frame = ctk.CTkFrame(right_card, fg_color="transparent")
        led_frame.pack(fill="x", pady=5)
        
        self.img_status_badge = ctk.CTkLabel(
            led_frame,
            text="IMAGE: NO IMAGE",
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            text_color="#ffffff",
            fg_color="#ef4444",
            corner_radius=5,
            height=25,
            padx=10
        )
        self.img_status_badge.pack(side="left", padx=5)

        self.analysis_status_badge = ctk.CTkLabel(
            led_frame,
            text="ANALYSIS: READY",
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            text_color="#1e293b",
            fg_color="#cbd5e1",
            corner_radius=5,
            height=25,
            padx=10
        )
        self.analysis_status_badge.pack(side="left", padx=5)

        # Output Results Card Frame
        self.res_card = ctk.CTkFrame(right_card, fg_color="#0f172a", corner_radius=10, border_width=1, border_color="#334155")
        self.res_card.pack(fill="both", expand=True, pady=15)

        ctk.CTkLabel(self.res_card, text="ANALYSIS OUTPUTS", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#64748b").pack(anchor="w")

        # Class name
        self.res_title = ctk.CTkLabel(
            self.res_card,
            text="Awaiting Inference...",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color="#64748b",
            wraplength=350
        )
        self.res_title.pack(pady=(15, 10))

        # Description / Details
        self.res_desc = ctk.CTkLabel(
            self.res_card,
            text="Please upload a traffic sign or light image and execute the predictor.",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#94a3b8",
            wraplength=350,
            justify="left",
            anchor="w"
        )
        self.res_desc.pack(anchor="w", padx=5, pady=5)

        # Match confidence bar
        self.conf_frame = ctk.CTkFrame(self.res_card, fg_color="transparent")
        self.conf_frame.pack(fill="x", pady=10)
        
        self.conf_lbl = ctk.CTkLabel(self.conf_frame, text="Confidence: --", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#94a3b8")
        self.conf_lbl.pack(anchor="w")
        
        self.conf_bar = ctk.CTkProgressBar(self.conf_frame, height=8, progress_color="#3b82f6", fg_color="#1e293b")
        self.conf_bar.pack(fill="x", pady=5)
        self.conf_bar.set(0)

        # Inference speed
        self.res_time = ctk.CTkLabel(
            self.res_card,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=10, slant="italic"),
            text_color="#64748b"
        )
        self.res_time.pack(side="bottom", pady=5)

        # Restore workspace status if image was loaded
        if self.controller.selected_file_path:
            self.display_uploaded_preview()
            self.img_status_badge.configure(text="IMAGE: LOADED", fg_color="#10b981")

        # Disable Predict button if model is loading
        if self.controller.model_status == "LOADING":
            self.btn_predict.configure(state="disabled")
            self.res_title.configure(text="Loading CNN Model...", text_color="#fbbf24")
            self.res_desc.configure(text="Please wait. The deep learning system is initializing TensorFlow and loading the CNN weights file in a background thread.")
            self.analysis_status_badge.configure(text="ANALYSIS: LOADING", fg_color="#fbbf24", text_color="#1e293b")

    def on_mode_change(self, val):
        self.controller.mode_var = "sign" if "Signs" in val else "light"
        self.clear_workspace_panel()

    def clear_workspace_panel(self):
        self.res_title.configure(text="Awaiting Inference...", text_color="#64748b")
        self.res_desc.configure(text="Please load an image and click Predict.")
        self.res_time.configure(text="")
        self.pbar.set(0)
        self.conf_bar.set(0)
        self.conf_bar_lbl_text("Confidence: --")
        self.conf_bar.configure(progress_color="#3b82f6")

    def conf_bar_lbl_text(self, txt):
        self.conf_lbl.configure(text=txt)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not file_path:
            return
        
        self.controller.selected_file_path = file_path
        self.img_status_badge.configure(text="IMAGE: LOADED", fg_color="#10b981")
        self.clear_workspace_panel()
        self.display_uploaded_preview()

    def display_uploaded_preview(self):
        if not self.controller.selected_file_path:
            return
            
        try:
            pil_img = Image.open(self.controller.selected_file_path)
            
            # Scaled size
            w, h = pil_img.size
            max_w, max_h = 500, 360
            ratio = min(max_w/w, max_h/h)
            new_w, new_h = int(w*ratio), int(h*ratio)
            
            # Create CTK Image
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
            
            self.placeholder_lbl.pack_forget()
            self.image_canvas_lbl.configure(image=ctk_img)
            self.image_canvas_lbl.image = ctk_img
            self.image_canvas_lbl.pack(expand=True)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load preview image:\n{e}")

    def run_predictions_pipeline(self):
        if not self.controller.selected_file_path:
            messagebox.showwarning("No Image", "Please upload an image first!")
            return
            
        self.btn_predict.configure(state="disabled")
        self.btn_upload.configure(state="disabled")
        self.res_title.configure(text="Processing Analysis...", text_color="#fbbf24")
        self.analysis_status_badge.configure(text="ANALYSIS: RUNNING", fg_color="#fbbf24", text_color="#1e293b")
        
        self.progressbar_step(0)

    def progressbar_step(self, val):
        if val <= 100:
            self.pbar.set(val / 100)
            self.after(10, lambda: self.progressbar_step(val + 5))
        else:
            self.btn_predict.configure(state="normal")
            self.btn_upload.configure(state="normal")
            self.execute_prediction()

    def execute_prediction(self):
        if not self.controller.selected_file_path:
            return
            
        start_time = time.time()
        fname = os.path.basename(self.controller.selected_file_path)
        
        try:
            pil_img = Image.open(self.controller.selected_file_path)
            img_array = np.array(pil_img.convert('RGB'))

            if self.controller.mode_var == "sign":
                # --- CNN Sign Classifier ---
                if self.controller.model is None:
                    messagebox.showerror("Model Error", "Trained model weights 'traffic_sign_model.h5' was not found. Please train first.")
                    self.res_title.configure(text="Model Missing", text_color="#ef4444")
                    self.analysis_status_badge.configure(text="ANALYSIS: READY", fg_color="#cbd5e1", text_color="#1e293b")
                    return
                
                # Preprocess
                img_cv = cv2.resize(img_array, (30, 30))
                img_cv = img_cv / 255.0
                img_batch = np.expand_dims(img_cv, axis=0)

                # Inference
                preds = self.controller.model.predict(img_batch)[0]
                pred_class = np.argmax(preds)
                confidence = preds[pred_class] * 100
                sign_name = get_class_name(pred_class)
                
                inf_time = time.time() - start_time
                time_str = f"{inf_time:.4f} seconds"

                # Update outputs
                self.res_title.configure(text=sign_name, text_color="#3b82f6")
                
                # Get Description & Advice
                details = get_sign_details(pred_class)
                desc_text = (
                    f"• **Category**: {details['category']}\n"
                    f"• **Description**: {details['description']}\n\n"
                    f"• **Road Safety Advice**: {details['advice']}"
                )
                self.res_desc.configure(text=desc_text)
                
                # Confidence Progress bar & Dynamic Color change
                self.conf_bar.set(confidence / 100)
                if confidence >= 85.0:
                    self.conf_bar.configure(progress_color="#10b981")  # Green
                elif confidence >= 65.0:
                    self.conf_bar.configure(progress_color="#fbbf24")  # Yellow
                else:
                    self.conf_bar.configure(progress_color="#ef4444")  # Red
                    
                self.conf_bar_lbl_text(f"Confidence Match Score: {confidence:.2f}%")
                self.res_time.configure(text=f"Inference execution time: {time_str}")
                self.analysis_status_badge.configure(text="ANALYSIS: COMPLETE", fg_color="#10b981", text_color="#ffffff")

                # Log predictions
                self.controller.recent_predictions.append({
                    "file": fname,
                    "class": sign_name,
                    "conf": f"{confidence:.1f}%",
                    "time": f"{inf_time*1000:.1f}ms",
                    "mode": "Sign (CNN)"
                })

            else:
                # --- CV HSV Light Classifier ---
                hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
                
                # Red Hue ranges
                lower_red1 = np.array([0, 40, 50])
                upper_red1 = np.array([15, 255, 255])
                lower_red2 = np.array([160, 40, 50])
                upper_red2 = np.array([180, 255, 255])
                mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
                
                # Yellow Hue range
                lower_yellow = np.array([16, 40, 50])
                upper_yellow = np.array([30, 255, 255])
                mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
                
                # Green Hue range
                lower_green = np.array([31, 40, 50])
                upper_green = np.array([90, 255, 255])
                mask_green = cv2.inRange(hsv, lower_green, upper_green)
                
                r_pix = cv2.countNonZero(mask_red)
                y_pix = cv2.countNonZero(mask_yellow)
                g_pix = cv2.countNonZero(mask_green)
                
                total = r_pix + y_pix + g_pix
                inf_time = time.time() - start_time
                time_str = f"{inf_time:.4f} seconds"

                if total == 0:
                    self.res_title.configure(text="No active bulb detected", text_color="#ef4444")
                    self.res_desc.configure(text="OpenCV color space masking returned 0 active pixels.")
                    self.conf_bar.set(0)
                    self.conf_bar_lbl_text("Confidence: 0.0%")
                    self.res_time.configure(text=f"Inference execution time: {time_str}")
                    self.analysis_status_badge.configure(text="ANALYSIS: COMPLETE", fg_color="#10b981", text_color="#ffffff")
                    return

                confs = [r_pix/total, y_pix/total, g_pix/total]
                max_idx = np.argmax(confs)
                max_conf = confs[max_idx] * 100
                
                # Enforce Confidence Threshold Check (adjustable in settings!)
                if max_conf < self.controller.confidence_threshold:
                    state_lbl = "Unsure (Low Confidence)"
                    self.res_title.configure(text=state_lbl, text_color="#94a3b8")
                    desc_text = (
                        f"Active Pixel Densities: Red={confs[0]*100:.1f}%, Yellow={confs[1]*100:.1f}%, Green={confs[2]*100:.1f}%\n\n"
                        f"Status: Prediction suspended because color match density fell below configured {self.controller.confidence_threshold:.1f}% barrier in Settings."
                    )
                    self.conf_bar.configure(progress_color="#ef4444")
                else:
                    labels = ["RED (STOP)", "YELLOW (GET READY)", "GREEN (GO)"]
                    state_lbl = labels[max_idx]
                    
                    colors = ["#f87171", "#fbbf24", "#34d399"]
                    self.res_title.configure(text=state_lbl, text_color=colors[max_idx])
                    
                    advices = [
                        "Bring the vehicle to a full stop. Do not cross the stop line.",
                        "Prepare to halt. Slow down if approaching intersection. Do not accelerate.",
                        "Go. Proceed through intersection safely if roadway is clear."
                    ]
                    desc_text = (
                        f"• **Category**: Traffic Light Signal\n"
                        f"• **Active Bulb**: {['Red', 'Yellow', 'Green'][max_idx]} color spectrum isolated.\n\n"
                        f"• **Road Safety Advice**: {advices[max_idx]}"
                    )
                    
                    if max_idx == 0:
                        self.conf_bar.configure(progress_color="#ef4444")
                    elif max_idx == 1:
                        self.conf_bar.configure(progress_color="#fbbf24")
                    else:
                        self.conf_bar.configure(progress_color="#10b981")

                self.res_desc.configure(text=desc_text)
                self.conf_bar.set(max_conf / 100)
                self.conf_bar_lbl_text(f"Color Match Confidence: {max_conf:.2f}%")
                self.res_time.configure(text=f"Inference execution time: {time_str}")
                self.analysis_status_badge.configure(text="ANALYSIS: COMPLETE", fg_color="#10b981", text_color="#ffffff")

                # Log predictions
                self.controller.recent_predictions.append({
                    "file": fname,
                    "class": state_lbl,
                    "conf": f"{max_conf:.1f}%",
                    "time": f"{inf_time*1000:.1f}ms",
                    "mode": "Light (CV)"
                })

        except Exception as e:
            messagebox.showerror("Error", f"Failed to execute prediction: {e}")

# =========================================================================
# COMPONENT 5: HISTORY VIEW (Session Logs Manager)
# =========================================================================
class HistoryView(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = app_controller

        # Table header
        title_lbl = ctk.CTkLabel(self, text="📜  Session Prediction History Database", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color="#f8fafc")
        title_lbl.pack(anchor="w", padx=30, pady=20)

        # Control Panel frame
        ctrl_frame = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=8, height=60)
        ctrl_frame.pack(fill="x", padx=30, pady=(0, 15))
        ctrl_frame.pack_propagate(False)

        self.btn_clear = ctk.CTkButton(
            ctrl_frame,
            text="Clear History Logs",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#ef4444",
            hover_color="#dc2626",
            height=35,
            cursor="hand2",
            command=self.clear_logs
        )
        self.btn_clear.pack(side="left", padx=15, pady=12)

        self.btn_download = ctk.CTkButton(
            ctrl_frame,
            text="Download Full Report (.txt)",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#3b82f6",
            hover_color="#2563eb",
            height=35,
            cursor="hand2",
            command=self.download_report
        )
        self.btn_download.pack(side="right", padx=15, pady=12)

        # Scrollable table container
        self.table_box = ctk.CTkScrollableFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        self.table_box.pack(fill="both", expand=True, padx=30, pady=10)

        self.draw_history_grid()

    def draw_history_grid(self):
        # Clear previous widgets
        for w in self.table_box.winfo_children():
            w.destroy()

        # Render Header
        hdr = ctk.CTkFrame(self.table_box, fg_color="#0f172a", height=38)
        hdr.pack(fill="x", padx=10, pady=5)
        hdr.pack_propagate(False)

        hdr.columnconfigure(0, weight=1, uniform="hist")
        hdr.columnconfigure(1, weight=3, uniform="hist")
        hdr.columnconfigure(2, weight=4, uniform="hist")
        hdr.columnconfigure(3, weight=2, uniform="hist")
        hdr.columnconfigure(4, weight=2, uniform="hist")

        ctk.CTkLabel(hdr, text="ID", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=0, padx=5, sticky="w", pady=8)
        ctk.CTkLabel(hdr, text="File Name", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=1, padx=5, sticky="w", pady=8)
        ctk.CTkLabel(hdr, text="Class Output", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=2, padx=5, sticky="w", pady=8)
        ctk.CTkLabel(hdr, text="Confidence", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=3, padx=5, sticky="w", pady=8)
        ctk.CTkLabel(hdr, text="Latency", font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#818cf8").grid(row=0, column=4, padx=5, sticky="w", pady=8)

        if len(self.controller.recent_predictions) == 0:
            ctk.CTkLabel(self.table_box, text="Database table empty. Run analyze workspace first.", font=ctk.CTkFont(family="Segoe UI", size=11, slant="italic"), text_color="#64748b").pack(pady=40)
        else:
            for idx, item in enumerate(self.controller.recent_predictions):
                row_bg = "#1e293b" if idx % 2 == 0 else "#162031"
                row = ctk.CTkFrame(self.table_box, fg_color=row_bg, height=40)
                row.pack(fill="x", padx=10, pady=2)
                row.pack_propagate(False)

                row.columnconfigure(0, weight=1, uniform="hist")
                row.columnconfigure(1, weight=3, uniform="hist")
                row.columnconfigure(2, weight=4, uniform="hist")
                row.columnconfigure(3, weight=2, uniform="hist")
                row.columnconfigure(4, weight=2, uniform="hist")

                ctk.CTkLabel(row, text=f"#{idx+1}", font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8").grid(row=0, column=0, padx=5, sticky="w", pady=8)
                ctk.CTkLabel(row, text=item["file"][:26], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#e2e8f0").grid(row=0, column=1, padx=5, sticky="w", pady=8)
                ctk.CTkLabel(row, text=item["class"], font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#3b82f6").grid(row=0, column=2, padx=5, sticky="w", pady=8)
                ctk.CTkLabel(row, text=item["conf"], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#10b981").grid(row=0, column=3, padx=5, sticky="w", pady=8)
                ctk.CTkLabel(row, text=item["time"], font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#cbd5e1").grid(row=0, column=4, padx=5, sticky="w", pady=8)

    def clear_logs(self):
        if len(self.controller.recent_predictions) == 0:
            return
        if messagebox.askyesno("Confirm Clear", "Are you sure you want to permanently clear the prediction history logs?"):
            self.controller.recent_predictions.clear()
            self.draw_history_grid()

    def download_report(self):
        self.controller.download_report_to_disk()

# =========================================================================
# COMPONENT 6: SETTINGS VIEW (Configuration Manager)
# =========================================================================
class SettingsView(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = app_controller

        title_lbl = ctk.CTkLabel(self, text="⚙️  System Settings Manager", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color="#f8fafc")
        title_lbl.pack(anchor="w", padx=30, pady=20)

        # Settings Card Box
        set_card = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        set_card.pack(fill="x", padx=30, pady=10)

        # Setting 1: Confidence Threshold (Adjustable Slider!)
        ctk.CTkLabel(set_card, text="⚙️ Adjust Traffic Light Confidence Barrier", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#3b82f6").pack(anchor="w", pady=(0, 5))
        ctk.CTkLabel(set_card, text="Filters out predictions with weak HSV color intensity values. If score is lower than configured, outputs 'Unsure'.", font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8").pack(anchor="w", pady=(0, 15))

        slider_frame = ctk.CTkFrame(set_card, fg_color="transparent")
        slider_frame.pack(fill="x", pady=5)
        
        self.slider_val_lbl = ctk.CTkLabel(slider_frame, text=f"Threshold value: {self.controller.confidence_threshold:.1f}%", font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), text_color="#e2e8f0")
        self.slider_val_lbl.pack(side="left", padx=(0, 20))

        self.threshold_slider = ctk.CTkSlider(
            slider_frame,
            from_=50.0,
            to=90.0,
            number_of_steps=40,
            height=16,
            command=self.on_slider_move
        )
        self.threshold_slider.set(self.controller.confidence_threshold)
        self.threshold_slider.pack(side="left", fill="x", expand=True)

        # Divider line
        ctk.CTkFrame(set_card, height=1, fg_color="#334155").pack(fill="x", pady=25)

        # Setting 2: Themes Configuration Toggle
        ctk.CTkLabel(set_card, text="🎨 Dashboard Palette Themes", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#3b82f6").pack(anchor="w", pady=(0, 5))
        ctk.CTkLabel(set_card, text="Adjust application visual mode parameters (Light/Dark themes).", font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8").pack(anchor="w", pady=(0, 15))

        self.theme_btn = ctk.CTkSegmentedButton(
            set_card,
            values=["Dark Mode Theme", "Light Mode Theme"],
            selected_color="#3b82f6",
            height=35,
            command=self.toggle_app_theme
        )
        self.theme_btn.set("Dark Mode Theme")
        self.theme_btn.pack(anchor="w", pady=5)

    def on_slider_move(self, val):
        self.controller.confidence_threshold = float(val)
        self.slider_val_lbl.configure(text=f"Threshold value: {val:.1f}%")

    def toggle_app_theme(self, val):
        if "Dark" in val:
            ctk.set_appearance_mode("dark")
        else:
            ctk.set_appearance_mode("light")

# =========================================================================
# COMPONENT 7: ABOUT VIEW (Project specifications documentation)
# =========================================================================
class AboutView(ctk.CTkFrame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = app_controller

        # Title
        ctk.CTkLabel(self, text="ℹ️  Project Documentation Details", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color="#f8fafc").pack(anchor="w", padx=30, pady=20)

        # Card 1: Project Description
        c1 = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        c1.pack(fill="x", padx=30, pady=10)
        ctk.CTkLabel(c1, text="Project Objectives & Methodology", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#3b82f6").pack(anchor="w", pady=(0, 10))
        desc = (
            "This software product serves as a complete college mini-project demonstrating key fields of computer vision "
            "and traffic automation. Autonomous vehicles require rapid and reliable inputs to recognize road symbols "
            "and active traffic lights. We solve both paradigms in this application by combining Deep Learning and "
            "Classical Computer Vision rules into a unified dashboard."
        )
        ctk.CTkLabel(c1, text=desc, font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8", wraplength=950, justify="left").pack(anchor="w")

        # Card 2: Neural Network specs
        c2 = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        c2.pack(fill="x", padx=30, pady=10)
        ctk.CTkLabel(c2, text="CNN Architecture Layers", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#3b82f6").pack(anchor="w", pady=(0, 10))
        cnn_details = (
            "• **Input shape**: (30, 30, 3) normalized RGB arrays.\n"
            "• **Convolution Block 1**: 2x Conv2D (32 filters, 5x5) -> MaxPool2D (2x2) -> Dropout (25%)\n"
            "• **Convolution Block 2**: 2x Conv2D (64 filters, 3x3) -> MaxPool2D (2x2) -> Dropout (25%)\n"
            "• **Classification Head**: Flatten -> Dense (256 nodes, ReLU) -> Dropout (50%) -> Dense (43 nodes, Softmax)\n"
            "• **Output Classification**: Categorizes 43 distinct classes from the GTSRB dataset."
        )
        ctk.CTkLabel(c2, text=cnn_details, font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8", justify="left").pack(anchor="w")

        # Card 3: Developer Info
        c3 = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
        c3.pack(fill="x", padx=30, pady=10)
        ctk.CTkLabel(c3, text="Academic Credits", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#3b82f6").pack(anchor="w", pady=(0, 10))
        credits = (
            "• Course: B.Tech / BCA Mini Project Submission\n"
            "• Development Platform: VS Code + Google Colab\n"
            "• Key Frameworks: TensorFlow • Keras • OpenCV • CustomTkinter • Pillow"
        )
        ctk.CTkLabel(c3, text=credits, font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#94a3b8", justify="left").pack(anchor="w")

        ctk.CTkFrame(self, fg_color="transparent", height=20).pack()

# =========================================================================
# MAIN APP CONTROLLER
# =========================================================================
class TrafficVisionDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configuration Parameters
        self.title("Smart Traffic Vision System - Executive Analytics Dashboard")
        self.geometry("1600x900")
        self.configure(fg_color="#0f172a")  # Slate 900
        self.minsize(1600, 900)

        # Maximize Window
        try:
            self.state('zoomed')
        except:
            pass

        # Shared State Variables
        self.model_path = "traffic_sign_model.h5"
        self.model = None
        self.selected_file_path = None
        self.mode_var = "sign"
        self.confidence_threshold = 65.0
        self.tf_version = "Loading..."
        self.gpu_active = False
        
        # predictions log database
        self.recent_predictions = []

        # Check and Load CNN model asynchronously
        self.model_status = "LOADING"
        threading.Thread(target=self.async_load_model, daemon=True).start()

        # Build GUI Components
        self.sidebar = SidebarMenu(self, self)
        self.header = HeaderBar(self, self)
        
        # View Container
        self.view_container = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.view_container.pack(fill="both", expand=True)

        self.active_view = None
        self.active_view_id = ""

        # Load Default Dashboard View
        self.switch_view("home")

    def async_load_model(self):
        """Loads TensorFlow and the CNN model in a background thread to optimize startup latency."""
        model = None
        tf_ver = "Unknown"
        gpu_count = 0
        
        try:
            # Lazy import TensorFlow in background thread
            import tensorflow as tf
            tf_ver = tf.__version__
            
            # Check GPU availability
            gpus = tf.config.list_physical_devices('GPU')
            gpu_count = len(gpus)
            
            # Load CNN model weights
            if os.path.exists(self.model_path):
                model = tf.keras.models.load_model(self.model_path)
                status = "LOADED"
            else:
                status = "MISSING"
        except Exception as e:
            status = "ERROR"
            print(f"[!] Error loading model asynchronously: {e}")
            
        # Schedule update back to main thread
        self.after(0, lambda: self.on_model_loaded(model, status, tf_ver, gpu_count))

    def on_model_loaded(self, model, status, tf_ver, gpu_count):
        """Callback executed on the main thread when background loading completes."""
        self.model = model
        self.model_status = status
        self.tf_version = tf_ver
        self.gpu_active = (gpu_count > 0)
        
        # Update header status bar pill
        if hasattr(self, 'header'):
            self.header.update_status(status)
            self.header.tf_lbl.configure(text=f"TF: {tf_ver}")
            
        # Refresh current view to update buttons or metrics
        if self.active_view_id == "home":
            # Refresh home view
            self.switch_view("home", force_refresh=True)
        elif self.active_view_id == "workspace":
            # Refresh workspace view details
            if hasattr(self.active_view, "btn_predict"):
                if status == "LOADED":
                    self.active_view.btn_predict.configure(state="normal")
                    self.active_view.res_title.configure(text="Awaiting Inference...", text_color="#64748b")
                    self.active_view.res_desc.configure(text="Please upload a traffic sign or light image and execute the predictor.")
                    self.active_view.analysis_status_badge.configure(text="ANALYSIS: READY", fg_color="#cbd5e1", text_color="#1e293b")
                else:
                    self.active_view.res_title.configure(text="CNN Model Missing", text_color="#ef4444")
                    self.active_view.res_desc.configure(text="Trained model weights 'traffic_sign_model.h5' was not found. Please run train.py first.")
                    self.active_view.analysis_status_badge.configure(text="ANALYSIS: READY", fg_color="#cbd5e1", text_color="#1e293b")

    def switch_view(self, view_id, force_refresh=False):
        """Switches the view inside the main content frame."""
        if self.active_view_id == view_id and not force_refresh:
            return
            
        # Clean current panel
        if self.active_view:
            self.active_view.destroy()

        # Instantiate matching class
        if view_id == "home":
            self.active_view = DashboardView(self.view_container, self)
        elif view_id == "workspace":
            self.active_view = WorkspaceView(self.view_container, self)
        elif view_id == "analytics":
            # For this simple project, we show the Performance Curve
            self.active_view = ctk.CTkFrame(self.view_container, fg_color="transparent")
            self.active_view.pack(fill="both", expand=True, padx=40, pady=30)
            ctk.CTkLabel(self.active_view, text="📊  Detailed Model Performance Metrics", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color="#f8fafc").pack(anchor="w", pady=10)
            
            # Embed training curves
            perf_card = ctk.CTkFrame(self.active_view, fg_color="#1e293b", corner_radius=12, border_width=1, border_color="#334155")
            perf_card.pack(fill="both", expand=True, pady=10)
            
            plot_path = "training_history.png"
            if os.path.exists(plot_path):
                pil_plot = Image.open(plot_path)
                ctk_plot = ctk.CTkImage(light_image=pil_plot, dark_image=pil_plot, size=(750, 280))
                lbl = ctk.CTkLabel(perf_card, image=ctk_plot, text="")
                lbl.image = ctk_plot
                lbl.pack(pady=20)
                ctk.CTkLabel(perf_card, text="Convergence Graphs: Validation Accuracy reaches 99.4% and Loss drops below 0.025", font=ctk.CTkFont(family="Segoe UI", size=11, slant="italic"), text_color="#94a3b8").pack()
            else:
                ctk.CTkLabel(perf_card, text="Training performance curves will appear here after model training.", font=ctk.CTkFont(family="Segoe UI", size=12, slant="italic"), text_color="#64748b").pack(pady=80)
                
        elif view_id == "history":
            self.active_view = HistoryView(self.view_container, self)
        elif view_id == "settings":
            self.active_view = SettingsView(self.view_container, self)
        elif view_id == "about":
            self.active_view = AboutView(self.view_container, self)

        # Draw panel
        self.active_view.pack(fill="both", expand=True)
        self.active_view_id = view_id
        
        # Update sidebar highlighting
        self.sidebar.highlight_active(view_id)

    def download_report_to_disk(self):
        """Generates and downloads a report (.txt) file to disk."""
        if len(self.recent_predictions) == 0:
            messagebox.showwarning("No Predictions", "No prediction logs found to generate a report.")
            return
        
        report_path = "prediction_report.txt"
        try:
            with open(report_path, "w") as f:
                f.write("==================================================\n")
                f.write("    TRAFFIC VISION SYSTEM - PREDICTION REPORT\n")
                f.write("==================================================\n")
                f.write(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Predictions Evaluated: {len(self.recent_predictions)}\n\n")
                for idx, item in enumerate(self.recent_predictions):
                    f.write(f"Prediction #{idx+1}:\n")
                    f.write(f"  - File Name: {item['file']}\n")
                    f.write(f"  - Predicted Output: {item['class']}\n")
                    f.write(f"  - Confidence Score: {item['conf']}\n")
                    f.write(f"  - Inference Latency: {item['time']}\n")
                    f.write(f"  - Mode: {item['mode']}\n")
                    f.write("-"*50 + "\n")
            messagebox.showinfo("Report Saved", f"Successfully saved prediction report to:\n{os.path.abspath(report_path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save report: {e}")

if __name__ == "__main__":
    app = TrafficVisionDashboard()
    app.mainloop()
