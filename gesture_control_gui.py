import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os
import json
import threading
import time
import cv2
import shutil
import mediapipe as mp

class GestureControlGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Gesture Control System")
        self.root.geometry("900x700")
        self.root.configure(bg='#2c3e50')
        
        # Variables
        self.gesture_process = None
        self.is_running = False
        self.settings = self.load_settings()
        
        # Create GUI elements
        self.create_widgets()
        
    def load_settings(self):
        """Load settings from JSON file"""
        default_settings = {
            'sensitivity': 1.0,
            'show_help': True,
            'max_hands': 2,
            'detection_confidence': 0.75
        }
        
        if os.path.exists('gesture_settings.json'):
            try:
                with open('gesture_settings.json', 'r') as f:
                    loaded_settings = json.load(f)
                    default_settings.update(loaded_settings)
            except:
                pass
        
        return default_settings
    
    def save_settings(self):
        """Save settings to JSON file"""
        try:
            with open('gesture_settings.json', 'w') as f:
                json.dump(self.settings, f, indent=4)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save settings: {str(e)}")
    
    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, 
                               text="🖱️ Gesture Mouse Control", 
                               font=('Arial', 18, 'bold'),
                               bg='#2c3e50',
                               fg='#ecf0f1')
        title_label.pack(pady=(0, 20))
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Control Tab
        control_frame = tk.Frame(notebook, bg='#2c3e50')
        notebook.add(control_frame, text="Control")
        self.create_control_tab(control_frame)
        
        # Settings Tab
        settings_frame = tk.Frame(notebook, bg='#2c3e50')
        notebook.add(settings_frame, text="Settings")
        self.create_settings_tab(settings_frame)
        
        # Customize Tab
        customize_frame = tk.Frame(notebook, bg='#2c3e50')
        notebook.add(customize_frame, text="Customize")
        self.create_customize_tab(customize_frame)
        
        # Help Tab
        help_frame = tk.Frame(notebook, bg='#2c3e50')
        notebook.add(help_frame, text="Help")
        self.create_help_tab(help_frame)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(main_frame, 
                             textvariable=self.status_var,
                             bg='#34495e',
                             fg='#ecf0f1',
                             font=('Arial', 9),
                             relief=tk.SUNKEN,
                             anchor=tk.W)
        status_bar.pack(fill=tk.X, pady=(10, 0))
    
    def create_control_tab(self, parent):
        """Create the main control tab"""
        # Control buttons frame
        control_frame = tk.Frame(parent, bg='#2c3e50')
        control_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Recognition mode selection (moved from Customize tab)
        mode_frame = tk.Frame(control_frame, bg='#2c3e50')
        mode_frame.pack(pady=(0, 15), anchor=tk.W)
        mode_label = tk.Label(mode_frame, text="Recognition Mode:", font=('Arial', 12, 'bold'), bg='#2c3e50', fg='#f1c40f')
        mode_label.pack(side=tk.LEFT, padx=(0, 10))
        self.recognition_mode_var = tk.StringVar(value=self.settings.get('recognition_mode', 'rule'))
        rule_radio = tk.Radiobutton(mode_frame, text="Rule-based", variable=self.recognition_mode_var, value='rule', bg='#2c3e50', fg='#ecf0f1', selectcolor='#34495e', font=('Arial', 11), command=self.save_recognition_mode)
        rule_radio.pack(side=tk.LEFT, padx=5)
        model_radio = tk.Radiobutton(mode_frame, text="Custom Model", variable=self.recognition_mode_var, value='model', bg='#2c3e50', fg='#ecf0f1', selectcolor='#34495e', font=('Arial', 11), command=self.save_recognition_mode)
        model_radio.pack(side=tk.LEFT, padx=5)
        
        # Start/Stop button
        self.start_button = tk.Button(control_frame,
                                     text="🚀 Start Gesture Control",
                                     font=('Arial', 14, 'bold'),
                                     bg='#27ae60',
                                     fg='white',
                                     relief=tk.FLAT,
                                     padx=20,
                                     pady=10,
                                     command=self.toggle_gesture_control)
        self.start_button.pack(pady=20)
        
        # Status display
        status_frame = tk.Frame(control_frame, bg='#2c3e50')
        status_frame.pack(fill=tk.X, pady=20)
        
        self.status_label = tk.Label(status_frame,
                                    text="Status: Stopped",
                                    font=('Arial', 12),
                                    bg='#2c3e50',
                                    fg='#e74c3c')
        self.status_label.pack()
        
        # Quick settings
        quick_frame = tk.Frame(control_frame, bg='#2c3e50')
        quick_frame.pack(fill=tk.X, pady=20)
        
        header_label = tk.Label(quick_frame, 
                               text="Quick Controls", 
                               font=('Arial', 12, 'bold'),
                               bg='#2c3e50',
                               fg='#3498db')
        header_label.pack()
        
        # Sensitivity slider
        sensitivity_frame = tk.Frame(quick_frame, bg='#2c3e50')
        sensitivity_frame.pack(fill=tk.X, pady=10)
        
        sensitivity_label = tk.Label(sensitivity_frame, 
                                    text="Sensitivity:", 
                                    font=('Arial', 10),
                                    bg='#2c3e50',
                                    fg='#bdc3c7')
        sensitivity_label.pack(side=tk.LEFT)
        
        self.sensitivity_var = tk.DoubleVar(value=self.settings['sensitivity'])
        sensitivity_slider = ttk.Scale(sensitivity_frame,
                                      from_=0.1,
                                      to=3.0,
                                      orient=tk.HORIZONTAL,
                                      variable=self.sensitivity_var,
                                      command=self.update_sensitivity)
        sensitivity_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        
        self.sensitivity_label = tk.Label(sensitivity_frame,
                                         text=f"{self.settings['sensitivity']:.1f}",
                                         bg='#2c3e50',
                                         fg='#3498db',
                                         font=('Arial', 10, 'bold'))
        self.sensitivity_label.pack(side=tk.RIGHT, padx=(10, 0))
        
        # Gesture info
        info_frame = tk.Frame(control_frame, bg='#2c3e50')
        info_frame.pack(fill=tk.BOTH, expand=True, pady=20)
        
        info_header = tk.Label(info_frame, 
                              text="Gesture Mappings (Dual Hand Support)", 
                              font=('Arial', 12, 'bold'),
                              bg='#2c3e50',
                              fg='#3498db')
        info_header.pack()
        
        gestures_text = """
🖐️  Palm open (all fingers extended except thumb) → Move cursor
🤏 Pinch (thumb + index close) → Left click
👌 OK sign (pinch + middle up, others down) → Double click
✌️  Peace sign (index + middle up, others down) → Right click
☝️  Point up (index only) → Scroll up
👎 Thumbs down (thumb down, all others up) → Scroll down

🎨 Hand Identification:
🟢 Green landmarks → Left hand (leftmost position)
🔴 Red landmarks → Right hand (rightmost position)

⌨️  Keyboard shortcuts:
'a' → Toggle activation
'+' → Increase sensitivity
'-' → Decrease sensitivity
'r' → Reset cursor position
'h' → Show/hide help
'q' → Quit
        """
        
        gesture_info = tk.Text(info_frame,
                              height=15,
                              bg='#34495e',
                              fg='#ecf0f1',
                              font=('Consolas', 10),
                              relief=tk.FLAT,
                              padx=10,
                              pady=10)
        gesture_info.pack(fill=tk.BOTH, expand=True, pady=10)
        gesture_info.insert(tk.END, gestures_text)
        gesture_info.config(state=tk.DISABLED)
    
    def create_settings_tab(self, parent):
        """Create the settings tab"""
        settings_frame = tk.Frame(parent, bg='#2c3e50')
        settings_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Settings form
        form_frame = tk.Frame(settings_frame, bg='#2c3e50')
        form_frame.pack(fill=tk.BOTH, expand=True)
        
        # Detection settings
        detection_frame = tk.Frame(form_frame, bg='#2c3e50')
        detection_frame.pack(fill=tk.X, pady=10)
        
        detection_header = tk.Label(detection_frame, 
                                   text="Detection Settings", 
                                   font=('Arial', 12, 'bold'),
                                   bg='#2c3e50',
                                   fg='#3498db')
        detection_header.pack(anchor=tk.W)
        
        # Detection confidence
        confidence_frame = tk.Frame(detection_frame, bg='#2c3e50')
        confidence_frame.pack(fill=tk.X, pady=5)
        
        confidence_label = tk.Label(confidence_frame, 
                                   text="Detection Confidence:", 
                                   font=('Arial', 10),
                                   bg='#2c3e50',
                                   fg='#bdc3c7')
        confidence_label.pack(side=tk.LEFT)
        
        self.confidence_var = tk.DoubleVar(value=self.settings['detection_confidence'])
        confidence_spinbox = ttk.Spinbox(confidence_frame,
                                        from_=0.1,
                                        to=1.0,
                                        increment=0.05,
                                        textvariable=self.confidence_var,
                                        width=10)
        confidence_spinbox.pack(side=tk.LEFT, padx=(10, 0))
        
        # Max hands
        max_hands_frame = tk.Frame(detection_frame, bg='#2c3e50')
        max_hands_frame.pack(fill=tk.X, pady=5)
        
        max_hands_label = tk.Label(max_hands_frame, 
                                  text="Maximum Hands:", 
                                  font=('Arial', 10),
                                  bg='#2c3e50',
                                  fg='#bdc3c7')
        max_hands_label.pack(side=tk.LEFT)
        
        self.max_hands_var = tk.IntVar(value=self.settings['max_hands'])
        max_hands_spinbox = ttk.Spinbox(max_hands_frame,
                                       from_=1,
                                       to=2,
                                       textvariable=self.max_hands_var,
                                       width=10)
        max_hands_spinbox.pack(side=tk.LEFT, padx=(10, 0))
        
        # Display settings
        display_frame = tk.Frame(form_frame, bg='#2c3e50')
        display_frame.pack(fill=tk.X, pady=10)
        
        display_header = tk.Label(display_frame, 
                                 text="Display Settings", 
                                 font=('Arial', 12, 'bold'),
                                 bg='#2c3e50',
                                 fg='#3498db')
        display_header.pack(anchor=tk.W)
        
        # Show help toggle
        help_frame = tk.Frame(display_frame, bg='#2c3e50')
        help_frame.pack(fill=tk.X, pady=5)
        
        self.show_help_var = tk.BooleanVar(value=self.settings['show_help'])
        help_checkbox = tk.Checkbutton(help_frame,
                                      text="Show help text on startup",
                                      variable=self.show_help_var,
                                      bg='#2c3e50',
                                      fg='#bdc3c7',
                                      selectcolor='#34495e',
                                      font=('Arial', 10))
        help_checkbox.pack(anchor=tk.W)
        
        # Save button
        save_button = tk.Button(form_frame,
                               text="💾 Save Settings",
                               font=('Arial', 12, 'bold'),
                               bg='#3498db',
                               fg='white',
                               relief=tk.FLAT,
                               padx=20,
                               pady=10,
                               command=self.save_all_settings)
        save_button.pack(pady=20)
    
    def create_customize_tab(self, parent):
        """Create the customize tab for gesture mapping and help"""
        customize_frame = tk.Frame(parent, bg='#2c3e50')
        customize_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        header = tk.Label(customize_frame,
                         text="Customize Controls",
                         font=('Arial', 14, 'bold'),
                         bg='#2c3e50',
                         fg='#f1c40f')
        header.pack(pady=(0, 10))

        desc = tk.Label(customize_frame,
                        text="Here you can train the system to recognize your own hand signs for each action. Click a button below, perform the gesture in front of your webcam, and the system will collect images for training.",
                        font=('Arial', 11),
                        bg='#2c3e50',
                        fg='#ecf0f1',
                        justify=tk.LEFT)
        desc.pack(anchor=tk.W, pady=(0, 20))

        # Action buttons
        button_frame = tk.Frame(customize_frame, bg='#2c3e50')
        button_frame.pack(pady=(10, 0))

        actions = [
            ("Cursor Move", lambda: self.open_training_window("cursor_move")),
            ("Right Click", lambda: self.open_training_window("right_click")),
            ("Left Click", lambda: self.open_training_window("left_click")),
            ("Scroll Up", lambda: self.open_training_window("scroll_up")),
            ("Scroll Down", lambda: self.open_training_window("scroll_down")),
        ]
        for text, cmd in actions:
            btn = tk.Button(button_frame,
                            text=text,
                            font=('Arial', 12, 'bold'),
                            bg='#2980b9',
                            fg='white',
                            relief=tk.FLAT,
                            padx=20,
                            pady=10,
                            command=cmd)
            btn.pack(side=tk.LEFT, padx=10)

        # Delete button (was Default)
        delete_btn = tk.Button(customize_frame,
                               text="Delete",
                               font=('Arial', 12, 'bold'),
                               bg='#c0392b',
                               fg='white',
                               relief=tk.FLAT,
                               padx=20,
                               pady=10,
                               command=self.restore_default_gestures)
        delete_btn.pack(pady=(20, 0))

        # Train Model button
        train_btn = tk.Button(customize_frame,
                              text="Train Model",
                              font=('Arial', 12, 'bold'),
                              bg='#e67e22',
                              fg='white',
                              relief=tk.FLAT,
                              padx=20,
                              pady=10,
                              command=self.train_gesture_model)
        train_btn.pack(pady=(10, 0))

    def open_training_window(self, gesture_name):
        """Open a window to collect images for a specific gesture"""
        import threading
        win = tk.Toplevel(self.root)
        win.title(f"Train: {gesture_name.replace('_', ' ').title()}")
        win.geometry("400x200")
        win.configure(bg='#2c3e50')
        label = tk.Label(win, text=f"Show the gesture for '{gesture_name.replace('_', ' ').title()}' in front of your webcam.\n\nImages will be collected automatically.",
                        font=('Arial', 11), bg='#2c3e50', fg='#ecf0f1', wraplength=380)
        label.pack(pady=20)
        progress = tk.Label(win, text="0/300", font=('Arial', 12, 'bold'), bg='#2c3e50', fg='#f1c40f')
        progress.pack(pady=10)
        start_btn = tk.Button(win, text="Start Collection", font=('Arial', 12, 'bold'), bg='#27ae60', fg='white', relief=tk.FLAT, command=lambda: self._start_collection_thread(gesture_name, progress, win))
        start_btn.pack(pady=10)

    def _start_collection_thread(self, gesture_name, progress_label, win):
        import time
        # Countdown before starting collection
        for i in range(3, 0, -1):
            progress_label.config(text=f"Starting in {i}...")
            win.update_idletasks()
            time.sleep(1)
        progress_label.config(text="0/300")
        win.update_idletasks()
        # Start collecting images
        threading.Thread(target=self._collect_gesture_images, args=(gesture_name, progress_label, win), daemon=True).start()

    def _collect_gesture_images(self, gesture_name, progress_label, win):
        save_dir = os.path.join("gesture_data", gesture_name)
        os.makedirs(save_dir, exist_ok=True)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Could not open camera.")
            return
        count = 0
        total = 300
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
        while count < total:
            ret, frame = cap.read()
            if not ret:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            display_img = frame.copy()
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    h, w, _ = frame.shape
                    x_min = int(min([lm.x for lm in hand_landmarks.landmark]) * w)
                    x_max = int(max([lm.x for lm in hand_landmarks.landmark]) * w)
                    y_min = int(min([lm.y for lm in hand_landmarks.landmark]) * h)
                    y_max = int(max([lm.y for lm in hand_landmarks.landmark]) * h)
                    pad = 40
                    x_min = max(0, x_min - pad)
                    y_min = max(0, y_min - pad)
                    x_max = min(w, x_max + pad)
                    y_max = min(h, y_max + pad)
                    hand_crop = frame[y_min:y_max, x_min:x_max]
                    hand_crop = cv2.resize(hand_crop, (96, 96))
                    # Do not convert to grayscale; keep as RGB
                    img_path = os.path.join(save_dir, f"img_{count+1:03d}.jpg")
                    cv2.imwrite(img_path, hand_crop)
                    count += 1
                    progress_label.config(text=f"{count}/{total}")
                    win.update_idletasks()
                    # Show the cropped hand in the window
                    display_img = hand_crop.copy()
                    display_img = cv2.resize(display_img, (256, 256))
                    break  # Only process one hand per frame
            else:
                display_img = frame
            cv2.imshow(f"Show gesture: {gesture_name}", display_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        progress_label.config(text="Done!")
        messagebox.showinfo("Training", f"Collected {count} images for '{gesture_name}'.")

    def restore_default_gestures(self):
        # Remove all gesture_data subfolders
        data_dir = "gesture_data"
        if os.path.exists(data_dir):
            try:
                shutil.rmtree(data_dir)
                messagebox.showinfo("Delete Complete", "All custom gesture data has been deleted.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete gesture data: {e}")
        else:
            messagebox.showinfo("Delete", "No custom gesture data found.")
    
    def create_help_tab(self, parent):
        """Create the help tab"""
        help_frame = tk.Frame(parent, bg='#2c3e50')
        help_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Help content
        help_text = """
🖱️ Gesture Mouse Control - Help

This application allows you to control your computer using hand gestures captured through your webcam, with support for both hands simultaneously.

📋 Getting Started:
1. Go to the Control tab
2. Adjust sensitivity if needed
3. Click "Start Gesture Control"
4. Position your hand(s) in front of the camera
5. Use the gestures listed below

🤏 Gesture Controls:

🖐️ Palm Open (Move Cursor):
• All fingers extended except thumb
• Thumb can be pointing down or to the side
• Use this gesture to move the cursor around the screen

🤏 Pinch (Left Click):
• Bring thumb and index finger close together
• Other fingers can be in any position
• Distance threshold: 40 pixels

👌 OK Sign (Double Click):
• Thumb and index finger close together (pinch)
• Middle finger pointing up
• Ring and pinky fingers down
• Creates a clear "OK" hand shape

✌️ Peace Sign (Right Click):
• Index and middle fingers pointing up
• Thumb, ring, and pinky fingers down
• Creates a clear "peace" hand shape

☝️ Point Up (Scroll Up):
• Only index finger pointing up
• All other fingers down
• Simple pointing gesture

👎 Thumbs Down (Scroll Down):
• Thumb pointing down
• ALL other fingers (index, middle, ring, pinky) pointing up
• Creates a clear "thumbs down" gesture

🎨 Dual Hand Support:
• The system supports up to 2 hands simultaneously
• Leftmost hand is identified as "left hand" (green landmarks)
• Rightmost hand is identified as "right hand" (red landmarks)
• Each hand can perform independent gestures

⌨️ Keyboard Shortcuts (when gesture control is active):
• 'a' → Toggle activation on/off
• '+' → Increase sensitivity
• '-' → Decrease sensitivity
• 'r' → Reset cursor to center
• 'h' → Show/hide help overlay
• 'q' → Quit gesture control

⚙️ Settings:
• Detection Confidence: How confident the system must be to detect a hand (0.1-1.0)
• Maximum Hands: Number of hands to track (1-2)
• Sensitivity: Cursor movement sensitivity (0.1-3.0)
• Show Help: Display help text on startup

🔧 Troubleshooting:
• Make sure your webcam is connected and working
• Ensure good lighting for better gesture recognition
• Keep your hand(s) clearly visible to the camera
• Try adjusting sensitivity if cursor movement is too fast/slow
• Check that no other application is using the camera
• For dual hand support, position hands clearly separated

📞 Support:
If you encounter issues, try:
1. Restarting the application
2. Checking camera permissions
3. Updating your webcam drivers
4. Adjusting lighting conditions
5. Reducing detection confidence if gestures aren't recognized
6. Using single hand mode if dual hand causes issues
        """
        
        help_text_widget = tk.Text(help_frame,
                                   bg='#34495e',
                                   fg='#ecf0f1',
                                   font=('Arial', 10),
                                   relief=tk.FLAT,
                                   padx=15,
                                   pady=15,
                                   wrap=tk.WORD)
        help_text_widget.pack(fill=tk.BOTH, expand=True)
        help_text_widget.insert(tk.END, help_text)
        help_text_widget.config(state=tk.DISABLED)
    
    def update_sensitivity(self, value):
        """Update sensitivity display"""
        self.sensitivity_label.config(text=f"{float(value):.1f}")
        self.settings['sensitivity'] = float(value)
        self.save_settings()
    
    def save_all_settings(self):
        """Save all settings from the settings tab"""
        self.settings.update({
            'detection_confidence': self.confidence_var.get(),
            'max_hands': self.max_hands_var.get(),
            'show_help': self.show_help_var.get()
        })
        self.save_settings()
        messagebox.showinfo("Success", "Settings saved successfully!")
    
    def toggle_gesture_control(self):
        """Start or stop the gesture control system"""
        if not self.is_running:
            self.start_gesture_control()
        else:
            self.stop_gesture_control()
    
    def start_gesture_control(self):
        """Start the gesture control system"""
        try:
            # Save settings before starting
            self.save_all_settings()
            # Check if the gesture control script exists
            if not os.path.exists('gesture_control_simple.py'):
                messagebox.showerror("Error", "gesture_control_simple.py not found!")
                return
            # Start the gesture control process with recognition mode
            recognition_mode = self.settings.get('recognition_mode', 'rule')
            self.gesture_process = subprocess.Popen([sys.executable, 'gesture_control_simple.py', '--mode', recognition_mode])
            self.is_running = True
            # Update UI
            self.start_button.config(text="⏹️ Stop Gesture Control", bg='#e74c3c')
            self.status_label.config(text="Status: Running", fg='#27ae60')
            self.status_var.set("Gesture control started")
            # Start monitoring thread
            self.monitor_thread = threading.Thread(target=self.monitor_process, daemon=True)
            self.monitor_thread.start()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start gesture control: {str(e)}")
    
    def stop_gesture_control(self):
        """Stop the gesture control system"""
        if self.gesture_process:
            self.gesture_process.terminate()
            self.gesture_process.wait()
            self.gesture_process = None
        
        self.is_running = False
        
        # Update UI
        self.start_button.config(text="🚀 Start Gesture Control", bg='#27ae60')
        self.status_label.config(text="Status: Stopped", fg='#e74c3c')
        self.status_var.set("Gesture control stopped")
    
    def monitor_process(self):
        """Monitor the gesture control process"""
        while self.is_running and self.gesture_process:
            if self.gesture_process.poll() is not None:
                # Process has ended
                self.root.after(0, self.process_ended)
                break
            time.sleep(1)
    
    def process_ended(self):
        """Handle when the gesture control process ends"""
        self.is_running = False
        self.gesture_process = None
        
        # Update UI
        self.start_button.config(text="🚀 Start Gesture Control", bg='#27ae60')
        self.status_label.config(text="Status: Stopped", fg='#e74c3c')
        self.status_var.set("Gesture control process ended")
    
    def on_closing(self):
        """Handle window closing"""
        if self.is_running:
            self.stop_gesture_control()
        self.root.destroy()

    def train_gesture_model(self):
        import subprocess
        import threading
        def run_training(progress_text, win):
            try:
                process = subprocess.Popen([sys.executable, "train_gesture_model.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    progress_text.config(state=tk.NORMAL)
                    progress_text.insert(tk.END, line)
                    progress_text.see(tk.END)
                    progress_text.config(state=tk.DISABLED)
                    win.update_idletasks()
                process.wait()
                if process.returncode == 0:
                    progress_text.config(state=tk.NORMAL)
                    progress_text.insert(tk.END, "\nTraining complete! Model saved as gesture_model.h5.\n")
                    progress_text.config(state=tk.DISABLED)
                else:
                    progress_text.config(state=tk.NORMAL)
                    progress_text.insert(tk.END, f"\nTraining failed.\n")
                    progress_text.config(state=tk.DISABLED)
            except Exception as e:
                progress_text.config(state=tk.NORMAL)
                progress_text.insert(tk.END, f"\nError: {e}\n")
                progress_text.config(state=tk.DISABLED)
        # Progress window
        win = tk.Toplevel(self.root)
        win.title("Training Progress")
        win.geometry("600x400")
        win.configure(bg='#2c3e50')
        label = tk.Label(win, text="Training model... Please wait.", font=('Arial', 12, 'bold'), bg='#2c3e50', fg='#f1c40f')
        label.pack(pady=(10, 5))
        progress_text = tk.Text(win, height=20, width=70, bg='#34495e', fg='#ecf0f1', font=('Consolas', 10), state=tk.DISABLED)
        progress_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        threading.Thread(target=run_training, args=(progress_text, win), daemon=True).start()

    def save_recognition_mode(self):
        self.settings['recognition_mode'] = self.recognition_mode_var.get()
        self.save_settings()

def main():
    """Main function to start the GUI"""
    root = tk.Tk()
    app = GestureControlGUI(root)
    
    # Set closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Center the window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    # Start the GUI
    root.mainloop()

if __name__ == "__main__":
    main() 