import os
import threading
import queue
import wave
import time
from pathlib import Path

import customtkinter as ctk
import numpy as np
import librosa
import sounddevice as sd
from tkinter import filedialog, messagebox

import ffmpeg
import imageio_ffmpeg
from engine import QwenASREngine

def load_media_file(filepath, sr=16000):
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        out, _ = (
            ffmpeg.input(filepath)
            .output('-', format='f32le', acodec='pcm_f32le', ac=1, ar=sr)
            .run(cmd=ffmpeg_exe, capture_stdout=True, capture_stderr=True)
        )
        audio = np.frombuffer(out, np.float32)
        return audio, sr
    except Exception as e:
        # Fallback to librosa if ffmpeg fails or is not installed globally
        print(f"ffmpeg fallback triggered because: {e}")
        return librosa.load(filepath, sr=sr, mono=True)

# Basic settings for GUI
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Qwen3-ASR Desktop (CUDA)")
        self.geometry("900x700")

        # Engine setup
        self.engine = QwenASREngine()
        
        # Audio recording properties
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.recorded_frames = []
        self.mic_stream = None
        self.sample_rate = 16000
        
        self.file_queue = []
        self.is_processing = False
        self.stop_requested = False
        self.output_dir = None
        
        # Load models synchronously before showing the GUI
        print("Loading Qwen3-ASR models into VRAM. Please wait...")
        try:
            self.engine.load_models()
        except Exception as e:
            print(f"Error loading models: {e}")
            
        self.setup_ui()
        self.update_status("Ready (CUDA)", color="green")
        self.log_message("Engine initialized and ready.")

    def setup_ui(self):
        # Top panel for Status
        self.status_frame = ctk.CTkFrame(self)
        self.status_frame.pack(fill="x", padx=10, pady=10)
        
        self.status_label = ctk.CTkLabel(self.status_frame, text="Status: Ready (CUDA)", text_color="green", font=("Arial", 16, "bold"))
        self.status_label.pack(side="left", padx=10, pady=10)
        
        # Global Settings panel
        self.settings_frame = ctk.CTkFrame(self)
        self.settings_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(self.settings_frame, text="Language:").pack(side="left", padx=5, pady=5)
        self.lang_var = ctk.StringVar(value="Auto")
        self.lang_combo = ctk.CTkComboBox(self.settings_frame, values=["Auto", "Chinese", "English", "Japanese", "Korean", "French", "Spanish"], variable=self.lang_var, width=120)
        self.lang_combo.pack(side="left", padx=5, pady=5)
        
        self.diarize_var = ctk.BooleanVar(value=True)
        self.diarize_checkbox = ctk.CTkCheckBox(self.settings_frame, text="Enable Speaker Diarization", variable=self.diarize_var)
        self.diarize_checkbox.pack(side="left", padx=15, pady=5)
        
        ctk.CTkLabel(self.settings_frame, text="Speakers:").pack(side="left", padx=5, pady=5)
        self.speakers_var = ctk.StringVar(value="Auto")
        self.speakers_combo = ctk.CTkComboBox(self.settings_frame, values=["Auto", "2", "3", "4", "5"], variable=self.speakers_var, width=80)
        self.speakers_combo.pack(side="left", padx=5, pady=5)
        
        # Main Tabs
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.tab_file = self.tabview.add("File to Subtitles")
        self.tab_live = self.tabview.add("Real-time Mic")
        
        self.setup_file_tab()
        self.setup_live_tab()
        
        # Log Panel
        self.log_textbox = ctk.CTkTextbox(self, height=150)
        self.log_textbox.pack(fill="x", padx=10, pady=(0, 10))

    def setup_file_tab(self):
        btn_frame = ctk.CTkFrame(self.tab_file)
        btn_frame.pack(fill="x", pady=5)
        
        self.browse_btn = ctk.CTkButton(btn_frame, text="Add Files...", command=self.browse_file, width=120)
        self.browse_btn.pack(side="left", padx=5)
        
        self.clear_btn = ctk.CTkButton(btn_frame, text="Clear Queue", command=self.clear_queue, fg_color="#555555", hover_color="#777777", width=100)
        self.clear_btn.pack(side="left", padx=5)
        
        self.process_btn = ctk.CTkButton(btn_frame, text="Start Batch Processing", command=self.start_file_transcription, fg_color="green", hover_color="darkgreen", width=150)
        self.process_btn.pack(side="left", padx=5)
        
        self.progress_bar = ctk.CTkProgressBar(btn_frame)
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=10)
        self.progress_bar.set(0)
        
        self.progress_label = ctk.CTkLabel(btn_frame, text="0%")
        self.progress_label.pack(side="left", padx=5)
        
        # Output directory selection
        out_frame = ctk.CTkFrame(self.tab_file)
        out_frame.pack(fill="x", padx=10, pady=5)
        
        self.out_dir_btn = ctk.CTkButton(out_frame, text="Select Output Folder...", command=self.browse_output_dir, width=150)
        self.out_dir_btn.pack(side="left")
        
        self.out_dir_label = ctk.CTkLabel(out_frame, text="Default: Same as input file", text_color="gray")
        self.out_dir_label.pack(side="left", padx=10)
        
        self.file_queue_textbox = ctk.CTkTextbox(self.tab_file, height=100)
        self.file_queue_textbox.pack(fill="x", padx=10, pady=5)
        self.file_queue_textbox.insert("1.0", "No files selected.")
        self.file_queue_textbox.configure(state="disabled")
        
        ctk.CTkLabel(self.tab_file, text="Prompt (Optional):").pack(anchor="w", padx=10, pady=(5, 0))
        self.file_prompt = ctk.CTkTextbox(self.tab_file, height=60)
        self.file_prompt.pack(fill="x", padx=10, pady=5)
        
        self.result_textbox = ctk.CTkTextbox(self.tab_file, state="disabled")
        self.result_textbox.pack(fill="both", expand=True, padx=10, pady=5)

    def setup_live_tab(self):
        ctrl_frame = ctk.CTkFrame(self.tab_live)
        ctrl_frame.pack(fill="x", pady=10)
        
        self.mic_btn = ctk.CTkButton(ctrl_frame, text="🎤 Start Recording", command=self.toggle_recording, fg_color="red", hover_color="darkred")
        self.mic_btn.pack(side="left", padx=10)
        
        self.live_status_label = ctk.CTkLabel(ctrl_frame, text="Stopped")
        self.live_status_label.pack(side="left", padx=20)
        
        self.live_result_textbox = ctk.CTkTextbox(self.tab_live, state="disabled")
        self.live_result_textbox.pack(fill="both", expand=True, padx=10, pady=10)

    def log_message(self, msg):
        if threading.current_thread() == threading.main_thread():
            self._log_message_gui(msg)
        else:
            self.after(0, self._log_message_gui, msg)

    def _log_message_gui(self, msg):
        self.log_textbox.insert("end", msg + "\n")
        self.log_textbox.see("end")
        self.update()

    def update_status(self, text, color="white"):
        if threading.current_thread() == threading.main_thread():
            self._update_status_gui(text, color)
        else:
            self.after(0, self._update_status_gui, text, color)

    def _update_status_gui(self, text, color):
        self.status_label.configure(text=f"Status: {text}", text_color=color)

    def load_models(self):
        try:
            self.engine.load_models(progress_cb=self.log_message)
            self.update_status("Ready (CUDA)", color="green")
        except Exception as e:
            self.log_message(f"Error loading models: {e}")
            self.update_status("Error loading models", color="red")

    def update_queue_display(self):
        if threading.current_thread() == threading.main_thread():
            self._update_queue_display_gui()
        else:
            self.after(0, self._update_queue_display_gui)

    def _update_queue_display_gui(self):
        self.file_queue_textbox.configure(state="normal")
        self.file_queue_textbox.delete("1.0", "end")
        if not self.file_queue:
            self.file_queue_textbox.insert("1.0", "No files selected.")
        else:
            for item in self.file_queue:
                status = item["status"]
                path = item["path"]
                prog = item.get("progress", 0)
                if status == "Pending":
                    status_str = "⏳ [Pending]"
                elif status == "Processing":
                    status_str = f"⚙️ [Processing {prog}%]"
                elif status == "Done":
                    status_str = "✅ [Done]"
                elif status == "Stopped":
                    status_str = "🛑 [Stopped]"
                elif status == "Failed":
                    status_str = "❌ [Failed]"
                else:
                    status_str = f"[{status}]"
                self.file_queue_textbox.insert("end", f"{status_str} {path}\n")
        self.file_queue_textbox.configure(state="disabled")

    def clear_queue(self):
        if self.is_processing:
            return
        self.file_queue = []
        self.update_queue_display()
        self.update_progress(0)

    def browse_file(self):
        filepaths = filedialog.askopenfilenames(filetypes=[("Media Files", "*.mp3 *.wav *.flac *.m4a *.mp4 *.mkv *.avi *.mov *.mod")])
        if filepaths:
            for fp in filepaths:
                if not any(item["path"] == fp for item in self.file_queue):
                    self.file_queue.append({"path": fp, "status": "Pending", "progress": 0})
            self.update_queue_display()

    def browse_output_dir(self):
        directory = filedialog.askdirectory(title="Select Output Folder")
        if directory:
            self.output_dir = directory
            self.out_dir_label.configure(text=directory, text_color=("black", "white"))

    def start_file_transcription(self):
        if self.is_processing:
            self.stop_requested = True
            self.engine.stop_requested = True
            self.process_btn.configure(state="disabled", text="Stopping...")
            return

        if self.is_recording:
            messagebox.showwarning("Warning", "Live mic recording is active. Please stop recording before starting batch processing.")
            return

        # Filter to see if we have pending files.
        pending_files = [item for item in self.file_queue if item["status"] == "Pending"]
        if not pending_files:
            # If no pending files but we have files, reset them all to Pending to allow re-running
            if self.file_queue:
                for item in self.file_queue:
                    item["status"] = "Pending"
                    item["progress"] = 0
                self.update_queue_display()
                pending_files = self.file_queue
            else:
                messagebox.showerror("Error", "Please add at least one file.")
                return
            
        if not self.engine.ready:
            messagebox.showwarning("Warning", "Models are still loading. Please wait.")
            return
            
        lang = None if self.lang_var.get() == "Auto" else self.lang_var.get()
        do_diarize = self.diarize_var.get()
        prompt = self.file_prompt.get("1.0", "end-1c").strip()
        if not prompt: prompt = None
        
        num_spk = None
        if self.speakers_var.get() != "Auto":
            num_spk = int(self.speakers_var.get())
            
        self.is_processing = True
        self.stop_requested = False
        self.engine.stop_requested = False
        
        self.process_btn.configure(text="Stop Processing", fg_color="red", hover_color="darkred")
        self.clear_btn.configure(state="disabled")
        
        threading.Thread(target=self.process_queue_thread, args=(lang, prompt, do_diarize, num_spk), daemon=True).start()

    def update_progress(self, pct):
        if threading.current_thread() == threading.main_thread():
            self._update_progress_gui(pct)
        else:
            self.after(0, self._update_progress_gui, pct)

    def _update_progress_gui(self, pct):
        self.progress_bar.set(pct / 100.0)
        self.progress_label.configure(text=f"{pct}%")
        self.update()

    def process_queue_thread(self, lang, prompt, do_diarize, num_spk):
        try:
            while True:
                # Find the first pending item
                next_item = None
                for item in self.file_queue:
                    if item["status"] == "Pending":
                        next_item = item
                        break

                if not next_item or self.stop_requested:
                    break

                next_item["status"] = "Processing"
                self.update_queue_display()

                filepath = next_item["path"]
                filename = Path(filepath).name
                self.update_status(f"Processing: {filename}", color="yellow")
                self.update_progress(0)

                self.log_message(f"--- Loading media: {filepath} ---")
                
                if self.stop_requested:
                    next_item["status"] = "Stopped"
                    break

                audio_data, sr = load_media_file(filepath, sr=16000)

                if self.stop_requested:
                    next_item["status"] = "Stopped"
                    break

                self.log_message("Running transcription & forced alignment...")

                def file_progress_cb(pct):
                    next_item["progress"] = pct
                    self.update_progress(pct)
                    self.update_queue_display()

                try:
                    segments = self.engine.transcribe(
                        audio_data, sr=sr, language=lang, prompt=prompt, 
                        do_diarize=do_diarize, num_speakers=num_spk,
                        progress_cb=file_progress_cb
                    )

                    if self.stop_requested:
                        next_item["status"] = "Stopped"
                        self.log_message(f"🛑 Processing stopped for: {filepath}")
                        break

                    self.log_message("Formatting SRT...")
                    srt_content = self.engine.format_srt(segments)

                    if self.stop_requested:
                        next_item["status"] = "Stopped"
                        self.log_message(f"🛑 Processing stopped for: {filepath}")
                        break

                    # Save SRT
                    if self.output_dir:
                        out_path = Path(self.output_dir) / (Path(filepath).stem + ".srt")
                    else:
                        out_path = Path(filepath).with_suffix(".srt")
                        
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(srt_content)
                        
                    self.log_message(f"✅ Subtitles saved to: {out_path}")
                    
                    # Show in textbox
                    self.result_textbox.configure(state="normal")
                    self.result_textbox.insert("end", f"\n=== {filename} ===\n{srt_content}")
                    self.result_textbox.see("end")
                    self.result_textbox.configure(state="disabled")
                    
                    next_item["status"] = "Done"
                    next_item["progress"] = 100
                    self.update_progress(100)
                    self.update_queue_display()

                except Exception as e:
                    if self.stop_requested or str(e) == "StopRequested":
                        next_item["status"] = "Stopped"
                        self.log_message(f"🛑 Processing stopped for: {filepath}")
                    else:
                        next_item["status"] = "Failed"
                        self.log_message(f"❌ Error processing {filepath}: {e}")
                    self.update_queue_display()
                    
                    if self.stop_requested or str(e) == "StopRequested":
                        break

            if self.stop_requested:
                self.log_message("Batch processing stopped by user.")
                # Mark any processing items as Stopped
                for item in self.file_queue:
                    if item["status"] == "Processing":
                        item["status"] = "Stopped"
            else:
                self.log_message("All pending files in queue processed successfully!")

        except Exception as e:
            self.log_message(f"Error in queue thread: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.is_processing = False
            self.stop_requested = False
            self.engine.stop_requested = False
            self.update_status("Ready (CUDA)", color="green")
            self.process_btn.configure(state="normal", text="Start Batch Processing", fg_color="green", hover_color="darkgreen")
            self.clear_btn.configure(state="normal")
            self.update_progress(0)
            self.update_queue_display()

    # --- Live Mic ---
    def toggle_recording(self):
        if not self.engine.ready:
            messagebox.showwarning("Warning", "Models are still loading.")
            return

        if self.is_processing:
            messagebox.showwarning("Warning", "Batch processing is active. Please stop batch processing before using live mic.")
            return

        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        self.is_recording = True
        self.recorded_frames = []
        self.mic_btn.configure(text="■ Stop Recording", fg_color="gray")
        self.live_status_label.configure(text="Recording...")
        self.log_message("Started live recording...")
        
        self.live_result_textbox.configure(state="normal")
        self.live_result_textbox.delete("1.0", "end")
        self.live_result_textbox.configure(state="disabled")

        def callback(indata, frames, time_info, status):
            if status:
                print(status)
            self.audio_queue.put(indata.copy())

        self.mic_stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype='float32', callback=callback)
        self.mic_stream.start()
        
        # Start a thread to process chunks
        threading.Thread(target=self.live_process_thread, daemon=True).start()

    def stop_recording(self):
        self.is_recording = False
        if self.mic_stream:
            self.mic_stream.stop()
            self.mic_stream.close()
        self.mic_btn.configure(text="🎤 Start Recording", fg_color="red")
        self.live_status_label.configure(text="Stopped")
        self.log_message("Stopped live recording.")

    def live_process_thread(self):
        while self.is_recording:
            # We aggregate audio for a few seconds before sending to transcribe
            chunk = []
            while not self.audio_queue.empty():
                chunk.append(self.audio_queue.get())
                
            if chunk:
                audio_np = np.concatenate(chunk, axis=0).flatten()
                self.recorded_frames.append(audio_np)
                
                # If we have gathered roughly 3 seconds of audio
                total_samples = sum(len(f) for f in self.recorded_frames)
                if total_samples > self.sample_rate * 3:
                    full_audio = np.concatenate(self.recorded_frames)
                    
                    lang = None if self.lang_var.get() == "Auto" else self.lang_var.get()
                    
                    try:
                        self.live_status_label.configure(text="Transcribing...")
                        # For live, we don't necessarily diarize since chunks are small, but we can.
                        # Diarization on short chunks is noisy.
                        segments = self.engine.transcribe(full_audio, sr=self.sample_rate, language=lang, do_diarize=False)
                        
                        txt = ""
                        for seg in segments:
                            txt += seg['text'] + " "
                            
                        self.live_result_textbox.configure(state="normal")
                        self.live_result_textbox.delete("1.0", "end")
                        self.live_result_textbox.insert("end", txt)
                        self.live_result_textbox.see("end")
                        self.live_result_textbox.configure(state="disabled")
                        self.live_status_label.configure(text="Recording...")
                        
                    except Exception as e:
                        print(f"Live transcribe error: {e}")
                        
            time.sleep(0.5)

if __name__ == "__main__":
    app = App()
    app.mainloop()
