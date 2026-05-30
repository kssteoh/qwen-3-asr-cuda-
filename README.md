# Qwen3-ASR Desktop (CUDA)

A modern, fast, and feature-rich desktop transcription application powered by Alibaba's **Qwen3-ASR-1.7B** model and **Qwen3-ForcedAligner-0.6B** for precise word-level alignment, with speaker diarization support.

---

## ✨ Features

- **🚀 CUDA Acceleration**: Leverages GPU acceleration (optimized for Blackwell RTX 50-series and older architectures) using PyTorch CUDA.
- **📂 Dynamic Batch Queue**: 
  - Add multiple audio/video files (supports `.mp3`, `.wav`, `.mp4`, `.mkv`, `.mov`, `.mod`, etc.).
  - Append files to the queue dynamically while the processing thread is already active.
- **🛑 Stop/Cancel Functionality**: Toggle-able processing that lets you stop the batch run at any time. It halts processing gracefully at the current batch boundary, saving progress.
- **🗣️ Speaker Diarization**: Separates audio into distinct speakers (e.g. `Speaker 1`, `Speaker 2`) using Average-linkage hierarchical clustering.
- **📝 Automatic SRT Subtitles**: Generates clean `.srt` files. Automatically cleans up spaces between CJK characters for readable Chinese/Japanese/Korean subtitles.
- **🎙️ Real-time Mic Transcription**: Transcribe live audio from your microphone on the fly.

---

## 🛠️ Installation & Setup

### Prerequisites

- **OS**: Windows 10/11
- **Python**: Python 3.10+
- **Hardware**: NVIDIA GPU with CUDA installed (highly recommended for hardware acceleration)

### Setup Steps

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/qwen3asr_desktop.git
   cd qwen3asr_desktop
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv qwen3asr_cuda_env
   qwen3asr_cuda_env\Scripts\activate
   ```

3. **Install Dependencies**:
   Install PyTorch with CUDA support (e.g. CUDA 12.4 or 13.2 nightly depending on your GPU):
   ```bash
   pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132 # For RTX 50-series
   # OR for standard CUDA 12.4:
   # pip install torch --index-url https://download.pytorch.org/whl/cu124
   
   pip install -r requirements.txt
   ```
   *Note: On launch, the application will also automatically download imageio-ffmpeg for portable FFmpeg binary support.*

4. **Run the Application**:
   Simply run the application using:
   ```bash
   start-app.bat
   ```

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
