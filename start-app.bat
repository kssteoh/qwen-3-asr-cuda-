@echo off
echo Starting Qwen3-ASR Desktop (CUDA)...
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
call "..\qwen3asr_cuda_env\Scripts\activate.bat"
python app.py
pause
