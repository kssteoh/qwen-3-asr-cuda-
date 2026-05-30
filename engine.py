import os
import urllib.request
import threading
from pathlib import Path
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

# For diarization, we'll import the DiarizationEngine from diarize.py
from diarize import DiarizationEngine

DIAR_BASE_URL = "https://huggingface.co/altunenes/speaker-diarization-community-1-onnx/resolve/main"
DIAR_FILES = [
    "segmentation-community-1.onnx",
    "embedding_model.onnx"
]

class QwenASREngine:
    def __init__(self, model_id="Qwen/Qwen3-ASR-1.7B", aligner_id="Qwen/Qwen3-ForcedAligner-0.6B"):
        self.model_id = model_id
        self.aligner_id = aligner_id
        self.model = None
        self.diar_engine = None
        self.ready = False
        self.current_progress_cb = None
        
    def download_diarization_models(self, diar_dir: Path, progress_cb=None):
        diar_dir.mkdir(parents=True, exist_ok=True)
        for fname in DIAR_FILES:
            dest = diar_dir / fname
            if not dest.exists() or dest.stat().st_size < 1000:
                url = f"{DIAR_BASE_URL}/{fname}"
                if progress_cb:
                    progress_cb(f"Downloading {fname}...")
                urllib.request.urlretrieve(url, dest)
        if progress_cb:
            progress_cb("Diarization models downloaded.")

    def load_models(self, progress_cb=None):
        if progress_cb:
            progress_cb("Loading Qwen3-ASR models (this may take a moment and consume VRAM)...")
        
        # Determine device
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        
        # Load ASR model with Aligner
        self.model = Qwen3ASRModel.from_pretrained(
            self.model_id,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=2,  # Lowered from 8 to prevent OOM on 8GB VRAM and update progress faster
            max_new_tokens=512,
            forced_aligner=self.aligner_id,
            forced_aligner_kwargs=dict(
                dtype=dtype,
                device_map=device,
            )
        )
        
        if progress_cb:
            progress_cb("Loading Diarization models...")
            
        diar_dir = Path(__file__).parent / "ov_models" / "diarization"
        self.download_diarization_models(diar_dir, progress_cb)
        
        self.diar_engine = DiarizationEngine(diar_dir)
        
        # Monkey-patch the infer method to report progress
        original_infer = self.model._infer_asr_transformers
        
        def patched_infer(contexts, wavs, languages):
            outs = []
            texts = [self.model._build_text_prompt(context=c, force_language=fl) for c, fl in zip(contexts, languages)]
            batch_size = self.model.max_inference_batch_size
            if batch_size is None or batch_size < 0:
                batch_size = len(texts)
                
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            for i in range(0, len(texts), batch_size):
                if getattr(self, "stop_requested", False):
                    raise RuntimeError("StopRequested")
                sub_text = texts[i : i + batch_size]
                sub_wavs = wavs[i : i + batch_size]
                inputs = self.model.processor(text=sub_text, audio=sub_wavs, return_tensors="pt", padding=True)
                inputs = inputs.to(self.model.model.device).to(self.model.model.dtype)
                
                text_ids = self.model.model.generate(**inputs, max_new_tokens=self.model.max_new_tokens)
                
                decoded = self.model.processor.batch_decode(
                    text_ids.sequences[:, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                outs.extend(list(decoded))
                
                if self.current_progress_cb:
                    pct = min(100, int((i + batch_size) / len(texts) * 100))
                    self.current_progress_cb(pct)
                    
            return outs
            
        self.model._infer_asr_transformers = patched_infer
        
        self.ready = True
        if progress_cb:
            progress_cb("All models loaded successfully!")

    def transcribe(self, audio_data, sr=16000, language=None, prompt=None, do_diarize=False, num_speakers=None, progress_cb=None):
        """
        Transcribes the audio and optionally performs speaker diarization.
        audio_data: numpy array of audio samples
        sr: sample rate
        """
        if not self.ready:
            raise RuntimeError("Models not loaded yet.")

        self.current_progress_cb = progress_cb
        self.stop_requested = False

        # 1. Transcribe with timestamps
        results = self.model.transcribe(
            audio=(audio_data, sr),
            language=language,
            context=prompt if prompt else "",
            return_time_stamps=True
        )
        res = results[0]
        if getattr(self, "stop_requested", False):
            raise RuntimeError("StopRequested")
        
        words = getattr(res, "time_stamps", []) or []
        # 2. Diarization
        segments = []
        if do_diarize and self.diar_engine and self.diar_engine.ready:
            # Diarize requires 16kHz float32 audio
            if sr != 16000:
                import librosa
                audio_16k = librosa.resample(audio_data.astype(np.float32), orig_sr=sr, target_sr=16000)
            else:
                audio_16k = audio_data.astype(np.float32)
                
            speaker_segs = self.diar_engine.diarize(audio_16k, n_speakers=num_speakers)
            
            # Map words to speakers based on timestamps
            current_speaker = "Speaker 1"
            for w in words:
                word_mid = (w.start_time + w.end_time) / 2.0
                # find which segment it belongs to
                found_spk = current_speaker
                for t0, t1, spk in speaker_segs:
                    if t0 <= word_mid <= t1:
                        found_spk = spk
                        break
                current_speaker = found_spk
                segments.append({"text": w.text, "start": w.start_time, "end": w.end_time, "speaker": current_speaker})
        else:
            for w in words:
                segments.append({"text": w.text, "start": w.start_time, "end": w.end_time, "speaker": None})
        if getattr(self, "stop_requested", False):
            raise RuntimeError("StopRequested")
                
        # 3. Group by speaker/sentence
        # A simple heuristic: group words into sentences if pause > 0.5s or speaker changes
        grouped_segments = []
        if not segments:
            return grouped_segments
            
        current_group = {
            "speaker": segments[0]["speaker"],
            "start": segments[0]["start"],
            "end": segments[0]["end"],
            "text": segments[0]["text"]
        }
        
        for i in range(1, len(segments)):
            seg = segments[i]
            spk_changed = seg["speaker"] != current_group["speaker"]
            pause = seg["start"] - current_group["end"]
            
            if spk_changed or pause > 0.8:
                grouped_segments.append(current_group)
                current_group = {
                    "speaker": seg["speaker"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"]
                }
            else:
                current_group["end"] = seg["end"]
                
                t1 = current_group["text"]
                t2 = seg["text"]
                
                if t2.startswith(" "):
                    current_group["text"] += t2
                else:
                    # Only add space if both characters are non-CJK (Unicode < 0x2E80)
                    if t1 and (ord(t1[-1]) < 0x2E80 and ord(t2[0]) < 0x2E80):
                        current_group["text"] += " " + t2
                    else:
                        current_group["text"] += t2
                
        grouped_segments.append(current_group)
        return grouped_segments

    def _clean_cjk_spaces(self, text):
        """Remove spaces between CJK characters while preserving spaces around Latin text."""
        import re
        # Remove spaces between any two CJK characters
        text = re.sub(r'(?<=[一-鿿㐀-䶿぀-ゟ゠-ヿ]) (?=[一-鿿㐀-䶿぀-ゟ゠-ヿ＀-￯　-〿！-｠])', '', text)
        # Also remove spaces immediately before punctuation
        text = re.sub(r' +([，。！？、：；「」『』【】…—～·])', r'\1', text)
        return text.strip()

    def format_srt(self, grouped_segments):
        srt_text = ""
        for i, seg in enumerate(grouped_segments):
            def fmt_time(t):
                h = int(t // 3600)
                m = int((t % 3600) // 60)
                s = int(t % 60)
                ms = int((t % 1) * 1000)
                return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
            
            start_str = fmt_time(seg['start'])
            end_str = fmt_time(seg['end'])
            spk_prefix = f"{seg['speaker']}: " if seg['speaker'] else ""
            cleaned_text = self._clean_cjk_spaces(seg['text'])
            
            srt_text += f"{i+1}\n{start_str} --> {end_str}\n{spk_prefix}{cleaned_text}\n\n"
        return srt_text
