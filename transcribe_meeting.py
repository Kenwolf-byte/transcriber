import os
import sys
import subprocess
import urllib.request
import whisper
import torch
from pyannote.audio import Pipeline

# -------- CONFIG --------
MODEL_SIZE = "medium"
MODEL_FILE = f"{MODEL_SIZE}.pt"
MODEL_URL = "https://link_to_medium_pt"
CACHE_DIR = os.path.expanduser("~/.cache/whisper")  # Whisper default cache for windows
OUTPUT_FILE = "meeting_transcript.txt"
AUDIO_FILE = "meeting_31_aug.m4a"
WAV_FILE = "converted_meeting.wav"
HF_TOKEN = "Your_token_here"  # your HuggingFace token
MIN_VRAM_GB = 4  # Require at least 4GB VRAM for GPU
# ------------------------

def check_and_download_model():
    """Check if Whisper model exists locally, if not download it."""
    model_path = os.path.join(CACHE_DIR, MODEL_FILE)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not os.path.exists(model_path):
        print(f"⚠️ Whisper model '{MODEL_FILE}' not found. Downloading...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print(f"✅ Model downloaded as {model_path}")
    else:
        print(f"✅ Found local model: {model_path}")

def check_and_install_ffmpeg():
    """Verify ffmpeg is installed, if not install it."""
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print("✅ FFmpeg is already installed.")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("⚠️ FFmpeg not found. Installing...")

        if sys.platform.startswith("win"):  # Windows
            import zipfile
            ffmpeg_url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
            ffmpeg_zip = "ffmpeg.zip"
            urllib.request.urlretrieve(ffmpeg_url, ffmpeg_zip)

            with zipfile.ZipFile(ffmpeg_zip, "r") as zip_ref:
                zip_ref.extractall("ffmpeg_temp")

            # Move binaries to system PATH
            extracted = [d for d in os.listdir("ffmpeg_temp") if os.path.isdir(os.path.join("ffmpeg_temp", d))][0]
            bin_path = os.path.join("ffmpeg_temp", extracted, "bin")
            os.environ["PATH"] += os.pathsep + os.path.abspath(bin_path)

            print(f"✅ FFmpeg installed and added to PATH: {bin_path}")

        elif sys.platform.startswith("linux"):
            subprocess.run(["sudo", "apt-get", "install", "-y", "ffmpeg"], check=True)
            print("✅ FFmpeg installed (Linux).")

        elif sys.platform == "darwin":
            subprocess.run(["brew", "install", "ffmpeg"], check=True)
            print("✅ FFmpeg installed (macOS).")

        else:
            print("❌ Unsupported OS. Please install FFmpeg manually.")
            sys.exit(1)

def has_sufficient_vram(min_gb=MIN_VRAM_GB):
    """Check if current GPU has enough VRAM."""
    if not torch.cuda.is_available():
        print("⚠️ No GPU detected, using CPU.")
        return False
    gpu_id = torch.cuda.current_device()
    vram_bytes = torch.cuda.get_device_properties(gpu_id).total_memory
    vram_gb = vram_bytes / (1024**3)
    print(f"✅ Detected GPU: {torch.cuda.get_device_name(gpu_id)} with {vram_gb:.1f} GB VRAM")
    return vram_gb >= min_gb

def convert_to_wav(input_file, output_file):
    """Convert input audio to WAV for diarization."""
    if not os.path.exists(output_file):
        print(f"🔄 Converting {input_file} -> {output_file} ...")
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", input_file,
                "-ar", "16000", "-ac", "1", output_file
            ], check=True)
            print("✅ Conversion successful.")
        except Exception as e:
            print(f"❌ Conversion failed: {e}")
            sys.exit(1)
    else:
        print(f"ℹ️ Using cached WAV file: {output_file}")

def main():
    # Step 0: Pre-checks
    check_and_download_model()
    check_and_install_ffmpeg()
    convert_to_wav(AUDIO_FILE, WAV_FILE)

    # Step 1: Load Whisper model
    device = "cuda:0" if has_sufficient_vram() else "cpu"
    print(f"📥 Loading Whisper model: {MODEL_SIZE}...")
    whisper_model = whisper.load_model(MODEL_SIZE).to(device)
    print(f"⚡ Using device: {device}")

    # Step 2: Transcribe with Whisper
    print("🔊 Transcribing audio...")
    whisper_result = whisper_model.transcribe(AUDIO_FILE, verbose=False)

    # Step 3: Speaker Diarization with pyannote
    print("🗣️ Performing speaker diarization...")
    diarization = None
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=HF_TOKEN)
        pipeline.to(torch.device(device))
        diarization = pipeline(WAV_FILE)
    except Exception as e:
        print(f"⚠️ Could not load diarization pipeline: {e}")

    # Step 4: Merge transcription + speaker info
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for segment in whisper_result["segments"]:
            start = segment["start"]
            end = segment["end"]
            text = segment["text"].strip()

            # Find matching speaker label
            speaker_label = "Unknown"
            if diarization is not None:
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    if turn.start <= start and turn.end >= end:
                        speaker_label = speaker
                        break

            f.write(f"[{start:.2f} - {end:.2f}] {speaker_label}: {text}\n")

    print(f"✅ Transcription with speakers complete! Saved as {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
