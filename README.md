# 🎙️ Meeting Transcriber with Speaker Diarization

This project provides an easy way to **transcribe meetings** with **speaker diarization** (who spoke when) using [![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/), [OpenAI Whisper](https://github.com/openai/whisper) and [pyannote.audio](https://github.com/pyannote/pyannote-audio).

The script will:

- Convert audio files into text
- Identify and label different speakers
- Save the transcript into a `.txt` file

---

## 🚀 Features

- 🎧 Automatic transcription with **Whisper**
- 🧑‍🤝‍🧑 Speaker diarization with **pyannote.audio**
- 📂 Supports `.wav`, `.mp3`, `.m4a`
- ⚡ Model caching for faster future runs
- 📝 Saves transcript as `meeting_transcript.txt`

---

## 📦 Installation

Clone this repository and install dependencies:

```bash
git clone https://github.com/your-username/meeting-transcriber.git
cd meeting-transcriber
```

Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate   # on Linux/Mac
venv\Scripts\activate      # on Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🔑 Hugging Face Token

The diarization model requires authentication.

1. Go to [Hugging Face settings → Access Tokens](https://huggingface.co/settings/tokens)
2. Create a **Read** token
3. Accept model conditions for [pyannote/segmentation](https://huggingface.co/pyannote/segmentation)
4. Run once in your terminal:

```bash
huggingface-cli login
```

---

## ▶️ Usage

Place your audio file (e.g., `meeting_31_aug.m4a`) in the project folder. Then run:

```bash
python transcribe_meeting.py meeting_31_aug.m4a
```

✅ Output will be saved as `meeting_transcript.txt`

---

## ⚡ Example Output

```
[Speaker 1] Good afternoon everyone.
[Speaker 2] Thanks for joining, let’s start with updates.
[Speaker 1] Sure, I’ll go first.
```

---

## 🛠 Requirements

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/download.html) installed and available in PATH

---

## 📂 Project Structure

```
meeting-transcriber/
│── transcribe_meeting.py
│── requirements.txt
│── README.md
│── meeting_transcript.txt   # output file
```

---

🛠 Troubleshooting

❌ ffmpeg not found → Install ffmpeg
and ensure it’s in your PATH.

❌ 401 Unauthorized → Make sure you logged in with huggingface-cli login and accepted model terms.

❌ Slow transcription → Use smaller Whisper models (base, small) for speed vs. accuracy.

---

## 📜 License

MIT License. Feel free to use and modify.
