
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import sounddevice as sd
import librosa
import matplotlib.pyplot as plt
import os
import threading

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation

# ==========================================
# SONORA - MATHEMATICS OF SOUND
# ==========================================

SAMPLE_RATE = 22050
BUFFER_SIZE = 8192
BLOCK_SIZE = 1024

audio_buffer = np.zeros(BUFFER_SIZE)
buffer_lock = threading.Lock()

stream = None
animation = None

# ==========================================
# WINDOW
# ==========================================

root = tk.Tk()
root.title("SONORA | Audio Analysis Studio")
root.geometry("1150x850")
root.configure(bg="#10131c")

title = tk.Label(
    root,
    text="SONORA",
    font=("Arial", 28, "bold"),
    fg="#65d9ff",
    bg="#10131c"
)
title.pack(pady=(15, 0))

subtitle = tk.Label(
    root,
    text="THE MATHEMATICS OF SOUND",
    font=("Arial", 10),
    fg="#a6b1c8",
    bg="#10131c"
)
subtitle.pack(pady=(0, 15))

# ==========================================
# GRAPH AREA
# ==========================================

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

fig.patch.set_facecolor("#10131c")

for ax in (ax1, ax2):
    ax.set_facecolor("#181e2b")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("#65d9ff")

    for spine in ax.spines.values():
        spine.set_color("#47536b")

    ax.grid(alpha=0.15)

ax1.set_title("SOUND WAVE | AMPLITUDE vs TIME")
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Amplitude")

ax2.set_title("FREQUENCY SPECTRUM | FFT")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Magnitude (dB)")
ax2.set_xlim(0, 5000)
ax2.set_ylim(-100, 0)

wave_line, = ax1.plot([], [], color="#65d9ff", lw=1)
spectrum_line, = ax2.plot([], [], color="#ff72b6", lw=1)

fig.tight_layout(pad=2)

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(
    fill=tk.BOTH,
    expand=True,
    padx=20,
    pady=10
)

# ==========================================
# INFORMATION PANEL
# ==========================================

info = tk.Label(
    root,
    text="Choose an audio file or start microphone mode",
    font=("Arial", 12),
    fg="white",
    bg="#10131c"
)
info.pack(pady=8)

# ==========================================
# MUSICAL NOTE IDENTIFICATION
# ==========================================

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


def identify_note(frequency):

    if frequency <= 0:
        return "Unknown"

    midi = round(69 + 12 * np.log2(frequency / 440))

    return NOTES[midi % 12] + str((midi // 12) - 1)


# ==========================================
# AUDIO ANALYSIS USING FFT
# ==========================================

def analyse_audio(samples, sr):

    samples = np.asarray(samples, dtype=float)

    if len(samples) < 2:
        return 0, 0, np.array([]), np.array([])

    # Root Mean Square amplitude
    rms = np.sqrt(np.mean(samples ** 2))

    # Check for silence
    if rms < 0.0001:
        return rms, 0, np.array([]), np.array([])

    # Select analysis section
    n_fft = min(8192, len(samples))

    # Use the centre of the audio section
    start = max(0, (len(samples) - n_fft) // 2)
    segment = samples[start:start + n_fft]

    # Apply Hann window
    window = np.hanning(n_fft)

    # Fast Fourier Transform
    transformed = np.fft.rfft(segment * window)

    magnitude = 2 * np.abs(transformed) / np.sum(window)

    frequencies = np.fft.rfftfreq(n_fft, 1 / sr)

    # Convert magnitude to decibels
    db = 20 * np.log10(np.maximum(magnitude, 1e-5))

    # Find dominant frequency
    valid = np.where(
        (frequencies >= 20) &
        (frequencies <= 5000)
    )[0]

    if len(valid) == 0:
        return rms, 0, frequencies, db

    peak_index = valid[np.argmax(magnitude[valid])]
    peak = frequencies[peak_index]

    return rms, peak, frequencies, db


# ==========================================
# DISPLAY AUDIO FILE
# ==========================================

def load_audio():

    stop_live()

    filepath = filedialog.askopenfilename(
        title="Select your audio",
        filetypes=[
            ("Audio files", "*.wav *.mp3 *.ogg *.flac *.m4a"),
            ("All files", "*.*")
        ]
    )

    if not filepath:
        return

    try:

        samples, sr = librosa.load(
            filepath,
            sr=SAMPLE_RATE,
            mono=True
        )

        if len(samples) == 0:
            raise ValueError("The audio file is empty.")

        duration = len(samples) / sr

        # Time axis
        time_axis = np.arange(len(samples)) / sr

        # Plot waveform
        wave_line.set_data(time_axis, samples)

        ax1.set_xlim(0, max(duration, 0.01))

        maximum = max(np.max(np.abs(samples)), 0.01)
        ax1.set_ylim(-maximum * 1.2, maximum * 1.2)

        # Analyse audio
        rms, peak, frequencies, db = analyse_audio(samples, sr)

        spectrum_line.set_data(frequencies, db)

        if peak > 0:
            note = identify_note(peak)
        else:
            note = "Unknown"

        ax2.set_xlim(0, 5000)
        ax2.set_ylim(-100, 0)

        filename = os.path.basename(filepath)

        info.config(
            text=(
                f"FILE: {filename} | "
                f"DURATION: {duration:.2f}s | "
                f"RMS: {rms:.4f} | "
                f"PEAK: {peak:.1f} Hz | "
                f"NOTE: {note}"
            )
        )

        canvas.draw_idle()

    except Exception as error:

        messagebox.showerror(
            "Audio Error",
            f"Could not load audio:\n\n{error}"
        )


# ==========================================
# LIVE MICROPHONE MODE
# ==========================================

def audio_callback(indata, frames, time, status):

    global audio_buffer

    if status:
        print(status)

    new_data = indata[:, 0].copy()

    with buffer_lock:

        if frames >= BUFFER_SIZE:
            audio_buffer[:] = new_data[-BUFFER_SIZE:]

        else:
            audio_buffer[:-frames] = audio_buffer[frames:]
            audio_buffer[-frames:] = new_data


def update_live(frame):

    with buffer_lock:
        samples = audio_buffer.copy()

    time_axis = np.arange(BUFFER_SIZE) / SAMPLE_RATE

    # Update waveform
    wave_line.set_data(time_axis, samples)

    ax1.set_xlim(0, BUFFER_SIZE / SAMPLE_RATE)
    ax1.set_ylim(-1, 1)

    # Analyse microphone signal
    rms, peak, frequencies, db = analyse_audio(
        samples,
        SAMPLE_RATE
    )

    spectrum_line.set_data(frequencies, db)

    note = identify_note(peak)

    info.config(
        text=(
            f"LIVE MICROPHONE | "
            f"RMS: {rms:.4f} | "
            f"FREQUENCY: {peak:.1f} Hz | "
            f"NOTE: {note}"
        )
    )

    return wave_line, spectrum_line


def start_live():

    global stream, animation, audio_buffer

    stop_live()

    with buffer_lock:
        audio_buffer[:] = 0

    try:

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            callback=audio_callback
        )

        stream.start()

        animation = FuncAnimation(
            fig,
            update_live,
            interval=50,
            blit=False,
            cache_frame_data=False
        )

        info.config(text="LIVE MODE | Listening...")

    except Exception as error:

        stop_live()

        messagebox.showerror(
            "Microphone Error",
            f"Could not start microphone:\n\n{error}"
        )


# ==========================================
# STOP MICROPHONE
# ==========================================

def stop_live():

    global stream, animation

    if animation is not None:
        animation.event_source.stop()
        animation = None

    if stream is not None:

        try:
            stream.stop()
            stream.close()

        except Exception as error:
            print("Stream closing error:", error)

        stream = None


# ==========================================
# CLOSE APPLICATION
# ==========================================

def close_app():

    stop_live()
    plt.close(fig)
    root.destroy()


# ==========================================
# BUTTONS
# ==========================================

button_frame = tk.Frame(root, bg="#10131c")
button_frame.pack(pady=15)


def make_button(text, command, color):

    return tk.Button(
        button_frame,
        text=text,
        command=command,
        font=("Arial", 11, "bold"),
        bg=color,
        fg="#10131c",
        activebackground="#ffffff",
        relief="flat",
        padx=22,
        pady=12,
        cursor="hand2"
    )


make_button(
    "UPLOAD AUDIO",
    load_audio,
    "#65d9ff"
).pack(side=tk.LEFT, padx=8)

make_button(
    "LIVE MICROPHONE",
    start_live,
    "#ff72b6"
).pack(side=tk.LEFT, padx=8)

make_button(
    "STOP LIVE",
    stop_live,
    "#a6b1c8"
).pack(side=tk.LEFT, padx=8)


# ==========================================
# START APPLICATION
# ==========================================

root.protocol("WM_DELETE_WINDOW", close_app)

root.mainloop()
