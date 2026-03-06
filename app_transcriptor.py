import os
import subprocess
import tempfile
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import imageio_ffmpeg
from faster_whisper import WhisperModel


class AppTranscriptor(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Transcriptor MP4 a TXT")
        self.geometry("520x240")
        self.resizable(False, False)

        self.video_path: str | None = None
        self.transcript_text: str = ""
        self._working = False

        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)

        self.title_label = ctk.CTkLabel(
            self,
            text="Transcripción local con faster-whisper",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")

        self.select_button = ctk.CTkButton(
            self,
            text="Seleccionar Video MP4",
            command=self.select_video,
            height=36,
        )
        self.select_button.grid(row=1, column=0, padx=20, pady=8, sticky="ew")

        self.file_label = ctk.CTkLabel(
            self,
            text="Ningún archivo seleccionado",
            anchor="w",
            justify="left",
        )
        self.file_label.grid(row=2, column=0, padx=20, pady=4, sticky="ew")

        self.status_label = ctk.CTkLabel(
            self,
            text="Estado: Esperando archivo",
            anchor="w",
            justify="left",
            text_color="#b0b0b0",
        )
        self.status_label.grid(row=3, column=0, padx=20, pady=(6, 10), sticky="ew")

        self.save_button = ctk.CTkButton(
            self,
            text="Guardar Transcripción como TXT",
            command=self.save_transcription,
            state="disabled",
            height=36,
        )
        self.save_button.grid(row=4, column=0, padx=20, pady=8, sticky="ew")

    def select_video(self) -> None:
        if self._working:
            return

        selected = filedialog.askopenfilename(
            title="Seleccionar video MP4",
            filetypes=[("Video MP4", "*.mp4")],
        )
        if not selected:
            return

        self.video_path = selected
        self.transcript_text = ""
        self.file_label.configure(text=f"Archivo: {Path(selected).name}")
        self.status_label.configure(text="Estado: Procesando...", text_color="#f6c177")
        self.save_button.configure(state="disabled")

        self._working = True
        self.select_button.configure(state="disabled")

        worker = threading.Thread(target=self._process_transcription, daemon=True)
        worker.start()

    def _process_transcription(self) -> None:
        temp_wav_path: str | None = None
        try:
            if not self.video_path:
                raise ValueError("No hay video seleccionado.")

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_dir = str(Path(ffmpeg_exe).parent)

            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path:
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path

            os.environ["FFMPEG_BINARY"] = ffmpeg_exe
            os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_exe

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
                temp_wav_path = temp_wav.name

            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                self.video_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-loglevel",
                "error",
                temp_wav_path,
            ]

            subprocess.run(cmd, check=True)

            model = WhisperModel("small", compute_type="int8")
            segments, _ = model.transcribe(
                temp_wav_path,
                language="es",
                vad_filter=True,
            )

            full_text = "\n".join(segment.text.strip() for segment in segments if segment.text.strip())

            if not full_text:
                raise RuntimeError("No se pudo obtener texto de audio.")

            self.transcript_text = full_text
            self.after(0, self._on_success)

        except Exception as exc:  # noqa: BLE001
            self.after(0, lambda: self._on_error(str(exc)))

        finally:
            if temp_wav_path and Path(temp_wav_path).exists():
                try:
                    Path(temp_wav_path).unlink(missing_ok=True)
                except OSError:
                    pass

    def _on_success(self) -> None:
        self._working = False
        self.select_button.configure(state="normal")
        self.save_button.configure(state="normal")
        self.status_label.configure(text="Estado: Listo", text_color="#9ece6a")

    def _on_error(self, error_text: str) -> None:
        self._working = False
        self.select_button.configure(state="normal")
        self.save_button.configure(state="disabled")
        self.status_label.configure(text="Estado: Error", text_color="#f7768e")
        messagebox.showerror("Error de transcripción", error_text)

    def save_transcription(self) -> None:
        if not self.transcript_text:
            return

        file_path = filedialog.asksaveasfilename(
            title="Guardar transcripción",
            defaultextension=".txt",
            filetypes=[("Archivo de texto", "*.txt")],
            initialfile="transcripcion.txt",
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.transcript_text)
            self.status_label.configure(text="Estado: TXT guardado", text_color="#9ece6a")
        except OSError as exc:
            self.status_label.configure(text="Estado: Error", text_color="#f7768e")
            messagebox.showerror("Error al guardar", str(exc))


if __name__ == "__main__":
    app = AppTranscriptor()
    app.mainloop()
