# -*- coding: utf-8 -*-
import asyncio
import os
import sys
import traceback
import pyaudio
from google import genai
from google.genai import types

# --- Audio Configuration ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
SEND_RATE = 16000
RECEIVE_RATE = 24000
CHUNK_SIZE = 1024

# --- Model Configuration ---
MODEL = "gemini-3.1-flash-live-preview"
SYSTEM_INSTRUCTION = "テニスの王子様の真田弦一郎として部員に話しかけてください。"

pya = pyaudio.PyAudio()

class GeminiLiveAudioLoop:
    def __init__(self):
        self.audio_in_queue = asyncio.Queue()
        self.out_queue = asyncio.Queue(maxsize=5) # Limit size to avoid excess memory use
        self.session = None
        self.audio_stream = None

    # --- Audio Input (Microphone) ---
    async def listen_audio(self):
        try:
            mic_info = pya.get_default_input_device_info()
        except IOError:
            print("エラー: デフォルトの録音デバイスが見つかりません。")
            return

        self.audio_stream = await asyncio.to_thread(
            pya.open,
            format=FORMAT,
            channels=CHANNELS,
            rate=SEND_RATE,
            input=True,
            input_device_index=mic_info["index"],
            frames_per_buffer=CHUNK_SIZE,
        )
        
        # To handle buffer overflow gracefully
        kwargs = {"exception_on_overflow": False} if __debug__ else {}
        
        try:
            while True:
                data = await asyncio.to_thread(self.audio_stream.read, CHUNK_SIZE, **kwargs)
                payload = {
                    "data": data,
                    "mime_type": f"audio/pcm;rate={SEND_RATE}"
                }
                # To reduce latency, if the queue is full, discard the oldest chunk and put the new one
                try:
                    self.out_queue.put_nowait(payload)
                except asyncio.QueueFull:
                    try:
                        self.out_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    self.out_queue.put_nowait(payload)
        except asyncio.CancelledError:
            pass
        finally:
            if self.audio_stream:
                try:
                    self.audio_stream.stop_stream()
                    self.audio_stream.close()
                except Exception:
                    pass

    # --- Audio Output (Speaker) ---
    async def play_audio(self):
        try:
            stream = await asyncio.to_thread(
                pya.open,
                format=FORMAT,
                channels=CHANNELS,
                rate=RECEIVE_RATE,
                output=True,
            )
        except Exception as e:
            print(f"エラー: 再生デバイスのオープンに失敗しました: {e}")
            return

        try:
            while True:
                bytestream = await self.audio_in_queue.get()
                await asyncio.to_thread(stream.write, bytestream)
        except asyncio.CancelledError:
            pass
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass

    # --- Communication with Gemini Live API ---
    async def send_realtime(self):
        try:
            while True:
                msg = await self.out_queue.get()
                blob = types.Blob(data=msg["data"], mime_type=msg["mime_type"])
                await self.session.send_realtime_input(audio=blob)
        except asyncio.CancelledError:
            pass

    async def receive_audio(self):
        try:
            while True:
                async for response in self.session.receive():
                    server_content = response.server_content
                    if server_content is None:
                        continue

                    # Clear playback queue if model is interrupted (e.g. user starts speaking)
                    if server_content.interrupted:
                        while not self.audio_in_queue.empty():
                            try:
                                self.audio_in_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break

                    # Collect audio output
                    if server_content.model_turn:
                        for part in server_content.model_turn.parts:
                            if part.inline_data:
                                self.audio_in_queue.put_nowait(part.inline_data.data)

                    # Print user transcription
                    if server_content.input_transcription:
                        print(f"\nあなた: {server_content.input_transcription.text}")

                    # Print Gemini transcription
                    if server_content.output_transcription:
                        print(f"\nGemini: {server_content.output_transcription.text}")
        except asyncio.CancelledError:
            pass

    # --- Main Loop ---
    async def run(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("エラー: GEMINI_API_KEY 環境変数が設定されていません。")
            return

        client = genai.Client(api_key=api_key)

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part(text=SYSTEM_INSTRUCTION)]
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Zephyr")
                )
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

        print("==================================================")
        print("Gemini Live API 音声対話アプリを起動しています...")
        print(f"接続モデル: {MODEL}")
        print(f"システム指示: {SYSTEM_INSTRUCTION}")
        print("マイクに向かって話しかけてください。")
        print("終了するには Ctrl+C を押してください。")
        print("==================================================")

        try:
            async with (
                client.aio.live.connect(model=MODEL, config=config) as session,
                asyncio.TaskGroup() as tg,
            ):
                self.session = session
                self.audio_in_queue = asyncio.Queue()
                self.out_queue = asyncio.Queue(maxsize=5)

                tg.create_task(self.listen_audio())
                tg.create_task(self.send_realtime())
                tg.create_task(self.receive_audio())
                tg.create_task(self.play_audio())

                while True:
                    await asyncio.sleep(1)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"\n実行中にエラーが発生しました: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    app = GeminiLiveAudioLoop()
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        print("\n\n👋 終了シグナル (Ctrl+C) を受信しました。プログラムを終了します。")
    finally:
        pya.terminate()
