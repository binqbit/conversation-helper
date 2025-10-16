import argparse
import io
import queue

import dotenv
from colorama import Fore, Style, init as colorama_init

from utils.speech import ContinuousSpeechListener, SpeechSegment
from utils.translator import translate_text
from utils.whisper import transcribe_audio

dotenv.load_dotenv()
colorama_init(autoreset=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live conversation helper that transcribes speech and translates it for two participants."
    )
    parser.add_argument(
        "--language-a",
        default="Ukraine",
        help="Language for participant A (default: Ukraine).",
    )
    parser.add_argument(
        "--language-b",
        default="English",
        help="Language for participant B (default: English).",
    )
    parser.add_argument(
        "--input-language",
        dest="input_language",
        default=None,
        help="Optional language hint (ISO-639 code or name) for the transcription model.",
    )
    return parser.parse_args()


def show_intro(language_a: str, language_b: str, colors: dict[str, str]) -> None:
    color_a = colors.get(language_a, "")
    color_b = colors.get(language_b, "")
    reset = Style.RESET_ALL if color_a or color_b else ""
    print("Conversation Helper is listening.")
    print(
        "Translations will be shown for: "
        f"{color_a}{language_a}{reset} and {color_b}{language_b}{reset}."
    )
    print("Speak normally; segments longer than one second are captured automatically.")
    print()


def language_matches(detected: str, target: str) -> bool:
    detected_norm = detected.casefold()
    target_norm = target.casefold()
    if detected_norm == target_norm:
        return True
    if len(detected_norm) == 2 and target_norm.startswith(detected_norm):
        return True
    if len(target_norm) == 2 and detected_norm.startswith(target_norm):
        return True
    return False


def main() -> None:
    args = parse_args()
    languages = [args.language_a, args.language_b]
    language_colors: dict[str, str] = {
        args.language_a: Fore.CYAN,
        args.language_b: Fore.GREEN,
    }
    show_intro(args.language_a, args.language_b, language_colors)

    segment_queue: "queue.Queue[SpeechSegment]" = queue.Queue()
    listener = ContinuousSpeechListener(segment_queue)
    listener.start()
    print("Listening for speech... (Ctrl+C to exit)")
    print()

    try:
        while True:
            try:
                segment = segment_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            audio_buffer = io.BytesIO(segment.audio_bytes)
            audio_buffer.name = f"segment_{segment.sequence_id}.wav"

            try:
                transcript_text, detected_language = transcribe_audio(audio_buffer, language=args.input_language)
            except Exception as exc:  # noqa: BLE001
                print(f"[Segment {segment.sequence_id}] Transcription failed: {exc}")
                continue

            transcript_text = transcript_text.strip()
            if not transcript_text:
                print(f"[Segment {segment.sequence_id}] No speech detected.")
                continue

            detected_display = (detected_language or "Unknown").title()
            print(f"[Segment {segment.sequence_id}] Duration: {segment.duration_seconds:.1f}s")
            print(f"  Original ({detected_display}): {transcript_text}")

            target_languages = [
                language
                for language in languages
                if not (detected_language and language_matches(detected_language, language))
            ]
            if not target_languages:
                target_languages = languages[:]

            for language in target_languages:
                color = language_colors.get(language, "")
                reset = Style.RESET_ALL if color else ""
                try:
                    translation = translate_text(transcript_text, language)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [{language}] Translation error: {color}{exc}{reset}")
                    continue
                print(f"  -> {language}: {color}{translation}{reset}")

            print()
    except KeyboardInterrupt:
        print("\nStopping Conversation Helper...")
    finally:
        listener.stop()
        print("Goodbye.")


if __name__ == "__main__":
    main()
