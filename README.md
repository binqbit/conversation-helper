# Conversation Helper

Conversation Helper captures short voice snippets, transcribes them with OpenAI, and instantly translates the result into two different languages so each participant can follow the dialogue in real time.

## Features
- Always-on listener that automatically captures segments longer than ~1 second.
- Automatic transcription powered by OpenAI Whisper/GPT-4o models.
- Customisable language pair: configure your language and your partner's language.
- Background transcription/translation to keep the microphone ready for the next sentence.
- Clean terminal output with detected language plus color-coded translations (participant A in green, B in yellow).

## Installation
```bash
pip install -r requirements.txt
```

## Configuration
1. Create a `.env` file in the project root.
2. Add your OpenAI API key:
   ```
   OPENAI_API_KEY=<your_api_key>
   ```
3. (Optional) Override the default models:
   - `OPENAI_TRANSCRIPTION_MODEL` - defaults to `gpt-4o-mini-transcribe`.
   - `OPENAI_TRANSLATION_MODEL` - defaults to `gpt-4o-mini`.

## Usage
Run the helper directly:
```bash
python -m src.main --language-a Ukraine --language-b English
```

Or keep using the provided launcher:
```bash
conversation-helper --language-a Ukraine --language-b English
```

Speak naturally; once the listener hears about one second of speech it captures the segment, detects the spoken language, and prints:
- The original transcription tagged with the detected language.
- Translations for the other participant's language(s).

Exit at any time with `Ctrl+C`.
