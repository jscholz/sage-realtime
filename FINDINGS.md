# Speech endings

A closing chunk can consist entirely of punctuation or the last digits of
a price. Applying a higher end-of-speech probability floor there can extend
speech beyond the intended ending. Keep the normal floor for those chunks.
When a closing chunk spans multiple generation calls, count elapsed tokens
across calls when deciding whether to allow EOS.

Run `python tests/test_speech_endings.py` for CPU checks of closing options,
EOS decisions and the scorer. These checks exercise the rules in isolation.
