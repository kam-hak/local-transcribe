"""Local speech models and their published error rates.

Percent of words wrong on the FLEURS test set (of characters for ja, km, ko, lo, my, th, yue and zh), for the
Q8_0 builds, copied from docs/models/ in transcribe.cpp v0.4.1. FLEURS is read speech, so expect more
errors in conversation.
"""

PARAKEET_EN = "parakeet-unified-en-0.6b-Q8_0.gguf"
PARAKEET_V3 = "parakeet-tdt-0.6b-v3-Q8_0.gguf"
WHISPER = "whisper-large-v3-turbo-Q8_0.gguf"

# fmt: off
PUBLISHED_ERROR: dict[str, dict[str, float]] = {
    PARAKEET_EN: {
        "en": 3.99,
    },
    PARAKEET_V3: {
        "bg": 12.81, "cs": 12.31, "da": 18.64, "de": 5.24, "el": 35.33, "en": 4.83, "es": 3.65, "et": 17.96,
        "fi": 13.3, "fr": 5.3, "hr": 12.59, "hu": 16.06, "it": 3.02, "lt": 22.2, "lv": 23.77, "mt": 20.63,
        "nl": 7.66, "pl": 7.37, "pt": 4.96, "ro": 12.62, "ru": 6.54, "sk": 10.19, "sl": 24.3, "sv": 15.25,
        "uk": 6.84,
    },
    WHISPER: {
        "af": 36.06, "am": 146.29, "ar": 15.48, "as": 101.22, "az": 23.15, "be": 50.65, "bg": 13.58, "bn": 67.53,
        "bs": 14.77, "ca": 5.42, "cs": 11.81, "cy": 36.42, "da": 13.6, "de": 4.54, "el": 13.26, "en": 4.38,
        "es": 3.12, "et": 18.44, "fa": 30.56, "fi": 8.29, "fil": 12.08, "fr": 5.51, "gl": 12.76, "gu": 78.95,
        "ha": 97.24, "he": 29.71, "hi": 18.85, "hr": 12.54, "hu": 15.07, "hy": 45.62, "id": 7.2, "is": 21.39,
        "it": 2.77, "ja": 4.82, "jv": 53.8, "ka": 109.21, "kk": 21.27, "km": 95.2, "kn": 32.57, "ko": 5.24,
        "lb": 87.21, "ln": 75.39, "lo": 115.41, "lt": 25.11, "lv": 19.53, "mi": 48.91, "mk": 17.85, "ml": 98.75,
        "mn": 101.49, "mr": 36.12, "ms": 8.64, "mt": 70.92, "my": 121.67, "no": 9.1, "ne": 43.15, "nl": 5.98,
        "oc": 70.94, "pa": 99.53, "pl": 5.81, "ps": 91.81, "pt": 4.17, "ro": 10.9, "ru": 5.93, "sd": 122.1,
        "sk": 10.21, "sl": 20.56, "sn": 110.94, "so": 101.29, "sr": 32.36, "sv": 8.72, "sw": 33.96, "ta": 27.41,
        "te": 63.03, "tg": 106.06, "th": 13.15, "tr": 6.97, "uk": 7.31, "ur": 23.19, "uz": 102.52, "vi": 9.48,
        "yo": 99.38, "yue": 34.62, "zh": 8.5,
    },
}
# fmt: on
