"""Find the numbers in a text, so an answer can be compared with the document.

"7,500", "7500.00" and "seven thousand five hundred" are the same number.
"""

import re

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDS = {word: n for n, word in enumerate(ONES)} | {
    word: 10 * n for n, word in enumerate(TENS, start=2)}
SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lac": 100_000,
          "million": 1_000_000, "crore": 10_000_000, "billion": 1_000_000_000}

DATE = re.compile(r"\d+(?:[./-]\d+){2,}")  # 01.04.2026 is three numbers
TOKEN = re.compile(
    rf"(?P<digits>\d+(?:,\d+)*(?:\.\d+)?)"
    rf"|\b(?P<word>{'|'.join(WORDS)})\b"
    rf"|(?:\b|(?<=\d))(?P<scale>{'|'.join(SCALES)})s?\b", re.IGNORECASE)
JOIN = re.compile(r"[\s-]*(?:and\s+)?", re.IGNORECASE)


def numbers(text: str) -> set[float]:
    text = DATE.sub(lambda m: re.sub(r"[./-]", " ; ", m[0]), text)
    found: set[float] = set()
    total = part = 0.0
    last, end = "", 0  # kind of the previous token of this number, and where it ended

    def finish() -> None:
        # The word "one" is usually not a number ("one of the managers").
        if last and not (last == "one" and total + part == 1):
            found.add(round(total + part, 6))

    for match in TOKEN.finditer(text):
        kind = match.lastgroup
        value = (float(match["digits"].replace(",", "")) if kind == "digits" else
                 WORDS[match["word"].lower()] if kind == "word" else
                 SCALES[match["scale"].lower()])
        joined = bool(last) and JOIN.fullmatch(text[end:match.start()]) is not None
        if kind == "scale":
            if not joined:
                finish()
                total = part = 0.0
                last = ""
                continue  # "thousands of people"
            if value == 100:
                part *= 100
            else:
                total, part = total + part * value, 0.0
        elif joined and kind == "word" and (
                last == "scale" or last == "tens" and 0 < value < 10):
            part += value
        else:
            finish()
            total, part = 0.0, value
        last = ("scale" if kind == "scale" else "digits" if kind == "digits" else
                "tens" if value >= 20 else "one" if value == 1 else "word")
        end = match.end()
    finish()
    return found


def written(value: float) -> str:
    return f"{value:,.6f}".rstrip("0").rstrip(".")
