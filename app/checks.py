"""Plain code checks on the bullets Gemini writes.

Gemini is told not to make things up, but we do not just trust it.
These checks are simple and cannot catch everything, so a person still reviews.
"""

import re

# Lets us treat "three" and "3" as the same number.
NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "hundred": "100", "thousand": "1000",
    "million": "1000000",
}


def number_facts(resume: dict) -> dict[str, str]:
    """Give each fact an ID by its position: F1, F2, F3, ..."""
    return {f"F{i}": fact for i, fact in enumerate(resume["facts"], start=1)}


def find_numbers(text: str) -> set[str]:
    """Find numbers like 3, 1,000, $50, 20%, 10k, and three."""
    text = text.lower()
    # Keep symbols like % and k, because "20%" and "20" mean different things.
    digits = re.findall(r"[$€£]?\d+(?:[.,]\d+)*[a-z%+]*", text)
    words = [NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text) if w in NUMBER_WORDS]
    return {number.replace(",", "") for number in digits + words}


def names_skill(text: str, skill: str) -> bool:
    """Whole-word match, so "Java" does not match "JavaScript"."""
    # \b does not work for names like C++ or C#, so check the neighbors instead.
    pattern = rf"(?<!\w){re.escape(skill.strip())}(?![\w+#])"
    return bool(skill.strip()) and bool(re.search(pattern, text, re.IGNORECASE))


def find_problem(bullet: str, fact: str, missing_skills: list[str]) -> str | None:
    """Return why a bullet fails, or None if it passes."""
    made_up = find_numbers(bullet) - find_numbers(fact)
    if made_up:
        return f"number not in the fact: {', '.join(sorted(made_up))}"
    for skill in missing_skills:
        if names_skill(bullet, skill):
            return f"names a missing skill: {skill}"
    return None
