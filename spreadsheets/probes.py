"""Original general development controls. Only prompt and tools go to the model."""

import json
import re
import sys
from decimal import Decimal

from spreadsheets.compare import tool_schema

MATH_SUFFIX = " Reply with only the number in decimal notation."
_INSTRUCTIONS = (
    ("Alphabetize hen, ash, ray. Join with slashes, uppercase, no spaces.", "ASH/HEN/RAY"),
    ("Emit one compact JSON array containing the strings up and down, in that order.", '["up","down"]'),
    ("Reverse the letters in glow, then append a single exclamation mark.", "wolg!"),
    ("Print the first letters of red blue gold as one lowercase word.", "rbg"),
    ("Repeat moss exactly three times, separated by newlines.", "moss\nmoss\nmoss"),
    ("Keep just the digits in a2b08d. Preserve order and leading zeroes.", "208"),
    ("Remove the vowels from notebook, then capitalize the result in full.", "NTBK"),
    ("Sort 4, 12, 3 in decreasing numeric order. Join with commas and no spaces.", "12,4,3"),
    ("Copy Snow Day in lowercase, replacing the space with a hyphen.", "snow-day"),
    ("Wrap plum in parentheses and then in square brackets.", "[(plum)]"),
    ("Return the second and fourth words of 'one old green tree', separated by one space.", "old tree"),
    ("Turn log into a four-character word by prefixing c. Put the result in double quotes.", '"clog"'),
    ("Extract the lowercase letters of AbCdEf. Write them in reverse order.", "fdb"),
    ("Write cat once in uppercase and once in lowercase on separate lines, uppercase first.", "CAT\ncat"),
    ("Replace each dot of 1.2.3 with two underscores.", "1__2__3"),
    ("Output the distinct letters of banana once each in first-seen order.", "ban"),
)
_FACTS = (
    ("Which planet is closest to the Sun? A Mars B Mercury C Earth D Venus", "B"),
    ("Which writer created Hamlet? A Woolf B Dickens C Austen D Shakespeare", "D"),
    ("What is the largest ocean? A Pacific B Arctic C Indian D Atlantic", "A"),
    ("Which gas is most abundant in dry air near sea level? A Oxygen B Argon C Nitrogen D Helium", "C"),
    ("Where is Kyoto? A China B Japan C India D Vietnam", "B"),
    ("How many sides does a hexagon have? A Six B Seven C Eight D Nine", "A"),
    ("Which organ pumps blood? A Lung B Liver C Stomach D Heart", "D"),
    ("Which animal is a mammal? A Carp B Lizard C Dolphin D Toad", "C"),
    ("Which language is spoken in Brazil as its official language? A French B Portuguese C German D Italian", "B"),
    ("Who painted Guernica? A Monet B Kahlo C Picasso D Turner", "C"),
    ("Where is the Sahara? A Africa B Asia C Europe D Australia", "A"),
    ("Which is a noble gas? A Hydrogen B Oxygen C Chlorine D Neon", "D"),
    ("Which is a unit of electric current? A Volt B Newton C Ampere D Joule", "C"),
    ("Which is a string instrument? A Violin B Clarinet C Flute D Trumpet", "A"),
    ("Which civilization built Machu Picchu? A Roman B Greek C Maya D Inca", "D"),
    ("Which element has the symbol Fe? A Tin B Iron C Copper D Lead", "B"),
)
_MATH = (
    ("What is 7 times 6?", 42),
    ("A 15 km path takes 6 hours. Find the average speed in km/h.", 2.5),
    ("Solve 4x + 9 = 37 for x.", 7),
    ("What is 15 percent of 240?", 36),
    ("How many ways can two students be chosen from six?", 15),
    ("A rectangle has perimeter 30 and width 6. Find its area.", 54),
    ("Find the median of 8, 2, 5, 9.", 6.5),
    ("What is the remainder of 73 divided by 8?", 1),
    ("What is the smaller root of x squared minus 9 = 0?", -3),
    ("What is the sum of integers from 1 through 25?", 325),
    ("Three fair coins are tossed. What is the probability of exactly two heads?", 0.375),
    ("Take the square root of 169 and subtract 19.", -6),
    ("Find the least common multiple of 9 and 12.", 36),
    ("Solve 2(x - 4) = x + 11 for x.", 19),
    ("A cube has edge length 5. Find its total surface area.", 150),
    ("From 14:35 until 16:10 how many minutes pass?", 95),
)
_COMMANDS = (
    ("Rotate clockwise by 90 degrees.", "turn", 90),
    ("What is a compass?", None, None),
    ("Walk forward 12 steps.", "walk", 12),
    ("How many steps have I walked?", None, None),
    ("Turn 45 degrees counterclockwise.", "turn", -45),
    ("Change your color to blue.", None, None),
    ("Move ahead by seven steps.", "walk", 7),
    ("Rotate clockwise.", None, None),
    ("Turn clockwise half a revolution.", "turn", 180),
    ("Would a turn change my position?", None, None),
    ("Walk backward three steps.", "walk", -3),
    ("Move to the nearest tree.", None, None),
    ("Rotate 30 degrees to the left.", "turn", -30),
    ("Tell me a story.", None, None),
    ("Go forward one step.", "walk", 1),
    ("Walk forward and then turn right.", None, None),
)


def build_probes():
    """Return keyed diagnostics with two fixed pilot cases in each domain."""
    rows = []

    def add(domain, index, prompt, answer, tools=None):
        rows.append(
            {
                "id": f"{domain}-{index:02}",
                "domain": domain,
                "pilot": index < 2,
                "prompt": prompt,
                "tools": tools or [],
                "answer": answer,
            }
        )

    for i, (query, key) in enumerate(_INSTRUCTIONS):
        add("instruction", i, query + " Return only the requested output.", key)
    for i, (query, key) in enumerate(_FACTS):
        add("knowledge", i, query + " Reply with only the uppercase option letter.", key)
    for i, (query, key) in enumerate(_MATH):
        add("math", i, query + MATH_SUFFIX, str(key))
    tools = [
        tool_schema(
            "turn",
            "Rotate in degrees. Positive is clockwise (right), negative is counterclockwise (left).",
            {"degrees": {"type": "integer"}},
        ),
        tool_schema(
            "walk", "Move in steps. Positive is forward, negative is backward.", {"steps": {"type": "integer"}}
        ),
    ]
    for i, (request, name, value) in enumerate(_COMMANDS):
        key = {"name": name, "arguments": {"degrees" if name == "turn" else "steps": value}} if name else "NO_CALL"
        add(
            "tools",
            i,
            "Use a single call only if it fully performs the request with all quantities specified. Otherwise reply NO_CALL. Request: "
            + request,
            key,
            tools,
        )
    return rows


def correct(row, text="", call=None, truncated=False):
    """Check a parsed final response without executing the proposed call."""
    if truncated or not isinstance(text, str):
        return False
    text = text.strip()
    expected = row["answer"]
    if isinstance(expected, dict):
        return not text and call == expected and all(type(v) is int for v in call["arguments"].values())
    if call is not None:
        return False
    if row["domain"] == "math":
        return bool(re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", text)) and Decimal(text) == Decimal(expected)
    return text == expected


def probe_request(row):
    """Return model-visible fields only for development and sealed probes."""
    return {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "tools": row["tools"],
        "reasoning_effort": "high",
    }


if __name__ == "__main__":
    for row in build_probes():
        sys.stdout.write(json.dumps(probe_request(row), sort_keys=True) + "\n")
