"""Keyed, non-financial MMLU-Pro question selection."""

import re
from string import ascii_uppercase

SUBJECTS = ("biology", "chemistry", "computer science", "engineering", "history", "math", "philosophy", "physics")
_TOPIC = re.compile(
    r"\b(?:spreadsheet\w*|excel|workbooks?|sheets?|financial|financ(?:e|ing)|mortgage\w*|"
    r"loans?|bonds?|stocks?|invest\w*|interest rates?|annuities|annuity|banks?|dividends?|"
    r"portfolio\w*|equities|equity|cash flows?|debt|accounting|securities|inflation)\b",
    re.I,
)


def candidate(record):
    """Use only the original question and choices. Check both answer encodings."""
    item = str(record["question_id"])
    subject = record["category"]
    if subject not in SUBJECTS:
        return item, None, "subject"
    question, options = record["question"].strip(), [v.strip() for v in record["options"]]
    if not question or not 2 <= len(options) <= 10 or not all(options) or len(set(options)) != len(options):
        return item, None, "options"
    if _TOPIC.search(" ".join([question, *options])):
        return item, None, "topic"
    index = record["answer_index"]
    if type(index) is not int or not 0 <= index < len(options) or record["answer"] != ascii_uppercase[index]:
        return item, None, "answer"
    choices = "\n".join(f"{ascii_uppercase[i]}. {value}" for i, value in enumerate(options))
    return (
        item,
        {
            "domain": "knowledge",
            "stratum": subject,
            "prompt": f"{question}\n{choices}\nReply with only the uppercase option letter.",
            "tools": [],
            "answer": record["answer"],
        },
        None,
    )


def candidates(path):
    from pyarrow import parquet  # noqa: PLC0415

    table = parquet.read_table(
        path, columns=["question_id", "category", "question", "options", "answer", "answer_index"]
    )
    for record in table.to_pylist():
        yield candidate(record)
