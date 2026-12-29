"""Run the 10-question evaluation for the policy chatbot.

The first run deliberately forces a wrong 21-day answer for question 1.
That proves the checker catches a wrong fact instead of trusting the
chatbot. The second run uses the real chatbot for all 10 questions.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from chatbot import answer_question


QUESTIONS_FILE = Path(__file__).parent / "tests" / "questions.json"
FORCED_WRONG_ANSWER = "You get 21 days of paid leave per year."


NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def normalize(text: str) -> str:
    """Normalize wording so correct paraphrases pass the fact checks.

    This ignores case, commas, markdown, special spaces, punctuation,
    number words such as "six", and time forms such as "10 a.m.".
    """
    text = text.lower().replace("₹", " rs ")
    text = re.sub(r"\ba\.m\.?\b", "am", text)
    text = re.sub(r"\bp\.m\.?\b", "pm", text)
    text = text.replace(",", "").replace("*", "").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Convert compound numbers first, such as "twenty one" to "21".
    def compound_number(match: re.Match) -> str:
        tens = int(NUMBER_WORDS[match.group(1)])
        ones = int(NUMBER_WORDS[match.group(2)])
        return str(tens + ones)

    text = re.sub(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety) "
        r"(one|two|three|four|five|six|seven|eight|nine)\b",
        compound_number,
        text,
    )
    for word, digit in NUMBER_WORDS.items():
        text = re.sub(rf"\b{word}\b", digit, text)

    # Accept forms such as "10am", "10 am", and "10 00 am".
    text = re.sub(r"\b(\d{1,2})\s*00\s*(am|pm)\b", r"\1 \2", text)
    text = re.sub(r"\b(\d{1,2})(am|pm)\b", r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def fact_present(answer: str, fact: str) -> bool:
    """Check a fact or any alternative separated by a vertical bar.

    This accepts both "6 days" and "6 sick days" for the expected fact
    "6 days", while still rejecting a different number. Alternatives
    accept correct short answers, such as "No" for unused leave.
    """
    normalized_answer = normalize(answer)

    for alternative in fact.split("|"):
        normalized_fact = normalize(alternative)
        if re.search(rf"\b{re.escape(normalized_fact)}\b", normalized_answer):
            return True

        match = re.fullmatch(r"(\d+) ([a-z]+)", normalized_fact)
        if match:
            number, unit = match.groups()
            pattern = rf"\b{number}\s+(?:[a-z]+\s+)?{unit}\b"
            if re.search(pattern, normalized_answer):
                return True

    return False


def check_answer(answer: str, expected: list[str], forbidden: list[str]) -> dict:
    """Check that every expected fact appears and no forbidden fact appears."""
    missing = [fact for fact in expected if not fact_present(answer, fact)]
    found_forbidden = [fact for fact in forbidden if fact_present(answer, fact)]
    return {
        "passed": not missing and not found_forbidden,
        "missing": missing,
        "found_forbidden": found_forbidden,
    }


def run_tests(use_llm: bool, force_wrong_first: bool) -> tuple[int, list[dict]]:
    """Run all questions, print PASS or FAIL, and return score and results."""
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    score = 0
    results = []

    for index, item in enumerate(questions, start=1):
        if force_wrong_first and index == 1:
            answer = FORCED_WRONG_ANSWER
        else:
            answer = answer_question(item["question"], use_llm=use_llm)["answer"]

        result = check_answer(answer, item["expected"], item["forbidden"])
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        score += int(result["passed"])

        print(f"{index}. {status}: {item['question']}")
        print(f"   Answer: {answer.replace(chr(10), ' | ')}")
        if result["missing"]:
            print(f"   Missing expected fact: {', '.join(result['missing'])}")
        if result["found_forbidden"]:
            print(
                "   Forbidden fact found: "
                f"{', '.join(result['found_forbidden'])}"
            )

    print(f"Score: {score}/{len(questions)}")
    return score, results

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the policy chatbot.")
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use the LLM when GROQ_API_KEY is set. Default is fallback mode.",
    )
    args = parser.parse_args()

    print("Planted wrong-answer run: question 1 is forced to say 21 days.")
    planted_score, planted_results = run_tests(
        use_llm=args.use_llm,
        force_wrong_first=True,
    )

    print("\nReal chatbot run: all 10 answers come from the chatbot.")
    real_score, real_results = run_tests(
        use_llm=args.use_llm,
        force_wrong_first=False,
    )

    planted_failure_caught = (
        not planted_results[0]["passed"]
        and "12 days" in planted_results[0]["missing"]
        and "21 days" in planted_results[0]["found_forbidden"]
        and real_results[0]["passed"]
    )
    print(
        "\nPlanted failure caught: "
        f"{'yes' if planted_failure_caught else 'no'}"
    )

    if not planted_failure_caught or real_score != 10:
        raise SystemExit(1)


if __name__ == "__main__":
    main()