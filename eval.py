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


def normalize(text: str) -> str:
    """Make fact checks ignore case, commas, markdown, and special spaces."""
    text = text.lower().replace(",", "").replace("*", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fact_present(answer: str, fact: str) -> bool:
    """Check a fact, allowing one word between a number and its unit.

    This accepts both "6 days" and "6 sick days" for the expected fact
    "6 days", while still rejecting a different number.
    """
    normalized_answer = normalize(answer)
    normalized_fact = normalize(fact)
    if normalized_fact in normalized_answer:
        return True

    match = re.fullmatch(r"(\d+) ([a-z]+)", normalized_fact)
    if not match:
        return False

    number, unit = match.groups()
    pattern = rf"\b{number}\s+(?:[a-z]+\s+)?{unit}\b"
    return re.search(pattern, normalized_answer) is not None


def check_answer(answer: str, expected: list[str], forbidden: list[str]) -> dict:
    """Check that every expected fact appears and no forbidden fact appears."""
    missing = [fact for fact in expected if not fact_present(answer, fact)]
    found_forbidden = [fact for fact in forbidden if fact_present(answer, fact)]
    return {
        "passed": not missing and not found_forbidden,
        "missing": missing,
        "found_forbidden": found_forbidden,
    }


def run_tests(use_llm: bool, force_wrong_first: bool) -> int:
    """Run all questions, print PASS or FAIL for each, and return the score."""
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    score = 0

    for index, item in enumerate(questions, start=1):
        if force_wrong_first and index == 1:
            answer = FORCED_WRONG_ANSWER
        else:
            answer = answer_question(item["question"], use_llm=use_llm)["answer"]

        result = check_answer(answer, item["expected"], item["forbidden"])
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
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the policy chatbot.")
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use the LLM when GROQ_API_KEY is set. Default is fallback mode.",
    )
    args = parser.parse_args()

    print("Planted wrong-answer run: question 1 is forced to say 21 days.")
    planted_score = run_tests(use_llm=args.use_llm, force_wrong_first=True)

    print("\nReal chatbot run: all 10 answers come from the chatbot.")
    real_score = run_tests(use_llm=args.use_llm, force_wrong_first=False)

    planted_failure_caught = planted_score == 9
    print(
        "\nPlanted failure caught: "
        f"{'yes' if planted_failure_caught else 'no'}"
    )

    if not planted_failure_caught or real_score != 10:
        raise SystemExit(1)


if __name__ == "__main__":
    main()