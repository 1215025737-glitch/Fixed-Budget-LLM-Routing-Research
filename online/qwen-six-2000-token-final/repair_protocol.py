"""The bounded answer formats used to supplement invalid responses."""

import re

from archived_request import payload


RETRY_MODEL = "Qwen/Qwen3.5-27B"
RETRY_MAX_TOKENS = 128
THINKING_TOKENS = 128
RETRY_VARIANTS = ("json_schema", "plain_letter", "explicit_choice", "rotated_choice",
                  "thinking_choice", "tool_choice", "prefilled_choice")
RETRY_OUTPUT_RESERVATION = RETRY_MAX_TOKENS + THINKING_TOKENS


def output_allowance(variant):
    return RETRY_OUTPUT_RESERVATION if variant == "thinking_choice" else RETRY_MAX_TOKENS


def rotation(question):
    letters = "ABCDEFGHIJ"[:question["options"]]
    return letters[1:] + letters[:1]


def restore_option(question, variant, response_letter):
    if variant == "rotated_choice":
        return rotation(question)["ABCDEFGHIJ".index(response_letter)]
    return response_letter


def rotated_question(question):
    text = question["question"]
    matches = list(re.finditer(r"^([A-J])\.\s+", text, re.MULTILINE))
    order = rotation(question)
    if "".join(match.group(1) for match in matches) != "ABCDEFGHIJ"[:len(order)]:
        raise ValueError("Cannot reliably locate all benchmark options for rotation.")
    choices = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        choices[match.group(1)] = text[match.end():end].strip()
    positional = r"\b(?:of the (?:above|below)|(?:option|choice|answer|both|either|neither)\s+[A-J]\b|[A-J]\s+(?:and|or)\s+[A-J]\b)"
    if any(re.search(positional, choice, flags=re.IGNORECASE) for choice in choices.values()):
        raise ValueError("An option may depend on the original position or label.")
    formatted = "\n".join(f"{new}. {choices[original]}" for new, original in zip("ABCDEFGHIJ", order))
    return text[:matches[0].start()].rstrip() + "\n\n" + formatted


def retry_payload(question, model, max_tokens, variant="json_schema"):
    if model != RETRY_MODEL or max_tokens != RETRY_MAX_TOKENS or variant not in RETRY_VARIANTS:
        raise ValueError("Unrecognized answer repair protocol.")
    request = payload(question, model)
    request["max_tokens"] = max_tokens
    letters = list("ABCDEFGHIJ"[:question["options"]])
    if variant == "json_schema":
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "multiple_choice_answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string", "enum": letters}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        }
    elif variant == "plain_letter":
        # Leave the benchmark text and option order intact.
        request.pop("response_format")
        request["messages"] = [
            {"role": "system", "content": "Choose the correct option. Output exactly one uppercase option letter."},
            {"role": "user", "content": question["question"] + "\nOutput one uppercase letter only."},
        ]
    else:
        request.pop("response_format")
        request["temperature"] = 0.2
        request["frequency_penalty"] = 1.4
        request["messages"] = [
            {"role": "system", "content": "Answer in one line using the form Final answer: X. Replace X with one of "
             + ", ".join(letters) + ". Do not use any Markdown."},
            {"role": "user", "content": question["question"] + "\nSelect one option and write Final answer: X."},
        ]
        if variant == "thinking_choice":
            request["enable_thinking"] = True
            request["thinking_budget"] = THINKING_TOKENS
            request["messages"] = [
                {"role": "system", "content": "Solve the quiz. The visible answer must have the format Final answer: X, "
                 "where X is one listed option. Do not use Markdown."},
                {"role": "user", "content": "Pick the correct option from this quiz.\n\n"
                 + question["question"] + "\n\nFinish with Final answer: X."},
            ]
        elif variant == "prefilled_choice":
            request["temperature"] = 0.65
            request["prefix"] = "Final answer: "
        elif variant == "tool_choice":
            function_name = "record_answer"
            request["messages"][0]["content"] = "Select the correct option and deliver it using the record_answer tool."
            request["messages"][1]["content"] = question["question"] + "\nCall record_answer with the selected option."
            request["tools"] = [{
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": "Record the selected multiple-choice option.",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string", "enum": letters}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                },
            }]
            request["tool_choice"] = {"type": "function", "function": {"name": function_name}}
        elif variant == "rotated_choice":
            request["temperature"] = 0.35
            request["messages"] = [
                {"role": "user", "content": "Read this multiple-choice question and pick the best answer.\n\n"
                 + rotated_question(question) + "\n\nReply with one line: Final answer: X. "
                 "Replace X with the letter of your chosen option."},
            ]
    return request
