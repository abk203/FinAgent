
import re
import random
from copy import deepcopy
from decimal import Decimal

ERROR_FACTORS = {
    "clean": Decimal("1"),
    "subtle": Decimal("1.01"),
    "small": Decimal("1.05"),
    "moderate": Decimal("1.10"),
    "large": Decimal("1.50"),
    "extreme": Decimal("10")
}

# Supports integers, decimals, and comma-separated numbers
NUMBER_PATTERN = re.compile(
    r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])"
)


def get_program_operands(program):
    """Extract literal numeric operands from the program."""

    operands = set()

    for arguments in re.findall(r"\(([^()]*)\)", program):

        for argument in arguments.split(","):
            argument = argument.strip()

            # Ignore intermediate results and constants
            if argument.startswith(("#", "const_")):
                continue

            try:
                value = Decimal(
                    argument.replace(",", "")
                )

                if value.is_finite():
                    operands.add(value)

            except Exception:
                continue

    return operands


def find_corruption_targets(question):
    """Find relevant financial numbers in the evidence."""

    operands = get_program_operands(
        question["program"]
    )

    targets = []

    for evidence_id, text in question["evidence"].items():

        if not isinstance(text, str):
            continue

        for match in NUMBER_PATTERN.finditer(text):

            raw_value = match.group()

            value = Decimal(
                raw_value.replace(",", "")
            )

            # Skip zero: multiplication would not change it
            if value == 0:
                continue

            # Conservatively skip possible years
            if value == int(value) and 1900 <= value <= 2100:
                continue

            # Only change numbers used in the calculation
            if value not in operands:
                continue

            targets.append({
                "evidence_id": evidence_id,
                "start": match.start(),
                "end": match.end(),
                "original_text": raw_value,
                "original_value": str(value)
            })

    return targets


def choose_target(question, seed=42):
    targets = find_corruption_targets(question)

    if not targets:
        return None

    rng = random.Random(
        f"{seed}:{question['id']}"
    )

    return rng.choice(targets)


def inject_error(question, severity, target):

    if severity not in ERROR_FACTORS:
        raise ValueError(f"Unknown severity: {severity}")

    # Do not modify the original question
    evidence = deepcopy(question["evidence"])

    if severity == "clean":
        return evidence, None

    if target is None:
        raise ValueError("No valid corruption target")

    original = Decimal(target["original_value"])
    corrupted = original * ERROR_FACTORS[severity]

    evidence_id = target["evidence_id"]

    text = evidence[evidence_id]

    replacement = format(corrupted.normalize(), "f")

    evidence[evidence_id] = (
        text[:target["start"]]
        + replacement
        + text[target["end"]:]
    )

    metadata = {
        "evidence_id": evidence_id,
        "severity": severity,
        "original_value": str(original),
        "corrupted_value": str(corrupted),
        "relative_error": str(
            abs(corrupted - original) / abs(original)
        )
    }

    return evidence, metadata
