import json
import re
from typing import Dict, Iterable, Optional


def _normalize_label_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value.strip().lower())


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", stripped)
        stripped = re.sub(r"\n```$", "", stripped)
    return stripped.strip()


def _try_parse_json(text: str) -> Optional[dict]:
    stripped = _strip_fences(text)
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _clean_section_value(section: str) -> Optional[str]:
    cleaned = section.strip()
    cleaned = re.sub(r"^[\s>*#-]*", "", cleaned).strip()

    if cleaned.startswith(("'", '"')):
        cleaned = cleaned[1:].lstrip()
    cleaned = re.sub(r'["\']?\s*,\s*$', '', cleaned).strip()
    if cleaned.endswith(("'", '"')):
        cleaned = cleaned[:-1].rstrip()

    return cleaned or None


def parse_labeled_sections(text: str, labels: Iterable[str]) -> Dict[str, Optional[str]]:
    parsed_json = _try_parse_json(text)
    if parsed_json is not None:
        normalized_json = {
            _normalize_label_key(str(key)): value
            for key, value in parsed_json.items()
        }
        result = {}
        for label in labels:
            value = normalized_json.get(_normalize_label_key(label))
            result[label] = value.strip() if isinstance(value, str) else value
        return result

    normalized = text.replace("\r\n", "\n")
    label_matches = []

    for label in labels:
        pattern = re.compile(
            rf"(?im)(?<![A-Za-z0-9])[\s>*#-]*[*_`\"']*{re.escape(label)}[*_`\"']*\s*:?\s*"
        )
        match = pattern.search(normalized)
        if match:
            label_matches.append((match.start(), match.end(), label))

    if not label_matches:
        return {label: None for label in labels}

    label_matches.sort(key=lambda item: item[0])
    result: Dict[str, Optional[str]] = {label: None for label in labels}

    for index, (_, content_start, label) in enumerate(label_matches):
        next_start = label_matches[index + 1][0] if index + 1 < len(label_matches) else len(normalized)
        section = normalized[content_start:next_start].strip()
        result[label] = _clean_section_value(section)

    return result


def parse_rating_value(text: Optional[str]) -> Optional[int]:
    if isinstance(text, int):
        return text if 1 <= text <= 5 else None

    if isinstance(text, float):
        rounded = int(round(text))
        return rounded if 1 <= rounded <= 5 else None

    if not text:
        return None

    direct_match = re.search(r"\b([1-5])\b", text)
    if direct_match:
        return int(direct_match.group(1))

    fraction_match = re.search(r"([1-5])\s*/\s*5", text)
    if fraction_match:
        return int(fraction_match.group(1))

    word_to_rating = {
        'one': 1,
        'two': 2,
        'three': 3,
        'four': 4,
        'five': 5,
    }
    lowered = text.lower()
    for word, rating in word_to_rating.items():
        if re.search(rf"\b{word}\b", lowered):
            return rating

    return None
