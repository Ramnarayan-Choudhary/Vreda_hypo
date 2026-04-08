import argparse
import os
import sys
from pathlib import Path

import litellm


def load_local_env_file() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        existing = os.environ.get(key, "")
        if key and (key not in os.environ or not existing.strip() or is_placeholder_api_key(existing)):
            os.environ[key] = value


def is_placeholder_api_key(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in {
        "your_gemini_key_here",
        "your_google_gemini_api_key",
        "your_key_here",
        "changeme",
    } or normalized.startswith("your_")


load_local_env_file()


def main() -> int:
    parser = argparse.ArgumentParser(description="Test whether a Gemini API key works.")
    parser.add_argument(
        "--api-key",
        help="Gemini API key. If omitted, GEMINI_API_KEY from the environment is used.",
    )
    parser.add_argument(
        "--model",
        default="gemini/gemini-2.5-flash-lite",
        help="LiteLLM model name to test.",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("No Gemini API key found. Use --api-key or set GEMINI_API_KEY.")
        return 1
    if is_placeholder_api_key(api_key):
        print("GEMINI_API_KEY is still a placeholder value. Set it to a real Gemini API key first.")
        return 1

    os.environ["GEMINI_API_KEY"] = api_key

    try:
        response = litellm.completion(
            model=args.model,
            messages=[{"role": "user", "content": "Reply with exactly: GEMINI_OK"}],
            max_tokens=10,
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        print("Request succeeded.")
        print(f"Model: {response.model}")
        print(f"Response: {content.strip()}")
        return 0
    except Exception as exc:
        print("Request failed.")
        print(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
