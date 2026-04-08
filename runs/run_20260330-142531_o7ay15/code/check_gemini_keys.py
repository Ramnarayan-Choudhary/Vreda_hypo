import argparse
import json
from pathlib import Path

import requests


MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GENERATE_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check which Gemini API keys are valid and can access a model.",
    )
    parser.add_argument(
        "--keys-file",
        help="Text file containing one Gemini API key per line.",
    )
    parser.add_argument(
        "--key",
        action="append",
        default=[],
        help="Gemini API key to test. Can be repeated.",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Model to verify with a small generateContent request.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--output",
        help="Optional JSON output path.",
    )
    return parser.parse_args()


def load_keys(keys_file, inline_keys):
    keys = []

    if keys_file:
        for line in Path(keys_file).expanduser().read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            keys.append(line)

    keys.extend([key.strip() for key in inline_keys if key and key.strip()])

    deduped = []
    seen = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        deduped.append(key)

    if not deduped:
        raise ValueError("Provide at least one key via --key or --keys-file.")

    return deduped


def mask_key(key):
    if len(key) <= 10:
        return key[:2] + "***"
    return f"{key[:4]}...{key[-4:]}"


def models_request(api_key, timeout):
    return requests.get(
        MODELS_URL,
        headers={"x-goog-api-key": api_key},
        timeout=timeout,
    )


def generate_request(api_key, model, timeout):
    return requests.post(
        GENERATE_URL_TEMPLATE.format(model=model),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "contents": [
                {
                    "parts": [
                        {
                            "text": "Reply with exactly one word: active",
                        },
                    ],
                },
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 5,
            },
        },
        timeout=timeout,
    )


def safe_json(response):
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text[:1000]}


def extract_model_names(models_payload):
    model_names = []
    for model in models_payload.get("models", []):
        name = model.get("name")
        if name:
            model_names.append(name.replace("models/", ""))
    return model_names


def check_key(api_key, model, timeout):
    result = {
        "key": mask_key(api_key),
        "model_checked": model,
        "models_list_ok": False,
        "model_listed": False,
        "generate_ok": False,
        "status": "unknown",
    }

    try:
        models_resp = models_request(api_key, timeout)
        result["models_http_status"] = models_resp.status_code
        result["models_response"] = safe_json(models_resp)

        if models_resp.ok:
            result["models_list_ok"] = True
            available_models = extract_model_names(result["models_response"])
            result["available_model_count"] = len(available_models)
            result["model_listed"] = model in available_models
        else:
            result["status"] = "invalid_or_blocked"
            return result

        gen_resp = generate_request(api_key, model, timeout)
        result["generate_http_status"] = gen_resp.status_code
        result["generate_response"] = safe_json(gen_resp)

        if gen_resp.ok:
            result["generate_ok"] = True
            result["status"] = "active"
        elif gen_resp.status_code in (400, 403, 404):
            result["status"] = "valid_but_model_unavailable"
        else:
            result["status"] = "valid_but_generate_failed"

    except requests.Timeout:
        result["status"] = "timeout"
    except requests.RequestException as exc:
        result["status"] = "request_failed"
        result["error"] = str(exc)

    return result


def main():
    args = parse_args()
    keys = load_keys(args.keys_file, args.key)

    results = [check_key(key, args.model, args.timeout) for key in keys]

    summary = {
        "model_checked": args.model,
        "results": results,
    }

    output_text = json.dumps(summary, indent=2)
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_text)

    print(output_text)


if __name__ == "__main__":
    main()
