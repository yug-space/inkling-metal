"""Measure completed local chat rewrites, including prompt processing and reasoning."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

CASES = [
    (
        "text",
        "Make this text warmer: Please send me the revised slides by Friday at 4 pm.",
        ["friday", "4"],
    ),
    (
        "social",
        "Rewrite for a neighborhood post: The library book exchange is on Wednesday at 10 am at the west entrance. Bring one book if you can.",
        ["wednesday", "10", "west"],
    ),
    (
        "email",
        "Write this in plain English: Please be advised that the design review has moved from Monday to Thursday. The room remains B12.",
        ["thursday", "b12"],
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    rows = []
    for name, prompt, facts in [CASES[0], *CASES, *reversed(CASES)]:
        body = {
            "model": "Humanify-50-50",
            "messages": [
                {
                    "role": "system",
                    "content": "Edit drafts in plain English. Preserve the facts. Reply only with the rewrite.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "seed": 42,
            "max_tokens": args.max_tokens,
            "cache_prompt": False,
        }
        request = Request(
            args.url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = perf_counter()
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
        elapsed = perf_counter() - start
        choice = result["choices"][0]
        text = choice["message"]["content"] or ""
        rows.append(
            {
                "case": name,
                "seconds": elapsed,
                "reply": text,
                "finish": choice["finish_reason"],
                "facts_present": all(f in text.casefold() for f in facts),
                "timings": result["timings"],
            }
        )
    runs = rows[1:]
    report = {
        "median_seconds": median(r["seconds"] for r in runs),
        "median_tps": median(r["timings"]["predicted_per_second"] for r in runs),
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["median_seconds"], report["median_tps"], flush=True)


if __name__ == "__main__":
    main()
