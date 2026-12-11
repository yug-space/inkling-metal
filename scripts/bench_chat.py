"""Measure warm batch-one decoding on the running Humanify server."""

import argparse
import json
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

PROMPTS = [
    "Make this message warmer: Could you send me the revised slide deck by Friday at 4 pm?",
    "Explain why the sky can look red at sunset in plain English.",
    "Rewrite this post for a neighborhood group: On Wednesday, library volunteers will meet at the west entrance at 10 am to set up the book exchange. Bring one book if you can. Everyone is welcome.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    args = parser.parse_args()
    with urlopen(args.url + "/lora-adapters") as response:
        adapters = json.load(response)
    assert len(adapters) == 1 and adapters[0]["scale"] == 1
    out = []
    for prompt in [PROMPTS[0], *PROMPTS, *PROMPTS]:
        body = {
            "prompt": prompt,
            "temperature": 0,
            "seed": 42,
            "n_predict": 48,
            "ignore_eos": True,
            "cache_prompt": False,
            "return_tokens": True,
        }
        request = Request(
            args.url + "/completion",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=900) as response:
            result = json.load(response)
        times = result["timings"]
        assert times["predicted_n"] == 48 and len(result["tokens"]) == 48
        out.append({"prompt": prompt, "timings": times, "tokens": result["tokens"]})
        print(round(times["predicted_per_second"], 2), flush=True)
    measured = out[1:]
    args.output.write_text(
        json.dumps(
            {
                "median_tps": median(
                    r["timings"]["predicted_per_second"] for r in measured
                ),
                "runs": measured,
                "adapters": adapters,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
