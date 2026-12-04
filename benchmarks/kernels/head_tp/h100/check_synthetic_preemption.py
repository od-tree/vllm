# SPDX-License-Identifier: Apache-2.0
"""Compare a baseline stream with a request forced to lose its KV pages."""

import argparse
import json
import math
import re
from pathlib import Path
from uuid import uuid4
from urllib.request import Request, urlopen


def generate(args, label, prompt, *, preempt=False):
    extra = {"head_tp_size": 2} if args.packed else {}
    if preempt:
        extra["synthetic_preempt_after"] = args.after
    payload = dict(
        request_id=label,
        model=args.model,
        prompt=prompt,
        max_tokens=args.budget,
        stream=True,
        stream_options={"include_usage": True},
        temperature=0,
        ignore_eos=True,
        logprobs=1,
        return_tokens_as_token_ids=True,
        vllm_xargs=extra,
    )
    headers = {"Content-Type": "application/json"}
    if args.owner is not None:
        headers["X-data-parallel-rank"] = str(args.owner)
    request = Request(
        f"{args.url}/v1/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    tokens, scores = [], []
    usage = None
    with urlopen(request, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                logprobs = choice.get("logprobs")
                if logprobs:
                    tokens.extend(logprobs["tokens"])
                    scores.extend(logprobs["token_logprobs"])
    assert usage and usage["prompt_tokens"] == len(prompt), usage
    assert usage["completion_tokens"] == len(tokens) == len(scores) == args.budget
    assert all(math.isfinite(s) for s in scores), scores
    return tokens, scores


def check_logs(log, label, prompt_length, after, budget, packed):
    lines = [line for line in log.splitlines() if label in line]
    forced = [line for line in lines if "synthetic_force_preempt" in line]
    assert len(forced) == 1, lines
    admissions = [line for line in lines if "synthetic_history rid=" in line]
    assert len(admissions) == 2, lines
    for generation, line in enumerate(admissions):
        assert f"external={prompt_length - 1} " in line, line
        assert f"first_position={prompt_length - 1} " in line, line
        assert f"preemptions={generation} " in line, line
    restored = int(re.search(r"replay_output=(\d+)", admissions[1])[1])
    assert after <= restored < budget, admissions[1]
    for rank in (0, 1):
        events = [
            line.split("synthetic_packed_", 1)[1].split()[0]
            for line in lines
            if ("synthetic_packed_fill" in line or "synthetic_packed_drop" in line)
            and re.search(rf"\brank={rank}\b", line)
        ]
        if packed:
            assert events[:3] == ["fill", "drop", "fill"], lines
        else:
            assert not events, lines
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18567")
    parser.add_argument("--model", default="qwen35")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--owner", type=int)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--block-size", type=int, default=1280)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--after", type=int, default=8)
    parser.add_argument("--logprob-atol", type=float, default=0.02)
    args = parser.parse_args()
    if not (
        0 < args.after < args.budget - 2
        and 3 < args.block_size
        and args.logprob_atol >= 0
    ):
        parser.error("Use positive dimensions and leave at least three tokens after preemption")
    # Cross a physical attention page before forcing preemption.
    prompt = [100 + (index % 700) for index in range(args.block_size - 2)]
    label = f"synthetic-resume-{uuid4().hex}"
    expected, reference_scores = generate(args, f"{label}-control", prompt)
    actual, scores = generate(args, f"{label}-forced", prompt, preempt=True)
    restored = check_logs(
        args.log.read_text(),
        f"{label}-forced",
        len(prompt),
        args.after,
        args.budget,
        args.packed,
    )
    assert actual == expected, (actual, expected)
    max_delta = max(abs(a - b) for a, b in zip(scores, reference_scores, strict=True))
    assert max_delta <= args.logprob_atol, max_delta
    print(json.dumps(dict(output_tokens=len(actual), replay_output=restored,
                          packed=args.packed, max_logprob_delta=max_delta)))


if __name__ == "__main__":
    main()
