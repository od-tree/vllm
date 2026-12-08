"""Compare two runs of the same DP+EP server using fixed IDs and greedy sampling."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def generate(url, model, rank, prompt, extra=None, *, output_tokens=12):
    request = Request(
        url + "/v1/completions",
        headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
        data=json.dumps(
            dict(
                model=model,
                prompt=prompt,
                temperature=0,
                max_tokens=output_tokens,
                ignore_eos=True,
                logprobs=1,
                return_tokens_as_token_ids=True,
                **(extra or {}),
            )
        ).encode(),
    )
    with urlopen(request, timeout=240) as response:
        result = json.load(response)
    assert result["usage"]["completion_tokens"] == output_tokens
    data = result["choices"][0]["logprobs"]
    assert all(math.isfinite(score) for score in data["token_logprobs"]), data
    return {"tokens": data["tokens"], "logprobs": data["token_logprobs"]}


def compare(run, reference, atol):
    assert run["tokens"] == reference["tokens"], (run, reference)
    assert all(math.isfinite(score) for score in reference["logprobs"]), reference
    worst = max(
        abs(a - b)
        for a, b in zip(run["logprobs"], reference["logprobs"], strict=True)
    )
    assert worst <= atol, worst
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:18489")
    parser.add_argument("--model", default="qwen-2507")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prompt-length", type=int, default=253)
    parser.add_argument("--output-tokens", type=int, default=12)
    parser.add_argument(
        "--mixed-packed-prefill",
        action="store_true",
        help="force rank 0 to split its prompt and keep rank 1's prompt local",
    )
    parser.add_argument("--logprob-atol", type=float, default=0.005)
    parser.add_argument(
        "--compare-isolated",
        action="store_true",
        help="compare concurrent greedy output to the same requests in isolation",
    )
    parser.add_argument(
        "--check-contention",
        action="store_true",
        help="check both ranks after a streaming disconnect (requires --reference)",
    )
    parser.add_argument(
        "--head-counts",
        type=int,
        nargs=2,
        metavar=("OWNER", "HELPER"),
        help="force a TP2 layout and check invalid-width handling",
    )
    args = parser.parse_args()
    if args.output_tokens < 1:
        parser.error("--output-tokens must be positive")
    if args.mixed_packed_prefill and not args.head_counts:
        parser.error("--mixed-packed-prefill requires --head-counts")
    extra = (
        {"vllm_xargs": {"head_tp_heads": args.head_counts}} if args.head_counts else {}
    )
    rank_options = (extra, None if args.mixed_packed_prefill else extra)

    if args.check_contention and not args.reference:
        parser.error("--check-contention requires a matching native --reference")

    # The first request crosses a 256-token page boundary during decode.
    prompts = [[1000 + (i % 7) for i in range(args.prompt_length)], [2000, 2001] * 13]
    if args.head_counts:
        invalid = {"vllm_xargs": {"head_tp_heads": args.head_counts, "head_tp_size": 1}}
        try:
            generate(args.url, args.model, 0, prompts[0], invalid)
        except HTTPError as error:
            assert error.code == 400 and "disagree" in error.read().decode()
        else:
            raise AssertionError("conflicting width and head counts were accepted")
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(
                generate,
                args.url,
                args.model,
                i,
                p,
                rank_options[i],
                output_tokens=args.output_tokens,
            )
            for i, p in enumerate(prompts)
        ]
        records = [f.result() for f in futures]
    # Exercise an entirely idle partner in each direction.
    for rank in (1, 0):
        records.append(
            generate(
                args.url,
                args.model,
                rank,
                prompts[rank],
                rank_options[rank],
                output_tokens=args.output_tokens,
            )
        )
    args.save.write_text(json.dumps(records, indent=2))
    if args.compare_isolated:
        worst = max(
            compare(records[rank], records[3 - rank], args.logprob_atol)
            for rank in (0, 1)
        )
        print(f"Concurrent and isolated outputs matched (max logprob diff {worst:.6g})")
    if args.reference:
        baseline = json.loads(args.reference.read_text())
        worst = max(
            compare(run, ref, args.logprob_atol)
            for run, ref in zip(records, baseline, strict=True)
        )
        print(f"Greedy tokens match; maximum logprob difference {worst:.6g}")

        if args.check_contention:
            # Close the stream while it owns a live packed cache. Both ranks
            # must subsequently make progress, even if only one lease fits.
            req = Request(
                args.url + "/v1/completions",
                data=json.dumps(
                    dict(
                        model=args.model,
                        prompt=prompts[0],
                        stream=True,
                        ignore_eos=True,
                        temperature=0,
                        max_tokens=650,
                        **extra,
                    )
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "X-data-parallel-rank": "0",
                },
            )
            with urlopen(req, timeout=120) as stream:
                assert any(line.startswith(b"data:") for line in stream)
            with ThreadPoolExecutor(2) as pool:
                futures = [
                    pool.submit(
                        generate,
                        args.url,
                        args.model,
                        rank,
                        prompts[0],
                        extra,
                        output_tokens=args.output_tokens,
                    )
                    for rank in (0, 1)
                ]
                for future in futures:
                    actual = future.result()
                    expected = baseline[-1]  # the isolated long request
                    assert actual["tokens"] == expected["tokens"]
                    assert all(
                        abs(a - b) <= args.logprob_atol
                        for a, b in zip(
                            actual["logprobs"], expected["logprobs"], strict=True
                        )
                    )
            print("Both competing long requests matched after stream disconnect.")


if __name__ == "__main__":
    main()
