<a id="head-tp-decode-planning-diagnostic"></a>

# Request-level TP decode planning diagnostic

Run this diagnostic in a disposable vLLM benchmark checkout with two data
parallel workers and packed request-level TP enabled. Install the wrapper
before starting the engine.

```bash
uv run python benchmarks/kernels/head_tp/h100/install_headtp_plan_window.py \
    /path/to/disposable/vllm
export HEADTP_PLAN_WINDOW=4
```

Set `HEADTP_PLAN_WINDOW=1` for the single-step control. A four-step window runs
the full DP graph agreement and can reuse it for the next three steps. Each
candidate reuse issues a CPU DP vote. Both ranks must confirm stable local
request order, graph inputs, and packed route advancement. Any veto refreshes
the full agreement. Each step retains native scheduling, token sampling, KV
writes, metadata staging, and streaming.

The diagnostic prints cumulative `headtp_window` counters every 256 dispatches.
The profiler labels `gap.window.guard`, `gap.window.reuse` and
`gap.window.refresh` identify the window path. Use the same fixture and
instrumentation settings in both arms.
