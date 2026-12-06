# SPDX-License-Identifier: Apache-2.0
"""Install the Head-TP planning diagnostic in a disposable vLLM checkout."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Disposable vLLM source checkout")
    root = parser.parse_args().checkout / "vllm/v1/worker/gpu"
    diagnostic = Path(__file__).with_name("diagnostic_plan_window.py")
    path = root / "model_runner.py"
    source = path.read_text()

    anchor = "from vllm.v1.worker.gpu.dp_utils import"
    assert source.count(anchor) == 1
    source = source.replace(
        anchor,
        "from vllm.v1.worker.gpu.diagnostic_plan_window import (\n"
        "    DiagnosticWindow as _GapPlanWindow,\n"
        ")\n" + anchor,
        1,
    )
    anchor = "batch_desc, dp_sync_state = dispatch_cg_and_sync_dp("
    assert source.count(anchor) == 1
    line = next(line for line in source.splitlines() if anchor in line)
    indent = line[: len(line) - len(line.lstrip())]
    source = source.replace(
        line,
        f'{indent}if not hasattr(self, "_gap_plan_window"):\n'
        f"{indent}    self._gap_plan_window = _GapPlanWindow()\n"
        f"{indent}batch_desc, dp_sync_state = self._gap_plan_window.dispatch(",
        1,
    )
    anchor = "            packed_batch_routes=packed_batch_routes,"
    assert source.count(anchor) == 1
    source = source.replace(
        anchor, anchor + "\n            request_ids=scheduler_output.num_scheduled_tokens,", 1
    )
    compile(source, str(path), "exec")
    (root / diagnostic.name).write_text(diagnostic.read_text())
    path.write_text(source)


if __name__ == "__main__":
    main()
