# SPDX-License-Identifier: Apache-2.0
"""Enable a same-instance file trigger for NanoCP's existing worker profiler."""

from pathlib import Path

path = Path("nano/nanodeploy/worker/model_runner.py")
source = path.read_text()
anchor = """                    # Step-based: check if reached start step
                    if self.run_count == self.profiler_start_step:
"""
replacement = """                    # The benchmark driver creates this file after the
                    # target request has produced its first token.
                    marker = os.getenv("HEADTP_NANO_TRACE_TRIGGER")
                    if (
                        marker and not getattr(self, "_trace_trigger_seen", False)
                        and os.path.isfile(marker)
                    ):
                        self._trace_trigger_seen = True
                        self.profiler_start_step = self.run_count + 16
                        self.profiler_end_step = (
                            self.profiler_start_step + self.profiler_steps
                        )
                    if self.run_count == self.profiler_start_step:
"""
assert source.count(anchor) == 1
path.write_text(source.replace(anchor, replacement))
