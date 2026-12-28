# SPDX-License-Identifier: Apache-2.0
"""One private, ordered channel between the target and its own SSD draft process."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def send(connection, message):
    connection.send_bytes(json.dumps(message, separators=(",", ":")).encode())


def receive(connection):
    return json.loads(connection.recv_bytes())


class PreparedScore:
    """Encode the invariant part of a score command before the winner is known."""

    def __init__(self, req, chain):
        self.req = req
        self.chain = chain
        self.encoded = json.dumps([req, vars(chain)], separators=(",", ":")).encode()


class DraftProcess:
    def __init__(self, engine_args, device_index, cpu_cores, *, draft_graphs=False, repair=None):
        self.connection, peer = Pipe()
        self.sequence = 0
        self._prefetched = None
        self._sending = None
        self._sender = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dflex-send")
        device_var = current_platform.device_control_env_var
        visible = os.environ.get(device_var)
        selected = visible.split(",")[device_index] if visible else str(device_index)
        expected_cpus = set(cpu_cores) if cpu_cores is not None else os.sched_getaffinity(0)
        command = [sys.executable, "-m", f"{__package__}.process_ssd_worker", str(peer.fileno())]
        if cpu_cores is not None:
            # Bind before Python starts so threads created by library imports inherit the mask.
            command = ["taskset", "-c", ",".join(map(str, cpu_cores)), *command]
        try:
            self.process = subprocess.Popen(
                command,
                pass_fds=(peer.fileno(),),
                env={**os.environ, device_var: selected, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
            )
        except BaseException:
            self.connection.close()
            raise
        finally:
            peer.close()
        try:
            send(self.connection, [engine_args, draft_graphs, repair])
            ready = self.result(0, timeout=envs.VLLM_ENGINE_READY_TIMEOUT_S)
            if ready["pid"] != self.process.pid or ready["device"] != 0 or set(ready["cpus"]) != expected_cpus:
                raise RuntimeError(f"Unexpected SSD drafter placement: {ready}")
            logger.info("DFlex SSD draft PID %d, NPU %s, CPU affinity %s", ready["pid"], selected, ready["cpus"])
        except BaseException:
            self._reap()
            raise

    def _write(self, sequence, operation, payload, raw):
        if operation == "score" and isinstance(payload, PreparedScore):
            # Assign the sequence only on the ordered channel, after the hit step.
            self.connection.send_bytes(b'[%d,"score",%s]' % (sequence, payload.encoded))
        else:
            send(self.connection, [sequence, operation, payload])
        if raw is not None:
            self.connection.send_bytes(raw)

    def _finish_send(self):
        # One producer owns the sequence counter. Never interleave another
        # command between the step header and the raw feature frame.
        if self._sending is not None:
            self._sending.result(timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)
            self._sending = None

    def send_context(self, payload, raw):
        """Queue one hit update. Its next score, cancel or shutdown fences the write."""
        self._finish_send()
        self.sequence += 1
        self._sending = self._sender.submit(self._write, self.sequence, "step", payload, raw)

    def request(self, operation, payload=None, raw=None):
        self._finish_send()
        self.sequence += 1
        self._write(self.sequence, operation, payload, raw)
        return self.sequence

    def prefetch(self, sequence, executor):
        """Receive one score reply while the target verifies its proposal."""
        if self._prefetched is not None:
            # A terminal or discarded request may never have probed its reply.
            self.result(self._prefetched[0])
        self._prefetched = sequence, executor.submit(self._read_result, sequence)

    def peek(self, sequence):
        """Inspect an already decoded score without consuming it or cancelling a late one."""
        if self._prefetched is None:
            return None
        index, future = self._prefetched
        if index != sequence or not future.done():
            return None
        return future.result()

    def result(self, sequence, timeout=None):
        if self._prefetched is not None:
            index, future = self._prefetched
            if timeout == 0 and not future.done():
                return None
            # Only one reader may own the pipe. Even a cancelled score gets
            # a reply, and worker failures must reach the next blocking read.
            try:
                value = future.result(timeout=timeout)
            finally:
                if future.done():
                    self._prefetched = None
            if index == sequence:
                return value
            if index > sequence:
                raise RuntimeError(f"Unexpected SSD reply {index} while waiting for {sequence}")
        return self._read_result(sequence, timeout)

    def _read_result(self, sequence, timeout=None):
        """Skip results whose candidate lookup has already expired."""
        if timeout is None:
            timeout = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        while self.connection.poll(timeout):
            index, status, value = receive(self.connection)
            if status == "error":
                raise RuntimeError(f"SSD draft process failed on command {index}: {value}")
            if index == sequence:
                return value
            if index > sequence:
                raise RuntimeError(f"Unexpected SSD reply {index} while waiting for {sequence}")
        if timeout:
            raise TimeoutError(f"SSD draft process timed out on command {sequence}")
        return None

    def _reap(self, *, acknowledged=False):
        self.connection.close()
        # After engine shutdown, CANN and Python still finalize process-wide resources.
        # Give normal exit the same budget as an engine operation. A broken channel
        # takes the short worker-termination path.
        grace = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS if acknowledged else envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
        try:
            self.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def close(self):
        if self.connection.closed:
            return
        acknowledged = False
        try:
            seq = self.request("shutdown")
            self.result(seq)
            acknowledged = True
        finally:
            try:
                self._reap(acknowledged=acknowledged)
            finally:
                self._sender.shutdown(wait=True)
        if self.process.returncode:
            raise RuntimeError(f"SSD draft process exited with status {self.process.returncode}")
