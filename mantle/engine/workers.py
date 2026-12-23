# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The threads that queue the transfers and updates, each on a CUDA stream of its own.

They wait for other ranks' counters and for events, and the main thread must not: it launches the computation. Tasks of one
worker run in the order they were submitted.

    gatherer      weights of the units ahead, from the group                      weights.gather
    reducer       gradients: the group's sums, and the exchange with the twins    gradients.reduce
    weights_in    new weights that the twins have computed                        cross.receive_weights
    sums_in       gradients from the twins, with exchange=micro                    cross.receive_sums
    updater       the updates at the end of a step                                update.py
    weights_out   new weights that this rank has computed, on their way to them   cross.send_weights
"""
import queue
import threading
from concurrent.futures import Future

import torch

from mantle.engine.group import Puller
from mantle.engine.machine import dev, die, s_gather, s_reduce, s_sums_in, s_update, s_weights_in, s_weights_out
from mantle.engine.settings import CUDA, EVERY_MICRO


class Worker(threading.Thread):
    def __init__(self, name, stream, pulls=False):
        """pulls: its tasks copy from the peers (self.pull)."""
        super().__init__(name=name, daemon=True)
        self.q, self.stream = queue.SimpleQueue(), stream
        self.puller = Puller(stream) if pulls else None
        self.start()

    def pull(self, pairs):
        self.puller.pull(pairs)

    def submit(self, fn, *args):
        fut = Future()
        self.q.put((fut, fn, args))
        return fut

    def drain(self):
        """The calling thread goes on when everything submitted so far has been queued on the GPU."""
        self.submit(lambda: None).result()

    def run(self):
        try:
            torch.set_grad_enabled(False)
            if CUDA:
                if self.puller:
                    self.puller.adopt()
                torch.cuda.set_device(dev)
                torch.cuda.set_stream(self.stream)
                assert torch.cuda.current_device() == dev.index
            while True:
                fut, fn, args = self.q.get()
                fut.set_result(fn(*args))
        except Exception:
            die(self.name)


gatherer, reducer, weights_in = Worker("gatherer", s_gather, pulls=True), Worker("reducer", s_reduce, pulls=True), Worker("weights_in", s_weights_in)
sums_in = Worker("sums_in", s_sums_in) if EVERY_MICRO else None
updater, weights_out = Worker("updater", s_update), Worker("weights_out", s_weights_out)
WORKERS = [w for w in (gatherer, reducer, weights_in, sums_in, updater, weights_out) if w is not None]
