"""Nexus C ABI sequences action tickets. Generated Python stays data only."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from flashrt_nexus.worker_chunks import WorkerActionChunks


class TicketWorker:
    description = {"action_shape": (1, 3)}

    def __init__(self):
        self.pool = ThreadPoolExecutor(1)
        self.ticket = 0
        self.future = None

    def submit(self, inputs):
        fn, args, self.epoch = inputs
        self.ticket += 1
        self.future = self.pool.submit(fn, *args)

    @property
    def ready(self):
        return self.future is not None and self.future.done()

    def result(self):
        self.record = self.future.result(timeout=190)
        return np.array([[self.ticket, self.epoch, float(self.record["valid"])]], np.float32)

    def reset(self):
        if self.future:
            self.future.result()
        self.future = None


class Planner:
    def __init__(self):
        self.w = TicketWorker()
        self.ctrl = WorkerActionChunks(self.w, nexus_lib=os.environ["NEXUS_LIB"], miss="report")

    def start(self, epoch, fn, *args):
        self.ctrl.request_inputs((fn, args, epoch))

    def poll(self):
        return self.ctrl.poll()

    def consume(self, epoch):
        if not self.ctrl.remaining:
            self.ctrl.wait_ready(timeout_s=30)
        ticket, tag, valid = self.ctrl.next_action()
        assert int(ticket) == self.w.ticket
        return self.w.record, bool(tag == epoch and valid)

    def close(self):
        self.ctrl.close()
        self.w.pool.shutdown()
