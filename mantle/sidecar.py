# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One rank of the engine as a child process of a trainer that cannot host it itself.

A reinforcement-learning framework's workers, say, are processes that see one GPU each and have CUDA initialised before a training
engine is built; the engine's ranks open each other's device memory (CUDA IPC) and so must all see all training GPUs. The worker
therefore starts this module as a child that sees them, and talks to it over the child's stdin and stdout:

    request   pickle of (command, args)
    reply     pickle of ("ok", result) or ("error", traceback)

Commands are the engine's functions by name (set_loss, step_begin, step_micros, step_end, save_state, finish, ...), "params" (the
next batch of parameters, see Client.iter_params), "state_bytes" and "close". Whatever the engine prints goes to the child's
stderr. Client is the parent's side.
"""
import json
import os
import pickle
import subprocess
import sys
import traceback

PARAM_BATCH_BYTES = 1 << 30


# ----------------------------------------------------------------------------------------------- the child
def _params(rt, state, restart=False, kind="all"):
    """The next (key, tensor) pairs of iter_params, about a gigabyte of them. On GPUs a tensor travels as a CUDA IPC handle (the parent
    opens it on the same device and copies) and is kept alive here until the next request."""
    import torch

    if restart:
        state["params"] = rt.iter_params(kind)
    held, batch, nbytes = [], [], 0
    for key, t in state["params"] or ():
        held.append(t)
        nbytes += t.numel() * t.element_size()
        if rt.CUDA:
            from torch.multiprocessing.reductions import reduce_tensor

            fn, args = reduce_tensor(t)
            assert fn.__name__ == "rebuild_cuda_tensor" and args[6] == rt.dev.index, (fn, args[6])
            batch.append((key, list(args)))
        else:
            batch.append((key, t))
        if nbytes >= PARAM_BATCH_BYTES:
            break
    if rt.CUDA:
        torch.cuda.synchronize()
    state["held"] = held
    return batch


def serve():
    out = os.fdopen(os.dup(1), "wb")  # the protocol keeps the original stdout; prints go to stderr from here on
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(status, result):
        pickle.dump((status, result), out, protocol=pickle.HIGHEST_PROTOCOL)
        out.flush()

    # Expert parallelism needs the ranks of a group to run the same number of forward passes; a caller's inference (computing
    # log-probabilities) need not.
    os.environ["MANTLE_EXPERT_PARALLEL"] = "off"
    try:
        from mantle import engine as rt

        cap = rt.resolve_micro()
    except BaseException:
        send("error", traceback.format_exc())
        raise
    send("ok", {"start_step": rt.START_STEP, "micro_tokens": cap, "cuda": rt.CUDA, "device": rt.dev.index if rt.CUDA else None, "lora": rt.LORA})
    state = {"params": None, "held": []}
    while True:
        try:
            command, args = pickle.load(sys.stdin.buffer)
        except EOFError:  # the parent is gone
            os._exit(0)
        try:
            if command == "params":
                res = _params(rt, state, *args)
            elif command == "state_bytes":
                res = rt.state_bytes(rt.state_kinds(*args))
            else:
                res = getattr(rt, command)(*args)
            send("ok", res)
        except BaseException:
            send("error", traceback.format_exc())
            continue
        if command == "close":
            return


# ----------------------------------------------------------------------------------------------- the parent
class Client:
    """The parent's handle of its rank's child. Starts it; wait_ready() waits until the rank is set up (the children wait for each other, so
    every rank's parent has to start its own first)."""

    def __init__(self, config, rank, world, port, tag, devices=None):
        """config: a resolved configuration (launch.resolve). port: free, tag: unique to this run; the same on all ranks. devices: the
        training GPUs as CUDA_VISIBLE_DEVICES names them, in rank order; None: CPU."""
        from mantle import launch

        env = dict(launch.environment(tag, port, world), MANTLE_CONFIG_JSON=json.dumps(config), RANK=str(rank), LOCAL_RANK=str(rank))
        env.pop("LOCAL_WORLD_SIZE")
        if devices is None:
            launch.on_loopback(env)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        self.rank, self.loss, self.info = rank, None, None
        self.proc = subprocess.Popen([sys.executable, "-m", "mantle.sidecar"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def wait_ready(self):
        """{"start_step", "micro_tokens", "cuda", "device", "lora"}."""
        self.info = self._reply()
        return self.info

    def _reply(self):
        try:
            status, res = pickle.load(self.proc.stdout)
        except EOFError:
            raise RuntimeError(f"mantle: the engine's process of rank {self.rank} ended (exit code {self.proc.wait()}); its messages are on this "
                               "process's stderr") from None
        if status == "error":
            raise RuntimeError(f"mantle, rank {self.rank}:\n{res}")
        return res

    def call(self, command, *args):
        pickle.dump((command, args), self.proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.flush()
        return self._reply()

    def __getattr__(self, name):  # step_begin, step_micros, step_end, save_state, finish, ...
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args: self.call(name, *args)

    def set_loss(self, mode, clamp, temperature):
        if self.loss != (mode, clamp, temperature):
            self.call("set_loss", mode, clamp, temperature)
            self.loss = mode, clamp, temperature

    def iter_params(self, device=None, kind="all"):
        """(state-dict key, tensor) of the parameters at the current weights (state.iter_params; kind: which, of a LoRA run). With GPUs:
        copies in this process's memory on `device`, the GPU that both processes use (the child sees it under another
        index)."""
        import torch

        batch = self.call("params", True, kind)
        while batch:
            for key, t in batch:
                if isinstance(t, list):
                    from torch.multiprocessing.reductions import rebuild_cuda_tensor

                    t[6] = torch.cuda.current_device() if device is None else device
                    t = rebuild_cuda_tensor(*t).clone()
                yield key, t
            batch = self.call("params")

    def close(self):
        try:
            self.call("close")
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


if __name__ == "__main__":
    serve()
