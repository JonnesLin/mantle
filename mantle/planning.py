# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Which conversations of a step's batch every rank runs in which micro-batch.

Pure Python, no torch: `python -m mantle.planning` is a helper process that every rank keeps (data.Planner), so that the search
(tens of milliseconds of interpreter time per step) does not hold up the threads that launch the GPU's work. All ranks compute the
same plan from the same request.
"""
import json
import random
import sys


def pack(docs, lens, max_tokens):
    """First-fit-decreasing: docs in bins of at most max_tokens tokens (a longer one alone)."""
    bins, room = [], []
    for d in sorted(docs, key=lambda d: -int(lens[d])):
        n = int(lens[d])
        i = next((i for i in range(len(bins)) if room[i] >= n), None)
        if i is None:
            bins.append([d])
            room.append(max_tokens - n)
        else:
            bins[i].append(d)
            room[i] -= n
    return bins


def _tiers(load, quad, n, world, group_size):
    """Cells sorted by load, `world` per micro-batch (a tier); inside a tier the heavier group_size cells go to the group with the smaller
    running cost. Returns (cost, {cell: (rank, micro-batch)}); cost: the largest group's sum over the micro-batches of its
    heaviest cell. quad: the cells' attention cost, in tokens, or None: they are then sorted by the sum, and a cell row costs
    its largest load plus its largest quad (the ranks wait for each other in every layer)."""
    n_groups = world // group_size
    order = sorted(range(len(load)), key=(lambda i: (-load[i], i)) if quad is None else (lambda i: (-load[i] - quad[i], i)))
    cost, assign = [0] * n_groups, {}
    for k in range(n):
        tier = order[k * world:(k + 1) * world]
        for i, g in enumerate(sorted(range(n_groups), key=lambda g: (cost[g], g))):
            cells = tier[i * group_size:(i + 1) * group_size]
            cost[g] += load[cells[0]] if quad is None else max(load[c] for c in cells) + max(quad[c] for c in cells)
            for j, c in enumerate(cells):
                assign[c] = (g * group_size + j, k)
    return max(cost), assign


def plan(docs, lens, world, group_size, cap, seed=0, square=0.0, iters=2000):
    """plans[rank][micro-batch] = conversations of one step.

    The ranks of a group advance together (the reduction of every unit's gradient needs all of them), so a micro-batch takes as long
    as its heaviest cell in the group, and the groups meet again at the update: the step costs the largest group's sum over the
    micro-batches of its heaviest rank, not the mean. Splitting the batch over the ranks first and each rank's share over
    micro-batches afterwards leaves that 7% above the mean. Here: the smallest n with the conversations in world * n cells of
    at most `cap` tokens (longest first into the lightest cell), cells of similar load in the same micro-batch, then a seeded
    local search (moves and swaps of conversations between cells that do not raise the cost): 0.5 to 0.8% above it.

    square: attention takes time with the square of a conversation's length: n tokens cost n + square * n^2. Balanced by tokens
    alone, cells differ by up to a third in the sum of the squares."""
    tokens = {d: int(lens[d]) for d in docs}
    squares = {d: square * n * n for d, n in tokens.items()}
    limit = max(cap, max(tokens.values()))  # a conversation longer than the cap gets a micro-batch of its own
    n = max(1, -(-sum(tokens.values()) // (world * cap)))
    while True:
        C = world * n
        cells, load = [[] for _ in range(C)], [0] * C
        for d in sorted(docs, key=lambda d: (-tokens[d], d)):
            i = min(range(C), key=lambda j: (load[j], j))
            cells[i].append(d)
            load[i] += tokens[d]
        if max(load) <= limit or n >= 64:
            break
        n += 1
    quad = [sum(squares[d] for d in c) for c in cells] if square else None
    cost, _ = _tiers(load, quad, n, world, group_size)
    rng = random.Random(seed)
    for _ in range(iters * (3 if square else 1)):
        a, b = rng.randrange(C), rng.randrange(C)
        if a == b or not cells[a]:
            continue
        i = rng.randrange(len(cells[a]))
        da = cells[a][i]
        swap = bool(cells[b]) and rng.random() < 0.6
        j = rng.randrange(len(cells[b])) if swap else None
        delta = tokens[da] - (tokens[cells[b][j]] if swap else 0)
        if max(load[a] - delta, load[b] + delta) > limit:
            continue
        old = load[a], load[b]
        load[a], load[b] = load[a] - delta, load[b] + delta
        if square:
            old_quad, delta = (quad[a], quad[b]), squares[da] - (squares[cells[b][j]] if swap else 0.0)
            quad[a], quad[b] = quad[a] - delta, quad[b] + delta
        new, _ = _tiers(load, quad, n, world, group_size)
        if new < cost or (swap and new == cost):
            cost = new
            if swap:
                cells[a][i], cells[b][j] = cells[b][j], da
            else:
                cells[a].pop(i)
                cells[b].append(da)
        else:
            load[a], load[b] = old
            if square:
                quad[a], quad[b] = old_quad
    plans = [[[] for _ in range(n)] for _ in range(world)]
    for c, (r, k) in _tiers(load, quad, n, world, group_size)[1].items():
        plans[r][k] = cells[c]
    return plans


def serve():
    """One JSON request per line on stdin ({"id", "docs", "lens", "world", "group_size", "cap", "seed", "square"}; lens[i] is the length of
    docs[i]), one reply per line on stdout ({"id", "plan"}). Ends when its input closes.

    SIGTERM and SIGUSR1 are ignored: a batch system signals every process of a job, and the rank that owns this one still needs
    plans for the step it is finishing."""
    import signal

    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, signal.SIG_IGN)
    for line in sys.stdin:
        q = json.loads(line)
        plans = plan(q["docs"], dict(zip(q["docs"], q["lens"])), q["world"], q["group_size"], q["cap"], q["seed"], q["square"])
        sys.stdout.write(json.dumps({"id": q["id"], "plan": plans}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    serve()
