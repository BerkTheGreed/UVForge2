"""The cheapest cut that parts two ends of a graph: maximum flow after Dinic."""


def cheapest_cut(n, pairs, price, source, sink):
    """[on the side of ``source``?] for every one of n nodes when the cheapest set of links is cut that parts it from
    ``sink``. pairs: the two nodes of every link, price: what it costs to cut it"""
    to, room, near = [], [], [[] for _ in range(n)]
    for (a, b), cost in zip(pairs, price):
        for one, two in ((a, b), (b, a)):
            near[one].append(len(to))
            to.append(two)
            room.append(cost)
    least = 1e-12 * max(price, default=0.0)
    while True:
        level = [-1] * n
        level[source] = 0
        queue = [source]
        for a in queue:
            for k in near[a]:
                if room[k] > least and level[to[k]] < 0:
                    level[to[k]] = level[a] + 1
                    queue.append(to[k])
        if level[sink] < 0:
            return [x >= 0 for x in level]
        # fill the shortest ways one after the other
        tried = [0] * n
        way, a = [], source
        while True:
            if a == sink:
                most = min(room[k] for k in way)
                for k in way:
                    room[k] -= most
                    room[k ^ 1] += most
                full = next(i for i, k in enumerate(way) if room[k] <= least)
                a = to[way[full] ^ 1]
                del way[full:]
                continue
            links = near[a]
            while tried[a] < len(links):
                k = links[tried[a]]
                if room[k] > least and level[to[k]] == level[a] + 1:
                    way.append(k)
                    a = to[k]
                    break
                tried[a] += 1
            else:
                if not way:
                    break
                a = to[way.pop() ^ 1]
                tried[a] += 1
