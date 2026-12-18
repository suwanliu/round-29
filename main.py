import os


ONES = [1]
for shift in range(14):
    ONES.append(ONES[-1] | (ONES[-1] << (8 << shift)))
WIDE = [x // 257 for x in ONES[1:]]


def bipartite(neighbors):
    colors = [0] * len(neighbors)
    for start in range(len(neighbors)):
        if colors[start]:
            continue
        colors[start] = 1
        queue = [start]
        for v in queue:
            for u in neighbors[v]:
                if colors[u] == colors[v]:
                    return False
                if not colors[u]:
                    colors[u] = -colors[v]
                    queue.append(u)
    return True


def reduce_graph(rows):
    active = list(range(len(rows)))
    offset = 0
    while len(active) > 1:
        for v in active:
            row = rows[v]
            weight = max(row, key=abs)
            if not weight:
                active.remove(v)
                break
            # Flipping v to satisfy this edge cannot decrease the cut.
            if 2 * abs(weight) < sum(map(abs, row)):
                continue
            partner = row.index(weight)
            active.remove(v)
            sign = 1
            if weight > 0:
                # Opposite sides replace each crossing indicator x by 1-x.
                offset += sum(row)
                sign = -1
            for u in active:
                rows[u][v] = 0
                if u != partner:
                    rows[partner][u] += sign * row[u]
                    rows[u][partner] = rows[partner][u]
            break
        else:
            break
    return offset, [[rows[v][u] for u in active] for v in active]


def max_cut(n, numbers, m):
    rows = [[0] * n for _ in range(n)]
    neighbors = [[] for _ in range(n)] if m <= 2 * n else None
    largest = 0
    total = 0
    for _, u, v, w in zip(range(m), numbers, numbers, numbers):
        rows[u][v] = rows[v][u] = w
        total += w
        if w > largest:
            largest = w
        if neighbors is not None:
            neighbors[u].append(v)
            neighbors[v].append(u)
    if m * 2 == n * (n - 1) and total == largest * m:
        return n * n // 4 * largest
    if neighbors is not None and bipartite(neighbors):
        return total

    bound = min(total, n * n // 4 * largest)
    cuts = 0
    if n >= 10 and (m <= 4 * n or total < m * largest // 3):
        cuts, rows = reduce_graph(rows)
        n = len(rows)
        if n == 1:
            return cuts

    # With the offset, every field still represents an original cut.
    # A bound below 256 lets us pack twice as many fields per word.
    bits, units = (8, ONES) if bound < 256 else (16, WIDE)
    # Vertex n-1 stays outside the chosen subset.
    for v in range(n - 1):
        # Duplicate all subsets with v added. Edges to earlier members
        # stop crossing, so subtract twice their weight from the gain.
        # Build the gain as a signed sum of powers of 2**bits. Negative
        # coefficients cancel when added to cuts before unpacking.
        gain = sum(rows[v])
        for u, weight in enumerate(rows[v][:v]):
            gain += (gain - 2 * weight * units[u]) << (bits << u)
        cuts |= (cuts + gain) << (bits << v)

    if bits == 8:
        values = cuts.to_bytes(1 << (n - 1), 'little')
        while bound not in values:
            bound -= 1
        return bound

    values = cuts.to_bytes(1 << n, 'little')
    high = values[1::2]
    # At most floor(n^2/4) crossing edges, each worth at most 100.
    # Byte membership scans run in C and need at most 26 probes here.
    top = bound >> 8
    while top and top not in high:
        top -= 1
    if not top:
        candidates = values[::2]
    else:
        # When few cuts share the leading byte, read their low bytes
        # directly and avoid converting the entire vector twice.
        best = 0
        pos = high.find(top)
        for _ in range(64):
            byte = values[pos * 2]
            if byte > best:
                best = byte
                if best == 255:
                    return top * 256 + best
            pos = high.find(top, pos + 1)
            if pos < 0:
                return top * 256 + best

        # Retain the low bytes only where the high byte is maximal.
        keep = high.translate(bytes(top) + b'\xff' + bytes(255 - top))
        low = int.from_bytes(values[::2], 'little') & int.from_bytes(keep, 'little')
        candidates = low.to_bytes(len(high), 'little')
    if n < 10:
        return top * 256 + max(candidates)
    best = min(255, bound - top * 256)
    while best and best not in candidates:
        best -= 1
    return top * 256 + best


def main():
    src = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    dst = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    name, = os.listdir(src)
    with open(os.path.join(src, name), 'rb') as f:
        numbers = map(int, f.read().split())
    answers = []
    for _ in range(next(numbers)):
        n, m = next(numbers), next(numbers)
        answers.append(str(max_cut(n, numbers, m)))
    with open(os.path.join(dst, name[:-3] + '.out'), 'w') as f:
        f.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
