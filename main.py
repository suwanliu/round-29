import os


# Wide fields store doubled cuts, so one high byte spans just 128 weights.
# Even the largest cut fits: 2 * 64 * 100 = 12800.
NARROW = [(int.from_bytes(b'\x02' * (1 << i), 'little'), 8 << i) for i in range(14)]
WIDE = [(int.from_bytes(b'\x04\0' * (1 << i), 'little'), 16 << i) for i in range(14)]


def color_component(rows, colors, v, side):
    colors[v] = side
    for u, w in enumerate(rows[v]):
        if w and colors[u] != -side:
            if colors[u] or not color_component(rows, colors, u, -side):
                return False
    return True


def reduce_graph(rows):
    offset = 0
    previous = 0
    while len(rows) != previous:
        previous = len(rows)
        # Removing v leaves all lower indices valid for this sweep.
        # A merge may make a previously visited vertex reducible.
        for v in range(previous - 1, -1, -1):
            row = rows[v]
            weight = max(row, key=abs)
            # Flipping v to satisfy this edge cannot decrease the cut.
            if 2 * abs(weight) < sum(map(abs, row)):
                continue
            if weight:
                partner = row.index(weight)
                if weight > 0:
                    # Opposite sides replace each crossing indicator x by 1-x.
                    offset += sum(row)
                target = rows[partner]
                for u, w in enumerate(row):
                    if w and u != partner:
                        target[u] += -w if weight > 0 else w
                        rows[u][partner] = target[u]
            rows.pop(v)
            for other in rows:
                other.pop(v)
    return offset


def max_cut(n, numbers, m):
    rows = [[0] * n for _ in range(n)]
    largest = 0
    total = 0
    for _, u, v, w in zip(range(m), numbers, numbers, numbers):
        rows[u][v] = rows[v][u] = w
        total += w
        if w > largest:
            largest = w
    if m <= 2 * n:
        colors = [0] * n
        for v in range(n):
            if not colors[v] and not color_component(rows, colors, v, 1):
                break
        else:
            return total

    # Equal positive weights can be factored out of every cut.
    if total == largest * m:
        if m * 2 == n * (n - 1):
            return n * n // 4 * largest
        if largest > 1:
            rows = [list(map(bool, row)) for row in rows]
        return largest * search(rows, n, m, m)

    bound = min(total, n * n // 4 * largest)
    return search(rows, n, m, bound, total * 3 < m * largest)


def search(rows, n, m, bound, skewed=False):
    cuts = 0
    if n >= 10 and (m <= 4 * n or skewed):
        cuts = reduce_graph(rows)
        n = len(rows)
        if n < 2:
            return cuts

    # With the offset, every field still represents an original cut.
    # A bound below 256 lets us pack twice as many fields per word.
    scale, units = (1, NARROW) if bound < 256 else (2, WIDE)
    cuts *= scale
    bits = scale * 8
    # Vertex n-1 stays outside the chosen subset.
    for v, row in enumerate(rows[:-1]):
        # Duplicate all subsets with v added. Edges to earlier members
        # stop crossing, so subtract twice their weight from the gain.
        # Build the gain as a signed sum of powers of 256**scale. Negative
        # coefficients cancel when added to cuts before unpacking.
        gain = sum(row) * scale
        for weight, (unit, shift) in zip(row[:v], units):
            gain += (gain - weight * unit) << shift
        added = cuts + gain
        if v == n - 2:
            # Serialize both halves directly to avoid the largest shift.
            size = scale << v
            values = cuts.to_bytes(size, 'little') + added.to_bytes(size, 'little')
            break
        cuts |= added << (bits << v)

    if scale == 1:
        while bound not in values:
            bound -= 1
        return bound

    high = values[1::2]
    top = bound >> 7
    while top and top not in high:
        top -= 1
    base = top << 7
    if top:
        # Switch to bulk masking early for large groups of tied high bytes.
        best = 0
        pos = high.find(top)
        for _ in range(8 + (len(high) >> 7)):
            byte = values[pos * 2]
            if byte > best:
                best = byte
            pos = high.find(top, pos + 1)
            if pos < 0 or best == 254:
                return base + (best >> 1)

        # Retain the low bytes only where the high byte is maximal.
        keep = high.translate(bytes(top) + b'\xff' + bytes(255 - top))
        low = int.from_bytes(values[::2], 'little') & int.from_bytes(keep, 'little')
        candidates = low.to_bytes(len(high), 'little')
    else:
        candidates = values[::2]
    best = min(127, bound - base) * 2
    while best not in candidates:
        best -= 2
    return base + (best >> 1)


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
    # The single output file is closed and flushed. No other cleanup is
    # needed for this one-shot process. Errors above still propagate.
    os._exit(0)
