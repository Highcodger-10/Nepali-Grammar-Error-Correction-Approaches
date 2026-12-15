import difflib

START, KEEP, DELETE, MERGE = "$START", "$KEEP", "$DELETE", "$MERGE"
APPEND, REPLACE, SPLIT = "$APPEND_", "$REPLACE_", "$SPLIT_"
PUNCT = set("।॥?!,;:'\"’”‘“()[]{}.-–—")
MAX_PASSES = 5
MAX_BLOCK_CELLS = 2500
_JOIN = "\0"

def tokenize(sentence):
    tokens = []
    for word in sentence.split():
        lead, trail = [], []
        while word and word[0] in PUNCT:
            lead.append(word[0] + "@@")
            word = word[1:]
        while word and word[-1] in PUNCT:
            trail.insert(0, "@@" + word[-1])
            word = word[:-1]
        if not word:
            if trail:
                trail[0] = trail[0][2:]
            elif lead:
                lead[-1] = lead[-1][:-2]
        tokens += lead + ([word] if word else []) + trail
    return tokens


def detokenize(tokens):
    return " ".join(tokens).replace(" @@", "").replace("@@ ", "")


def _suffix_tag(a, b):
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    return f"$SUF_{a[p:]}_{b[p:]}" if p else None


def _substr_tag(a, b):
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    a0, a1, b0, b1 = p, len(a) - s, p, len(b) - s
    while True:
        old = a[a0:a1]
        if old and a.count(old) == 1:
            return f"$SUB_{old}_{b[b0:b1]}"
        if a0 > 0:
            a0, b0 = a0 - 1, b0 - 1
        elif a1 < len(a):
            a1, b1 = a1 + 1, b1 + 1
        else:
            return None


# to apply the word tag to a given token and return the modified token based on the tag and the token itself.
def apply_word_tag(token, tag):
    if tag.startswith(REPLACE):
        return tag[len(REPLACE):]
    kind, old, new = (tag.split("_", 2) + ["", ""])[:3]
    if kind == "$SUF" and token.endswith(old) and len(token) > len(old):
        return token[: len(token) - len(old)] + new
    if kind == "$SUB" and old and token.count(old) == 1:
        return token.replace(old, new)
    return None


def replace_candidates(a, b):
    out = []
    if "_" not in a and "_" not in b:
        for tag in (_suffix_tag(a, b), _substr_tag(a, b)):
            if tag and tag not in out and apply_word_tag(a, tag) == b:
                out.append(tag)
    out.append(REPLACE + b)
    return out


def make_chooser(counts=None):
    if not counts:
        return lambda candidates: candidates[0]
    return lambda candidates: max(candidates, key=lambda tag: counts.get(tag, 0))


def _sub_cost(a, b):
    if a == b:
        return 0.0
    if a.replace("@@", "") == b.replace("@@", ""):
        return 0.5
    return 1.0 + 0.9 * (1.0 - difflib.SequenceMatcher(None, a, b, autojunk=False).ratio())


def _block_ops(a, b):
    n, m = len(a), len(b)
    if (n + 1) * (m + 1) > MAX_BLOCK_CELLS:
        ops = [(k, ("sub", a[k], b[k])) for k in range(min(n, m))]
        ops += [(k, ("del",)) for k in range(m, n)]
        ops += [(n, ("ins", b[k])) for k in range(n, m)]
        return ops
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0

    def relax(i, j, ni, nj, c, op):
        if c < cost[ni][nj] - 1e-9:
            cost[ni][nj] = c
            back[ni][nj] = (i, j, op)

    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            if i < n:
                relax(i, j, i + 1, j, c + 1.0, ("del",))
            if j < m:
                relax(i, j, i, j + 1, c + 1.0, ("ins", b[j]))
            if i < n and j < m:
                relax(i, j, i + 1, j + 1, c + _sub_cost(a[i], b[j]), ("sub", a[i], b[j]))
            if j < m and "@@" not in b[j]:
                for k in range(2, min(4, n - i) + 1):
                    if "".join(a[i : i + k]) == b[j]:
                        relax(i, j, i + k, j + 1, c + 1.0, ("merge", k))
                if i + 2 <= n and "@@" not in a[i] and "@@" not in a[i + 1]:
                    if b[j].startswith(a[i]) and len(b[j]) > len(a[i]):
                        rest = b[j][len(a[i]) :]
                        if rest != a[i + 1]:
                            cost_rest = 0.5 + _sub_cost(a[i + 1], rest)
                            relax(i, j, i + 2, j + 1, c + cost_rest, ("merge_sub", a[i + 1], rest))
            if i < n and j + 2 <= m and "@@" not in a[i] and "@@" not in b[j] + b[j + 1]:
                if b[j] and b[j + 1] and a[i] == b[j] + b[j + 1]:
                    relax(i, j, i + 1, j + 2, c + 1.0, ("split", b[j + 1]))
    ops, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj, op = back[i][j]
        ops.append((pi, op))
        i, j = pi, pj
    return ops[::-1]


def _lcs_blocks(a, b):
    p = 0
    while p < len(a) and p < len(b) and a[p] == b[p]:
        p += 1
    s = 0
    while s < len(a) - p and s < len(b) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    A, B = a[p : len(a) - s], b[p : len(b) - s]
    n, m = len(A), len(B)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below, x = table[i], table[i + 1], A[i]
        for j in range(m - 1, -1, -1):
            if x == B[j]:
                row[j] = below[j + 1] + 1
            else:
                row[j] = below[j] if below[j] >= row[j + 1] else row[j + 1]
    blocks, i, j, i0, j0 = [], 0, 0, 0, 0
    while i < n and j < m:
        if A[i] == B[j]:
            if (i0, j0) != (i, j):
                blocks.append((p + i0, p + i, p + j0, p + j))
            i, j = i + 1, j + 1
            i0, j0 = i, j
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    if (i0, j0) != (n, m):
        blocks.append((p + i0, p + n, p + j0, p + m))
    return blocks


def _difflib_blocks(a, b):
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal"]


def _slots(src, tgt, blocks):
    slots = [[] for _ in range(len(src) + 1)]
    for i1, i2, j1, j2 in blocks:
        if j1 == j2:
            for i in range(i1, i2):
                slots[i + 1].append(DELETE)
        elif i1 == i2:
            for j in range(j1, j2):
                slots[i1].append(APPEND + tgt[j])
        else:
            for p, block_op in _block_ops(src[i1:i2], tgt[j1:j2]):
                kind, here = block_op[0], i1 + p
                if kind == "del":
                    slots[here + 1].append(DELETE)
                elif kind == "ins":
                    slots[here].append(APPEND + block_op[1])
                elif kind == "sub" and block_op[1] != block_op[2]:
                    slots[here + 1].append((block_op[1], block_op[2]))
                elif kind == "merge":
                    for q in range(block_op[1] - 1):
                        slots[here + 1 + q].append(MERGE)
                elif kind == "merge_sub":
                    slots[here + 1].append(MERGE)
                    slots[here + 2].append((block_op[1], block_op[2]))
                elif kind == "split":
                    slots[here + 1].append(SPLIT + block_op[1])
    return slots


def align(src, tgt, choose=None):
    choose = choose or make_chooser()
    blocks = _difflib_blocks(src, tgt)
    slots = _slots(src, tgt, blocks)
    lcs = _lcs_blocks(src, tgt)
    if lcs != blocks:
        other = _slots(src, tgt, lcs)
        if sum(map(len, other)) < sum(map(len, slots)):
            slots = other
    return [[choose(replace_candidates(*t)) if isinstance(t, tuple) else t for t in slot] for slot in slots]


def apply_tags(tokens, tags):
    out = []
    if tags[0].startswith(APPEND):
        out.append(tags[0][len(APPEND) :])
    for token, tag in zip(tokens, tags[1:]):
        if tag == KEEP:
            out.append(token)
        elif tag == DELETE:
            continue
        elif tag == MERGE:
            out += [token, _JOIN]
        elif tag.startswith(APPEND):
            out += [token, tag[len(APPEND) :]]
        elif tag.startswith(SPLIT):
            ending = tag[len(SPLIT) :]
            if token.endswith(ending) and len(token) > len(ending):
                out += [token[: -len(ending)], ending]
            else:
                out.append(token)
        else:
            new = apply_word_tag(token, tag)
            out.append(token if new is None else new)
    result, join = [], False
    for x in out:
        if x == _JOIN:
            join = True
            continue
        if join and result and "@@" not in result[-1] and "@@" not in x:
            result[-1] += x
        else:
            result.append(x)
        join = False
    return result


def tag_passes(src, tgt, choose=None, max_passes=MAX_PASSES):
    examples, current = [], src
    while True:
        tags = [slot[0] if slot else KEEP for slot in align(current, tgt, choose)]
        examples.append((current, tags))
        after = apply_tags(current, tags)
        if after == tgt:
            return examples, True
        if after == current or len(examples) == max_passes:
            return examples, False
        current = after
