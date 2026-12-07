from .common import as_sorted, item_counts, min_count, to_frozen


class Node:
    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children, self.link = item, 0, parent, {}, None


def build_tree(weighted, order, need):
    root, header = Node(None, None), {}
    for items, w in weighted:
        node = root
        for item in sorted((i for i in items if i in order), key=order.get):
            child = node.children.get(item)
            if child is None:
                child = Node(item, node)
                node.children[item] = child
                child.link = header.get(item)
                header[item] = child
            child.count += w
            node = child
    return root, header


def grow(header, order, need, suffix, result):
    for item in sorted(header, key=lambda i: -order[i]):
        total, node, paths = 0, header[item], []
        while node:
            total += node.count
            path, p = [], node.parent
            while p is not None and p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                paths.append((path, node.count))
            node = node.link
        new = suffix + (item,)
        result[tuple(sorted(new))] = total
        counts = {}
        for path, w in paths:
            for i in path:
                counts[i] = counts.get(i, 0) + w
        keep = {i: c for i, c in counts.items() if c >= need}
        if keep:
            sub_order = {i: r for r, i in enumerate(sorted(keep, key=lambda i: (-keep[i], i)))}
            _, sub_header = build_tree(paths, sub_order, need)
            grow(sub_header, sub_order, need, new, result)


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    need = min_count(len(txs), min_support)
    counts = {i: c for i, c in item_counts(txs).items() if c >= need}
    order = {i: r for r, i in enumerate(sorted(counts, key=lambda i: (-counts[i], i)))}
    _, header = build_tree([(t, 1) for t in txs], order, need)
    result = {}
    grow(header, order, need, (), result)
    return to_frozen(result), {"candidates": 0, "passes": 2, "tree_items": len(header)}
