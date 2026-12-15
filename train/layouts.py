"""Группы одинаковых планировок, как в EDA (раздел 6), по которым сделано деление data/split.csv: одинаковое число
помещений без балконов и лоджий, отсортированные площади отличаются не больше TOL м², плюс побайтно одинаковые картинки;
группы собираются по цепочке (связные компоненты) по всем чертежам набора v3.
usage: python layouts.py <dataset v3> <out layouts.json>  ->  {номер группы: [коды чертежей]}"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TOL = 0.2


def main():
    dataset, out = Path(sys.argv[1]), Path(sys.argv[2])
    labels = [json.loads(p.read_text()) for p in sorted((dataset / "labels").glob("*.json"))]
    codes = [d["code"] for d in labels]
    vectors = [np.array(sorted(r["area_m2"] for r in d["rooms"] if r["kind"] not in ("b", "l"))) for d in labels]
    md5 = [hashlib.md5((dataset / "images" / f"{c}.png").read_bytes()).hexdigest() for c in codes]
    pairs = [(i, i) for i in range(len(codes))]
    by_n, by_md5 = {}, {}
    for i, v in enumerate(vectors):
        by_n.setdefault(len(v), []).append(i)
        by_md5.setdefault(md5[i], []).append(i)
    for idx in by_n.values():
        v = np.array([vectors[i] for i in idx])
        near = np.abs(v[:, None] - v[None]).max(axis=2) <= TOL if v.size else np.ones((len(idx), len(idx)), bool)
        pairs += [(idx[a], idx[b]) for a, b in zip(*np.nonzero(near), strict=True)]
    for idx in by_md5.values():
        pairs += [(idx[0], j) for j in idx]
    rows, cols = zip(*pairs, strict=True)
    graph = coo_matrix((np.ones(len(pairs)), (rows, cols)), shape=(len(codes), len(codes)))
    groups = connected_components(graph, directed=False)[1]
    result = {}
    for c, g in zip(codes, groups, strict=True):
        result.setdefault(str(int(g)), []).append(c)
    out.write_text(json.dumps(result, ensure_ascii=False))
    print(f"чертежей {len(codes)}, планировок {len(result)}")


if __name__ == "__main__":
    main()
