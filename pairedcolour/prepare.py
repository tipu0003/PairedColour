"""Verify the US3M archive, screen for repeat records and generate the original folds."""
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import WORK, CACHE, OUTPUT, WEIGHTS


SPLIT_SHA = "15542701059c39bc79cf708bce69dc0b670b83accdc020deea43016a32f28b09"
INPUTS = {
    WORK / "us3m.zip": "53999ca5ce290e0a9181a983b8db506072fee3bb63dc90915ec220aee10eee00",
    WEIGHTS / "conv.pth": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
    WEIGHTS / "dino.pth": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    WEIGHTS / "r18.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
}


def verify_inputs():
    for path, digest in INPUTS.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected file version or incomplete download: {path}")


def rotations(cases):
    """Use workbook order at each outer split, including when fitting the network."""
    d = cases[["case", "y"]].reset_index(drop=True)
    assert len(d) == d.case.nunique() == 246
    assert set(d.y) == {0, 1} and d.y.sum() == 103
    parts = []
    outer = StratifiedKFold(5, shuffle=True, random_state=90314)
    for j, (dev, test) in enumerate(outer.split(d, d.y)):
        train, val = train_test_split(dev, test_size=25, random_state=50221 + j,
                                      stratify=d.y.values[dev])
        part = d.assign(outer=j, subset="train", inner=-1)
        part.loc[val, "subset"] = "validation"
        part.loc[test, "subset"] = "test"
        splitter = StratifiedKFold(5, shuffle=True, random_state=2514 + j)
        for k, (_, held) in enumerate(splitter.split(train, d.y.values[train])):
            part.loc[train[held], "inner"] = k
        parts.append(part)
    s = pd.concat(parts, ignore_index=True)
    assert (s[s.subset == "test"].case.value_counts() == 1).all()
    assert s[s.subset == "test"].case.nunique() == 246
    return s


def check_rotations(s):
    digest = hashlib.sha256(s.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    if digest != SPLIT_SHA:
        raise ValueError("Case order, labels or folds differ from the archived study")


def decode(archive, path):
    import cv2
    x = cv2.imdecode(np.frombuffer(archive.read(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError("US3M archive contains an unreadable image")
    return x


def inventory(archive):
    import cv2
    rows, signatures, traces, hashes = [], [], [], []
    book = pd.read_excel(io.BytesIO(archive.read("BD3M.xlsx")))
    assert len(book) == 248
    for i, y in book.values:
        folder = f"US3M/US3M/BD3M/{int(i)}/"
        files = sorted(name for name in archive.namelist()
                       if name.startswith(folder) and name.endswith(".jpg"))
        assert files
        for path in files:
            x = decode(archive, path)
            gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            z = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype("float32")
            v = cv2.dct(z)[:8, :8].ravel()[1:]
            bits = np.packbits(v > np.median(v)).tobytes()
            signatures.append(int.from_bytes(bits, "big"))
            a = z.ravel() - z.mean()
            traces.append(a / (np.linalg.norm(a) + 1e-6))
            hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
            rows.append((f"US3M_{int(i)}", int(y), Path(path).name[0], path))

    d = pd.DataFrame(rows, columns=["case", "y", "mod", "path"])
    signatures = np.asarray(signatures, dtype=np.uint64)
    traces = np.stack(traces)
    excluded, repeats, pairs = set(), set(), []
    for i in range(len(d)):
        candidates = np.flatnonzero(np.bitwise_count(signatures[:i] ^ signatures[i]) <= 8)
        for j in candidates:
            correlation = float(traces[j] @ traces[i])
            exact = hashes[j] == hashes[i]
            if not exact and correlation < 0.965:
                continue
            first, second = rows[j], rows[i]
            if first[0] == second[0]:
                if exact and first[2] == second[2]:
                    repeats.add(i)
            elif first[1] != second[1]:
                excluded.update([first[0], second[0]])
            else:
                excluded.add(second[0])
            pairs.append((j, i, correlation, exact))
    pd.DataFrame(pairs, columns=["frame_a", "frame_b", "correlation", "exact"]).to_csv(
        OUTPUT / "overlap.csv", index=False
    )
    d = d[~d.case.isin(excluded) & ~d.index.isin(repeats)].reset_index(drop=True)
    assert len(d) == 1520 and set(d["mod"]) == set("BDE")
    assert d.groupby("case")["mod"].nunique().eq(3).all()
    return d


def main():
    import cv2
    cv2.setNumThreads(1)
    verify_inputs()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(WORK / "us3m.zip") as archive:
        d = inventory(archive)
        s = rotations(d.drop_duplicates("case"))
        check_rotations(s)
        s.to_csv(OUTPUT / "rotations.csv", index=False)
        d.to_csv(CACHE / "manifest.csv", index=False)
        images = np.lib.format.open_memmap(
            CACHE / "images.npy", "w+", dtype="uint8", shape=(len(d), 392, 392, 3)
        )
        for i, path in enumerate(d.path):
            x = cv2.resize(decode(archive, path), (392, 392), interpolation=cv2.INTER_AREA)
            images[i] = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        images.flush()
    print("Verified input hashes, 1,520 images, 246 cases and five outer partitions.")


if __name__ == "__main__":
    main()
