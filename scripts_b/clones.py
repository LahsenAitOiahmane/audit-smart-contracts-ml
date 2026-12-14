"""Clone heuristics fixed before evaluation; LSH candidates verified with Jaccard."""
import hashlib
from io import BytesIO
import numpy as np
from datasketch import MinHash, MinHashLSH

SHINGLE_SIZE = 8
NUM_PERM = 128
LSH_THRESHOLD = .8
JACCARD_THRESHOLD = .9
MINHASH_SEED = 42


def strip_metadata(raw):
    """Remove only a complete trailing Solidity CBOR map with a known metadata key."""
    if len(raw) < 3:
        return raw, False
    size = int.from_bytes(raw[-2:], 'big')
    if size == 0 or size + 2 > len(raw):
        return raw, False
    import cbor2
    payload = raw[-size - 2:-2]
    if not payload or payload[0] >> 5 != 5:
        return raw, False
    stream = BytesIO(payload)
    try:
        value = cbor2.CBORDecoder(stream).decode()
    except (cbor2.CBORDecodeError, ValueError, EOFError, TypeError):
        return raw, False
    if stream.tell() != len(payload) or not isinstance(value, dict):
        return raw, False
    if not set(value).intersection({'solc', 'ipfs', 'bzzr0', 'bzzr1'}):
        return raw, False
    return raw[:-size - 2], True


def shingles(tokens, width=SHINGLE_SIZE):
    if not tokens:
        raise ValueError('Cannot fingerprint an empty instruction sequence')
    windows = (tokens[i:i + width] for i in range(max(1, len(tokens) - width + 1)))
    values = [int.from_bytes(hashlib.blake2b(' '.join(w).encode(), digest_size=8).digest(), 'big') for w in windows]
    return np.unique(np.array(values, dtype=np.uint64))


def signature(values):
    m = MinHash(num_perm=NUM_PERM, seed=MINHASH_SEED)
    m.update_batch([int(v).to_bytes(8, 'big') for v in values])
    return m


def similarity(a, b):
    if min(len(a), len(b)) / max(len(a), len(b)) < JACCARD_THRESHOLD:
        return 0.
    common = len(np.intersect1d(a, b, assume_unique=True))
    return common / (len(a) + len(b) - common)


class CloneIndex:
    def __init__(self):
        self.lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
        self.values = {}
        self.signatures = {}
        self.exact = {}

    def matches(self, values):
        m = signature(values)
        exact_hash = hashlib.sha256(values.tobytes()).hexdigest()
        candidates = set(self.lsh.query(m)) | set(self.exact.get(exact_hash, []))
        matches = []
        for key in sorted(candidates):
            score = similarity(values, self.values[key])
            if score >= JACCARD_THRESHOLD:
                matches.append((key, score))
        return matches, m, exact_hash

    def insert(self, key, values, m=None, exact_hash=None):
        m = m or signature(values)
        exact_hash = exact_hash or hashlib.sha256(values.tobytes()).hexdigest()
        self.lsh.insert(key, m)
        self.values[key] = values
        self.signatures[key] = m.hashvalues.copy()
        self.exact.setdefault(exact_hash, []).append(key)

    def save(self, path):
        keys = sorted(self.values)
        lengths = np.array([len(self.values[k]) for k in keys], dtype=np.int64)
        np.savez_compressed(path, ids=np.array(keys), offsets=np.r_[0, np.cumsum(lengths)],
                            values=np.concatenate([self.values[k] for k in keys]),
                            signatures=np.stack([self.signatures[k] for k in keys]))

    @classmethod
    def load(cls, path):
        index = cls()
        with np.load(path, allow_pickle=False) as data:
            # NpzFile decompresses an array on every access: materialize once.
            keys, offsets = data['ids'], data['offsets']
            flat_values, signatures = data['values'], data['signatures']
            for i, key in enumerate(keys):
                values = flat_values[offsets[i]:offsets[i + 1]].copy()
                m = MinHash(num_perm=NUM_PERM, seed=MINHASH_SEED, hashvalues=signatures[i])
                index.insert(str(key), values, m)
        return index
