"""Aggregate approximate within-contract interaction signals at source level."""
import numpy as np

from scripts_b.call_graph_features import EXTRA_NAMES, feature_rows
from scripts_b.source_structure import FEATURE_NAMES as SOURCE_NAMES, features

FEATURE_NAMES = tuple(SOURCE_NAMES) + tuple('sum_' + name for name in EXTRA_NAMES)


def source_features(source: bytes):
    base = features(source.decode('utf-8', 'replace'))
    rows = feature_rows(source)
    extra = (np.stack([vector[len(SOURCE_NAMES):] for _, vector in rows]).sum(axis=0)
             if rows else np.zeros(len(EXTRA_NAMES), dtype=np.float32))
    return np.r_[base, extra].astype(np.float32)
