"""Read contract identifiers as text, never through numeric inference."""
import pandas as pd


def read_contract_csv(path, **kwargs):
    # Hex addresses may resemble scientific notation. Besides losing leading
    # zeros, inference can crash the pandas 2.3.3 Linux C parser (pandas #63650).
    # dtype keys absent from a particular CSV are ignored by pandas.
    text_columns = dict.fromkeys(
        ['id', 'address', 'group', 'fp_bytecode', 'fp_runtime', 'cgt_bytecode'], str
    )
    text_columns.update(kwargs.pop('dtype', {}) or {})
    return pd.read_csv(path, dtype=text_columns, **kwargs)
