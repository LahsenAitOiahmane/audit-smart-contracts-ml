import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts_b.inference import parse_input, predict_hybrid, load_checkpoint, predict_single

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('verify', ROOT / 'scripts/12_verify_repository.py')
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def test_parser_matches_training_without_push_operands():
    assert parse_input('push1 0x80 PUSH1 40 MSTORE STOP') == ['PUSH1', 'PUSH1', 'MSTORE', 'STOP']
    assert parse_input('608060405200', 'bytecode') == ['PUSH1', 'PUSH1', 'MSTORE', 'STOP']


@pytest.mark.parametrize('text,fmt', [('', 'opcodes'), ('0x123', 'bytecode'), ('xyz', 'bytecode'), ('<script>', 'opcodes')])
def test_reject_invalid_input(text, fmt):
    with pytest.raises(ValueError):
        parse_input(text, fmt)


@pytest.mark.parametrize('task', ['reentrance', 'multilabel'])
def test_real_checkpoints(task):
    ckpt, model = load_checkpoint(ROOT / f'models/bilstm_{task}.pt')
    result = predict_single(ckpt, model, ['PUSH1', 'MSTORE', 'STOP'])
    assert set(result['scores']) == set(result['thresholds'])
    assert all(0 <= p <= 1 for p in result['scores'].values())


def test_hybrid_uses_binary_probability_and_own_threshold():
    class Scaler:
        def transform(self, x):
            return x
    class Model:
        def predict_proba(self, x):
            assert x[0, 0] == .2
            return np.array([[.6, .4]])
    bundle = {'static_cols_hors_reentrance': ['n_arithm'], 'static_scaler_hors_reentrance': Scaler(),
              'model_hors_reentrance': Model(), 'threshold_hors_reentrance': .31}
    assert predict_hybrid(bundle, {'scores': {'reentrance': .2}}, {'n_arithm': 0})['signal']


@pytest.mark.parametrize('column,value', [('p_reentrance', np.inf), ('temps_inference_s', -1), ('temps_inference_s', np.nan)])
def test_prediction_contract_rejects_invalid_values(column, value):
    split = pd.DataFrame({'id': ['a']})
    pred = pd.DataFrame({'id': ['a'], 'p_reentrance': [.5], 'temps_inference_s': [0.]})
    pred.loc[0, column] = value
    with pytest.raises(ValueError):
        verify.validate_predictions(pred, split, ['p_reentrance'])


def test_demo_actual_analysis():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
    app.text_area[0].set_value('PUSH1 0x80 PUSH1 0x40 MSTORE STOP')
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe) == 2
    assert not app.error


def test_demo_hybrid_actual_analysis():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
    app.checkbox[0].check().run()
    app.text_area[0].set_value('PUSH1 0x80 PUSH1 0x40 MSTORE STOP')
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.json) == 1


def test_prediction_contract_rejects_reordered_or_duplicate_ids():
    split = pd.DataFrame({'id': ['a', 'b']})
    for ids in (['b', 'a'], ['a', 'a']):
        pred = pd.DataFrame({'id': ids, 'p_reentrance': [.2, .3], 'temps_inference_s': [0., 0.]})
        with pytest.raises(ValueError):
            verify.validate_predictions(pred, split, ['p_reentrance'])



def test_fast_opcode_names_match_original_decoder():
    import pyevmasm
    from scripts_b.opcodes import opcode_names
    rng = np.random.default_rng(42)
    cases = [bytes([i]) for i in range(256)]
    cases += [rng.bytes(n) for n in range(1, 2000, 7)]
    for raw in cases:
        assert opcode_names(raw) == [ins.name for ins in pyevmasm.disassemble_all(raw)]
