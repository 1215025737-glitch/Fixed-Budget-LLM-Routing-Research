import io
import pickle
import zlib

from joblib.numpy_pickle import NumpyUnpickler

_ALLOWED = {
    ("sklearn.feature_extraction.text", "TfidfVectorizer"),
    ("sklearn.feature_extraction.text", "TfidfTransformer"),
    ("sklearn.preprocessing._data", "StandardScaler"),
    ("sklearn.linear_model._logistic", "LogisticRegression"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "dtype"), ("numpy", "ndarray"), ("numpy", "float64"),
    ("numpy.core.multiarray", "scalar"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("scipy.sparse._csr", "csr_matrix"), ("scipy.sparse._csr", "csr_array"),
    ("builtins", "slice"), ("builtins", "set"),
}

class PredictorUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        module = module.replace("numpy._core.", "numpy.core.", 1)
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"Unexpected predictor object: {module}.{name}")
        return super().find_class(module, name)

def load_predictor(path):
    payload = io.BytesIO(zlib.decompress(path.read_bytes()))
    return PredictorUnpickler(str(path), payload).load()

