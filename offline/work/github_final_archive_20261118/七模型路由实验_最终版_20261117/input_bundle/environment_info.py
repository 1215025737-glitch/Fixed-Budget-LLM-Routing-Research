"""Collect reproducibility details without collecting credentials or environment variables."""
import contextlib
import importlib.metadata
import io
import json
import os
import platform
import sys


def collect_environment():
    import torch
    info = {
        'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
        'python_executable': sys.executable, 'os': platform.platform(),
        'machine': platform.machine(), 'processor': platform.processor(), 'logical_cpu_count': os.cpu_count(),
        'torch': str(torch.__version__), 'numpy': importlib.metadata.version('numpy'),
        'torch_build_cuda_version': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'assessment_device': 'cpu', 'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'mkldnn_available': torch.backends.mkldnn.is_available(),
        'mkldnn_enabled': torch.backends.mkldnn.enabled,
        'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled(),
        'torch_build_configuration': torch.__config__.show(),
        'captured_env_vars': False,
        'capture_note': 'Fresh-process defaults when run standalone. The smoke and same-machine evaluator explicitly set torch intra-op threads to 1 in their own process.',
    }
    try:
        import numpy as np
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            np.show_config()
        info['numpy_build_configuration'] = output.getvalue()
    except Exception as e:
        info['numpy_build_configuration'] = f'unavailable: {type(e).__name__}'
    return info


if __name__ == '__main__':
    print(json.dumps(collect_environment(), ensure_ascii=False, indent=2))
