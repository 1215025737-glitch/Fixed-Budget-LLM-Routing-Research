from pathlib import Path
import importlib
import json
import pickle
import numpy as np
import pandas as pd

ALLOWED = {
    ('pandas.core.frame','DataFrame'),
    ('pandas.core.internals.managers','BlockManager'),
    ('pandas._libs.internals','_unpickle_block'),
    ('numpy.core.multiarray','_reconstruct'),
    ('numpy','ndarray'), ('numpy','dtype'),
    ('builtins','slice'),
    ('numpy.core.numeric','_frombuffer'),
    ('pandas.core.indexes.base','_new_Index'),
    ('pandas.core.indexes.base','Index'),
    ('pandas.core.indexes.range','RangeIndex'),
}
class RestrictedFrameLoader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module,name) not in ALLOWED:
            raise pickle.UnpicklingError(f'Unsupported global: {module}.{name}')
        return getattr(importlib.import_module(module),name)

def load_frame(path='routerbench_0shot.pkl'):
    with Path(path).open('rb') as f:
        return RestrictedFrameLoader(f).load()

def main():
    d=load_frame()
    assert isinstance(d,pd.DataFrame)
    report={'shape':d.shape,'columns':list(map(str,d.columns)),'dtypes':{str(k):str(v) for k,v in d.dtypes.items()},'nulls':{str(k):int(v) for k,v in d.isna().sum().items()},'memory_mb':float(d.memory_usage(deep=True).sum()/1024**2),'sample':[]}
    for _,row in d.head(2).iterrows():
        report['sample'].append({str(k):{'type':type(v).__name__,'preview':repr(v)[:350]} for k,v in row.items()})
    for col in d.columns:
        s=d[col]
        if pd.api.types.is_numeric_dtype(s):
            report.setdefault('numeric',{})[str(col)]={'min':float(s.min()),'max':float(s.max()),'mean':float(s.mean()),'unique_count':int(s.nunique())}
        elif s.map(lambda x:isinstance(x,str)).all():
            unique=s.nunique()
            if unique<200:
                report.setdefault('categories',{})[str(col)]={str(k):int(v) for k,v in s.value_counts().items()}
    target=Path("routerbench_profile.json")
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
