import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

print("Loading notebook...")
with open('notebooks/02_feature_engineering.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')

print("Executing notebook cells...")
ep.preprocess(nb, {'metadata': {'path': 'notebooks/'}})

print("Saving executed notebook...")
with open('notebooks/02_feature_engineering.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("Done!")
