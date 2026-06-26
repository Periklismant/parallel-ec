import numpy as np
from sys import argv

file = argv[1]
data = np.load(file, allow_pickle=True)

for key in data.files:
    val = data[key]
    if isinstance(val, np.ndarray) and val.dtype != object:
        print(key, val.shape, val.dtype)
    else:
        print(key, type(val), repr(val)[:100])

