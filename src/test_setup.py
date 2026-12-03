
import torch
import numpy as np
import pandas as pd
import sklearn
import fastapi
import streamlit

print("OpsMind AI Environment Check")
print("--------------------------------")

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("FastAPI:", fastapi.__version__)
print("Streamlit:", streamlit.__version__)

print("--------------------------------")

# Check PyTorch tensor
x = torch.tensor([1, 2, 3])

print("PyTorch Tensor:", x)

# Check Apple Silicon GPU support
if torch.backends.mps.is_available():
    print("Apple GPU: Available (MPS)")
else:
    print("Apple GPU: Not available, using CPU")

print("--------------------------------")
print("Environment setup successful!")
