import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


@pytest.fixture
def adata():
    x = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 3.0],
                [2.0, 2.0, 0.0],
                [0.0, 3.0, 1.0],
                [4.0, 0.0, 2.0],
                [1.0, 1.0, 1.0],
            ]
        )
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(["A", "A", "B", "B", "C", "C"]),
            "sample": ["s1", "s2", "s1", "s2", "s1", "s2"],
        },
        index=[f"c{i}" for i in range(6)],
    )
    data = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["G1", "G2", "G3"]))
    data.obsm["X_umap"] = np.arange(12, dtype=np.float32).reshape(6, 2)
    return data
