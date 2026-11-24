"""
Here is an example on how to use SCON.
The synthetic dataframe creates a pandas dataframe where:
- There are 100 features. Each feature is a pseudo random series of integers, from 0 to 9
- The label is calculated as a non-linear combination of just 5 features
"""


import numpy as np
import pandas as pd
from fvcon.scon import SCONfit


#--------------------------------------------------
# Synthetic DataFrame
#--------------------------------------------------

N_FEATURES = 100
N_TRAIN = 50_000
N_TEST = 10_000
SEED = 42

def make_dataset(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    X = rng.integers(0, 10, size=(n_rows, N_FEATURES))  # values in [0, 99]
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, N_FEATURES + 1)])
    df["label"] = (3 * df.x9 + df.x23 ** 2 + df.x34 ** 3 + df.x45 * df.x57) // 20
    return df

rng = np.random.default_rng(SEED)
train_df = make_dataset(N_TRAIN, rng)
test_df = make_dataset(N_TEST, rng)

#--------------------------------------------------
# Examples
#--------------------------------------------------

class example:
    def __init__(self):
        self.df_train = train_df
        self.output_dir = "scon_output"
        self.label = "label"
        self.resolution = 10
        self.apply_resolution_to_ints = False
        self.layers = 3
        self.output_function = "mode"
        self.model = "SCON5"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = example()
training = SCONfit(ui)
training.run()