"""
Initialize SCONfit class with ui class, which must contain these attributes:
self.df_train --> The pandas dataframe for training
self.output_dir --> The path of the output directory
self.label --> The name of the field which contains the label
self.resolution --> The integer value of resolution (at least 1)
self.apply_resolution_to_ints --> True if resolution is applied to ints, otherwise False
self.layers --> The layers number (at least 2). Requested only for SCON6 and SCON5 models
self.output_function --> The output function (mean, median or mode)
self.save_table --> True to save the training table, otherwise False
self.verbose --> True to keep messages, otherwise False
self.metrics_type --> "iterative", "final" or "no"
self.p_value_calculation --> True to calculate p_value in metrics, otherwise False
self.model --> The chosen model (SCON6, SCON5, SCON3P or SCON4P)
    SCON6 - Space CON model, wide, sequential, hierarchical
    SCON5 - Space CON model, wide, sequential, non-hierarchical
    SCON3P - Space CON model, wide, parallelizable, hierarchical, non-redundant
    SCON4P - Space CON model, wide, parallelizable, hierarchical, redundant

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