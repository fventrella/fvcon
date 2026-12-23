"""
Initialize SCONpredict class with ui class, which must contain these attributes:
self.df_test --> The pandas dataframe for testing
self.anag_dir --> The path of "CO_anag.csv", "CO_output_table.csv", "CO_model.csv"
self.replace_missing_predictions:
    "no" - Leave missing predictions empty
    "global" - Always substitute missing predictions with the train set global value
    "input1" - Where applicable, substitute missing predictions with input1, otherwise with the train set global value
self.save_table --> True to save the testing table, otherwise False
self.verbose --> True to keep messages, otherwise False
self.metrics_type --> "iterative", "final" or "no"
self.p_value_calculation --> True to calculate p_value in metrics, otherwise False

Here is an example on how to use SCON.
The synthetic dataframe creates a pandas dataframe where:
- There are 100 features. Each feature is a pseudo random series of integers, from 0 to 9
- The label is calculated as a non-linear combination of just 5 features
"""


import numpy as np
import pandas as pd
from fvcon.scon import SCONpredict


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
        self.df_test = test_df
        self.anag_dir = "scon_output"
        self.replace_missing_predictions = "input1"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = example()
training = SCONpredict(ui)
training.run()