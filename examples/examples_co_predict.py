"""
Initialize COpredict class with ui class, which must contain these attributes:
self.df_test --> The pandas dataframe for testing
self.anag_dir --> The path of "CO_anag.csv" and "CO_output_table.csv"
self.replace_missing_predictions --> True to replace missing predictions, False to leave them empty
self.save_table --> True to save the testing table, otherwise False
self.verbose --> True to keep messages, otherwise False

Here is an example on how to use CO.
The synthetic dataframe creates a pandas dataframe where:
- There are 5 features. Each feature is a pseudo random series of integers, from 0 to 9
- The label is calculated as a non-linear combination of the 5 features
"""


import numpy as np
import pandas as pd
from fvcon.co import COpredict


#--------------------------------------------------
# Synthetic DataFrame
#--------------------------------------------------

N_FEATURES = 5
N_TRAIN = 50_000
N_TEST = 10_000
SEED = 42

def make_dataset(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    X = rng.integers(0, 10, size=(n_rows, N_FEATURES))  # values in [0, 99]
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, N_FEATURES + 1)])
    df["label"] = (3 * df.x1 + df.x2 ** 2 + df.x3 ** 3 + df.x4 * df.x5) // 20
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
        self.anag_dir = "co_output"
        self.replace_missing_predictions = True
        self.save_table = True
        self.verbose = True


ui = example()
training = COpredict(ui)
training.run()