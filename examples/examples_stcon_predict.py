"""
Initialize STCONpredict class with ui class, which must contain these attributes:
self.df_test --> The pandas dataframe for testing. The temporal data must be in ascending order
self.anag_dir --> The path of "CO_anag.csv", "CO_output_table.csv", "CO_model.csv"
self.replace_missing_predictions:
    "no" - Leave missing predictions empty
    "global" - Always substitute missing predictions with the train set global value
    "input1" - Where applicable, substitute missing predictions with input1, otherwise with the train set global value
self.save_table --> True to save the testing table, otherwise False
self.verbose --> True to keep messages, otherwise False
self.metrics_type --> "iterative", "final" or "no"
self.p_value_calculation --> True to calculate p_value in metrics, otherwise False

Here is an example on how to use STCON with a pseudo-random series made with a LCG (Linear Congruential Generator):
- The "lcg" function generates a LCG series
- Then the series is divided into its digits
- The label is a single digit value
"""


import pandas as pd
from fvcon.stcon import STCONpredict


#--------------------------------------------------
# Synthetic DataFrame
#--------------------------------------------------


def lcg(seed, n, a=25173, c=13849, m=65536):
    """
    Generate n outputs from a LCG.
    Returns the exact integer states x_t in [0, m-1].
    """
    x = seed
    out = []
    for _ in range(n):
        x = (a * x + c) % m
        out.append(x)
    return out


seed = 42  # any integer in [0, m-1]
lcg_outputs = lcg(seed, 40_000)
df = pd.DataFrame({'random_series': lcg_outputs})
# Pad each value to 10 digits, then split into individual digit columns
digits = df['random_series'].astype(str).str.zfill(10).apply(list)
digit_df = pd.DataFrame(digits.tolist(), columns=[str(i) for i in range(1, 11)]).astype("Int64")
df = digit_df
split = 20_000


#--------------------------------------------------
# Examples
#--------------------------------------------------


class LCG_SINGLE_DIGIT:
    def __init__(self):
        self.df_test = df[split:]
        self.anag_dir = "stcon_output"
        self.replace_missing_predictions = "input1"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = LCG_SINGLE_DIGIT()
training = STCONpredict(ui)
training.run()