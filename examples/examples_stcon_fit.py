"""
An example on how to use STCON with a pseudo-random series made with a LCG (Linear Congruential Generator):
- The "lcg" function generates a LCG series
- Then the series is divided into its digits
- The label is a single digit value
"""


import pandas as pd
from fvcon.stcon import STCONfit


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
        self.df_train = df[:split]
        self.output_dir = "stcon_output"
        self.label = "10"
        self.resolution = 30
        self.apply_resolution_to_ints = False
        self.include_label_in_features = True
        self.time_window = 500
        self.layers = 3
        self.output_function = "mode"
        self.model = "STCON5"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = LCG_SINGLE_DIGIT()
training = STCONfit(ui)
training.run()