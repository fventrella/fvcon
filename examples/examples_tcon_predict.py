"""
Initialize TCONpredict class with ui class, which must contain these attributes:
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

Here are some examples on how to use TCON with a pseudo-random series made with a LCG (Linear Congruential Generator):
- The "lcg" function generates a LCG series.
- The "binned_lcg" function generates a binned LCG series.
"""


import pandas as pd
from fvcon.tcon import TCONpredict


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


def binned_lcg(seed, n, num_bins=30, a=25173, c=13849, m=65536):
    """
    Generate n LCG outputs and return their equal-width bin indices.
    Parameters
    ----------
    seed     : int  Initial state, in [0, m-1].
    n        : int  Number of outputs to generate.
    num_bins : int  Number of equal-width bins, in [1, m].
    a, c, m  : int  LCG parameters (default: Knuth 16-bit).
    Returns
    -------
    list[int]  Bin indices in [0, num_bins-1], one per LCG output.
    """
    if not (1 <= num_bins <= m):
        raise ValueError(f"num_bins must be in [1, {m}]")
    x = seed
    indices = []
    for _ in range(n):
        x = (a * x + c) % m
        indices.append((x * num_bins) // m)  # exact integer arithmetic
    return indices


#--------------------------------------------------
# Examples
#--------------------------------------------------


class BINNED_LCG:
    def __init__(self):
        seed = 42  # any integer in [0, m-1]
        lcg_outputs = binned_lcg(seed, 40_000)
        split = int(20_000)  # Train/test split
        y_train, y_test = lcg_outputs[:split], lcg_outputs[split:]
        self.df_test = pd.DataFrame({"random_series": y_test})
        self.anag_dir = "tcon_output"
        self.replace_missing_predictions = "input1"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


class LCG:
    def __init__(self):
        seed = 42  # any integer in [0, m-1]
        lcg_outputs = lcg(seed, 40_000)
        split = int(20_000)  # Train/test split
        y_train, y_test = lcg_outputs[:split], lcg_outputs[split:]
        self.df_test = pd.DataFrame({"random_series": y_test})
        self.anag_dir = "tcon_output"
        self.replace_missing_predictions = "input1"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = BINNED_LCG()
training = TCONpredict(ui)
training.run()