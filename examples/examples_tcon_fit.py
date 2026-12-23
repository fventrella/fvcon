"""
Initialize TCONfit class with ui class, which must contain these attributes:
self.df_train --> The pandas dataframe for training. The temporal data must be in ascending order
self.output_dir --> The path of the output directory
self.label --> The name of the field which contains the label
self.resolution --> The integer value of resolution (at least 1)
self.apply_resolution_to_label --> True if resolution is applied to the label, otherwise False
self.time_window --> The time window (at least 2). Requested only for TCON3P, TCON5 and TCON6 models
self.layers --> The layers number (at least 2). Not requested for TCON3P model
self.output_function --> The output function (mean, median or mode)
self.save_table --> True to save the training table, otherwise False
self.verbose --> True to keep messages, otherwise False
self.metrics_type --> "iterative", "final" or "no"
self.p_value_calculation --> True to calculate p_value in metrics, otherwise False
self.model --> The chosen model (e.g. "TCON1"):
    TCON1 - Time CON model, narrow, sequential, hierarchical, exponential time context
    TCON2 - Time CON model, narrow, sequential, hierarchical, polynomial time context
    TCON3 - Time CON model, narrow, sequential, non-hierarchical, linear time context
    TCON3I - Time CON model, narrow, sequential, non-hierarchical, inverted linear time context
    TCON3P - Time CON model, wide, parallel, hierarchical, non-redundant, linear time context
    TCON5 - Time CON model, wide, sequential, non-hierarchical, linear time context
    TCON6 - Time CON model, wide, sequential, hierarchical, linear time context

Here are some examples on how to use TCON with a pseudo-random series made with a LCG (Linear Congruential Generator):
- The "lcg" function generates a LCG series.
- The "binned_lcg" function generates a binned LCG series.
"""


import pandas as pd
from fvcon.tcon import TCONfit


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
        self.df_train = pd.DataFrame({"random_series": y_train})
        self.output_dir = "tcon_output"
        self.label = "random_series"
        self.resolution = 30
        self.apply_resolution_to_label = False
        self.time_window = 1000
        self.layers = 3
        self.output_function = "mode"
        self.model = "TCON5"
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
        self.df_train = pd.DataFrame({"random_series": y_train})
        self.output_dir = "tcon_output"
        self.label = "random_series"
        self.resolution = 20
        self.apply_resolution_to_label = True
        self.time_window = 1000
        self.layers = 3
        self.output_function = "median"
        self.model = "TCON5"
        self.save_table = True
        self.verbose = True
        self.metrics_type = "iterative"
        self.p_value_calculation = False


ui = BINNED_LCG()
training = TCONfit(ui)
training.run()