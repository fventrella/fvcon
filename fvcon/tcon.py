"""
Conditional Output (CO) is a simple, non-linear and non-parametric prediction model,
that predicts a label (numerical or categorical) on the basis of the classes of its features.
CO calculates the typical value (mean, median or mode) of the label for each class combination of all its features.
If the features are not categorical, they are quantized.

A Conditional Output Network (CON) is a network based on Conditional Output, where each node performs a label prediction
based on at most h inputs.

A Time Conditional Output Network (TCON) is a Conditional Output Network that takes into consideration only the
time dimension: a TCON forecasts a label based only on its present and past, without considering other features.

There are many ways to construct a TCON.
Here we have the following models, all with h=2 (at most 2 inputs for each CO):
TCON1 - Time CON model, narrow, sequential, hierarchical, exponential time context
TCON2 - Time CON model, narrow, sequential, hierarchical, polynomial time context
TCON3 - Time CON model, narrow, sequential, non-hierarchical, linear time context
TCON3I - Time CON model, narrow, sequential, non-hierarchical, inverted linear time context
TCON3P - Time CON model, wide, parallel, hierarchical, non-redundant, linear time context
TCON5 - Time CON model, wide, sequential, non-hierarchical, linear time context
TCON6 - Time CON model, wide, sequential, hierarchical, linear time context

Check the graphs at https://github.com/fventrella/fvcon/tree/main/docs to see the architecture of the various models.

Complete, runnable examples are at https://github.com/fventrella/fvcon/tree/main/examples.

Reference paper at https://doi.org/10.5281/zenodo.24942373.
"""

# Author: Francesco Ventrella

import numpy as np
import pandas as pd
import os
import csv
from collections import Counter
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score
from tqdm import tqdm
import time
from scipy import stats
import matplotlib.pyplot as plt


class TCONfit:
    """
    TCON - Fit
    """

    def __init__(self, ui):
        """
        Initialize this class with ui class, which must contain these attributes:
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
        """
        try:
            self.ui = ui
            self.df_train = ui.df_train.copy()
            self.output_dir = ui.output_dir
            self.label = ui.label
            self.resolution = ui.resolution
            self.apply_resolution_to_label = ui.apply_resolution_to_label
            self.time_window = ui.time_window
            self.layers = ui.layers
            self.output_function = ui.output_function.lower()
            self.model = ui.model.upper()
            self.save_table = ui.save_table
            self.metrics_type = ui.metrics_type.lower()
            self.p_value_calculation = ui.p_value_calculation
            self.verbose = ui.verbose
            self.training_path = os.path.join(self.output_dir, "CO_training_table.csv")
            self.anag_path = os.path.join(self.output_dir, "CO_anag.csv")
            self.output_table_path = os.path.join(self.output_dir, "CO_output_table.csv")
            self.metrics_path = os.path.join(self.output_dir, "CO_training_metrics.csv")
            self.model_path = os.path.join(self.output_dir, "CO_model.csv")
            self.df_anag = None
            self.label_type = None
            self.global_value = None
            self.output_func = None
            self.sleep_time = 0.000001 # Sleep time before pbar updates
            self.lookup = {}
            self.last_co = None
            self.output = None
            if self.metrics_type != "no":
                self.metrics = True
            else:
                self.metrics = False
            self.RMSE = None
            self.rRMSE = None
            self.MAE = None
            self.rMAE = None
            self.Accuracy = None
            self.rAccuracy = None
            self.p_value = None
            self.df_metrics = None
        except:
            raise ValueError("❌ Initialize this class with ui class, which must contain these attributes:\n"
              "self.df_train --> The pandas dataframe for training. The temporal data must be in ascending order\n"
              "self.output_dir --> The path of the output directory\n"
              "self.label --> The name of the field which contains the label\n"
              "self.resolution --> The integer value of resolution (at least 1)\n"
              "self.apply_resolution_to_label --> True if resolution is applied to the label, otherwise False\n"
              "self.time_window --> The time window (at least 2). Requested only for TCON3P, TCON5 and TCON6 models\n"
              "self.layers --> The layers number (at least 2). Not requested for TCON3P model\n"
              "self.output_function --> The output function (\"mean\", \"median\" or \"mode\")\n"
              "self.save_table --> True to save the training table, otherwise False\n"
              "self.verbose --> True to keep messages, otherwise False\n"
              "self.metrics_type --> 'iterative', 'final' or 'no'\n"
              "self.p_value_calculation --> True to calculate p_value in metrics, otherwise False\n"
              "self.model --> The chosen model (e.g. \"TCON1\"):\n"
              "    TCON1 - Time CON model, narrow, sequential, hierarchical, exponential time context\n"
              "    TCON2 - Time CON model, narrow, sequential, hierarchical, polynomial time context\n"
              "    TCON3 - Time CON model, narrow, sequential, non-hierarchical, linear time context\n"
              "    TCON3I - Time CON model, narrow, sequential, non-hierarchical, inverted linear time context\n"
              "    TCON3P - Time CON model, wide, parallel, hierarchical, non-redundant, linear time context\n"
              "    TCON5 - Time CON model, wide, sequential, non-hierarchical, linear time context\n"
              "    TCON6 - Time CON model, wide, sequential, hierarchical, linear time context")

    def run(self):
        """Run the training procedure if the class initialization is complete"""

        # Check if the train table is a pandas dataframe
        if not isinstance(self.df_train, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(self.df_train).__name__}")

        # Check if output_dir is existing
        if os.path.isdir(self.output_dir):
            pass
        else:
            raise ValueError("❌ Invalid output directory.")

        # Read the first row of the training table
        df_training_first_row = self.df_train.iloc[[0]]
        column_names = list(df_training_first_row.columns)

        # Check if label is included in the header of the training table
        if self.label not in column_names:
            raise ValueError("❌ The label is not included in the training table header")

        # Check if resolution is a positive integer
        if str(self.resolution).isdigit() and int(self.resolution) > 0:
            pass
        else:
            raise ValueError("❌ The resolution is not a positive integer")

        # Check if apply_resolution_to_label is True or False
        if not isinstance(self.apply_resolution_to_label, bool):
            raise ValueError("❌ apply_resolution_to_label is not True or False")

        # Check if time window is an integer greater than 1, but only for TCON3P, TCON5 and TCON6 models
        if self.model in ["TCON3P", "TCON5", "TCON6"]:
            if str(self.time_window).isdigit() and int(self.time_window) > 1:
                pass
            else:
                raise ValueError("❌ The time window must be an integer greater than 1")

        # Check if layer is an integer greater than 1, but not for TCON3P model
        if self.model != "TCON3P":
            if str(self.layers).isdigit() and int(self.layers) > 1:
                pass
            else:
                raise ValueError("❌ The layers number must be an integer greater than 1")

        # Check if output function is "mean" or "median" or "mode"
        if self.output_function not in ["mean", "median", "mode"]:
            raise ValueError("❌ The global output function is not \"mean\", \"median\" or \"mode\"")

        # Check if the model is "TCON1", "TCON2" or "TCON3"
        if self.model not in ["TCON1", "TCON2", "TCON3", "TCON3I", "TCON3P", "TCON5", "TCON6"]:
            raise ValueError("❌ The model must be one of the following (e.g. \"TCON1\"):\n"
                  "    TCON1 - Time CON model, narrow, sequential, hierarchical, exponential time context\n"
                  "    TCON2 - Time CON model, narrow, sequential, hierarchical, polynomial time context\n"
                  "    TCON3 - Time CON model, narrow, sequential, non-hierarchical, linear time context\n"
                  "    TCON3I - Time CON model, narrow, sequential, non-hierarchical, inverted linear time context\n"
                  "    TCON3P - Time CON model, wide, parallel, hierarchical, non-redundant, linear time context\n"
                  "    TCON5 - Time CON model, wide, sequential, non-hierarchical, linear time context\n"
                  "    TCON6 - Time CON model, wide, sequential, hierarchical, linear time context")

        # Check if save_table is True or False
        if not isinstance(self.save_table, bool):
            raise ValueError("❌ save_table is not True or False")

        # Check if verbose is True or False
        if not isinstance(self.verbose, bool):
            raise ValueError("❌ verbose is not True or False")

        # Check if metrics_type is 'iterative', 'final' or 'no'
        if self.metrics_type not in ['iterative','final','no']:
            raise ValueError("❌ metrics_type is not 'iterative', 'final' or 'no'")

        # Check if p_value_calculation is True or False
        if not isinstance(self.p_value_calculation, bool):
            raise ValueError("❌ p_value_calculation is not True or False")

        self.create_model_file()

    def create_model_file(self):
        """Create the file CO_model.csv in which there is a short description of the model used"""
        model_description = None
        tcon1_description = "Time CON model, narrow, sequential, hierarchical, exponential time context"
        tcon2_description = "Time CON model, narrow, sequential, hierarchical, polynomial time context"
        tcon3_description = "Time CON model, narrow, sequential, non-hierarchical, linear time context"
        tcon3i_description = "Time CON model, narrow, sequential, non-hierarchical, inverted linear time context"
        tcon3p_description = "Time CON model, wide, parallel, hierarchical, non-redundant, linear time context"
        tcon5_description = "Time CON model, wide, sequential, non-hierarchical, linear time context"
        tcon6_description = "Time CON model, wide, sequential, hierarchical, linear time context"
        if self.model == "TCON1":
            model_description = tcon1_description
        elif self.model == "TCON2":
            model_description = tcon2_description
        elif self.model == "TCON3":
            model_description = tcon3_description
        elif self.model == "TCON3I":
            model_description = tcon3i_description
        elif self.model == "TCON3P":
            model_description = tcon3p_description
        elif self.model == "TCON5":
            model_description = tcon5_description
        elif self.model == "TCON6":
            model_description = tcon6_description
        # Write the model description in CO_model.csv
        with open(self.model_path, "w") as f:
            f.write(f"variable;value\n")
            f.write(f"Model;{self.model}\n")
            f.write(f"Model description;{model_description}\n")
            f.write(f"Label;{self.label}\n")
            f.write(f"Resolution;{self.resolution}\n")
            f.write(f"Apply resolution to label;{self.apply_resolution_to_label}\n")
            if self.model in ["TCON3P", "TCON5", "TCON6"]:
                f.write(f"Time window;{self.time_window}\n") # Time window requested only for TCON3P, TCON5, TCON6
            if self.model != "TCON3P":
                f.write(f"Layers;{self.layers}\n") # Layers not requested for TCON3P
            f.write(f"Output function;{self.output_function}")
        if self.verbose:
            # Print CO_model.csv infos
            df_model = pd.read_csv(self.model_path, sep=';')
            df_str = df_model.astype(str)
            for _, row in df_str.iterrows():
                print(': '.join(row.values))
            print("")
        self.load_only_the_label()

    def load_only_the_label(self):
        """Load only the label from the training dataframe"""
        self.df_train = self.df_train[[self.label]].copy()
        self.create_anag_table()

    def create_anag_table(self):
        """Create 'CO_anag.csv' with predefined columns and fill it with training column names."""
        headers = [
            "original_name", "label", "output_function", "global_output", "original_type",
            "min", "max", "new_name", "input1", "input2", "input1_timestep", "input2_timestep"
        ]

        # Create df_anag
        self.df_anag = pd.DataFrame({col: pd.NA for col in headers},index=range(0))

        self.fill_anag_table()

    def fill_anag_table(self):
        """
        Fill the label info in anag table.
        Rename the label column.
        """

        # Determine the original_type
        dtype = self.df_train[self.label].dtype
        if pd.api.types.is_integer_dtype(dtype):
            original_type = "int"
        elif pd.api.types.is_float_dtype(dtype):
            original_type = "float"
        else:
            original_type = "string"
        self.label_type = original_type

        # Exit if label type is string and resolution is applied to the label
        if self.label_type == "string" and self.apply_resolution_to_label:
            raise ValueError("❌ Can't apply resolution to a string label")

        # Exit if label type is string and output function is mean or median
        if self.label_type == "string" and self.output_function in ["mean", "median"]:
            raise ValueError("❌ Can't apply mean or median to a string label")

        # Check if self.label is numeric (int or float)
        if original_type in ["int", "float"]:
            is_numeric = True
        else:
            is_numeric = False

        # Specify that "global_output" column could contain both strings, ints or floats
        self.df_anag["global_output"] = self.df_anag["global_output"].astype("object")

        # Calculate L global output
        y = self.df_train[self.label]
        if self.output_function == "mean":
            self.global_value = y.mean()
        elif self.output_function == "median":
            self.global_value = y.median()
        elif self.output_function == "mode":
            self.global_value = Counter(y).most_common(1)[0][0]

        # Create a new row as a dictionary
        new_row = {
            "original_name": str(self.label),
            "label": "y",
            "output_function": self.output_function,
            "global_output": self.global_value,
            "original_type": original_type,
            "min": self.df_train[self.label].min() if is_numeric else None,
            "max": self.df_train[self.label].max() if is_numeric else None,
            "new_name": "L",
            "input1": None,
            "input2": None,
            "input1_timestep": None,
            "input2_timestep": None
        }

        # Add the row to the dataframe
        new_idx = len(self.df_anag)
        self.df_anag.loc[new_idx] = new_row

        # Rename label → L
        self.df_train = self.df_train.rename(columns={self.label: "L"})

        self.chose_the_model()

    def chose_the_model(self):
        """Prepare for training and choose the model"""

        # Determine output function
        if self.output_function == "mean":
            self.output_func = "mean"
        elif self.output_function == "median":
            self.output_func = "median"
        elif self.output_function == "mode":
            self.output_func = lambda s: Counter(s).most_common(1)[0][0]
            # Use Counter because is the fastest option to calculate the mode

        # Set input1 and input2 columns in anag table as string type without "nan"
        self.df_anag["input1"] = self.df_anag["input1"].astype("string")
        self.df_anag["input2"] = self.df_anag["input2"].astype("string")

        # Set input1_timestep and input2_timestep columns in anag table as int without "nan"
        self.df_anag["input1_timestep"] = self.df_anag["input1_timestep"].astype("Int64")
        self.df_anag["input2_timestep"] = self.df_anag["input2_timestep"].astype("Int64")

        # Chose the model
        if self.model in ["TCON1", "TCON2", "TCON3"]:
            self.train_tcon1_2_3()
        elif self.model == "TCON3I":
            self.train_tcon3i()
        elif self.model == "TCON3P":
            self.train_tcon3p()
        elif self.model == "TCON5":
            self.train_tcon5()
        elif self.model == "TCON6":
            self.train_tcon6()

    def quantize(self,input1_values,input2_values):
        """
        Apply equal width quantization to input1_values and input2_values, if applicable
        """

        # Binning isn't applicable with mode as output function.
        if self.apply_resolution_to_label and self.output_function != "mode":
            # Retrieve min and max of input1 and input2 from df_anag.
            # Min and max are referred to the label.
            input1_row = self.df_anag.loc[self.df_anag["new_name"] == "L"].iloc[0]
            input1_min = input1_row["min"]
            input1_max = input1_row["max"]
            input2_min = input1_min
            input2_max = input1_max

            # Calculate input1 bins
            input1_bins = np.linspace(input1_min, input1_max, self.resolution + 1)

            # Quantize input1 values
            input1_values = pd.cut(
                input1_values,
                bins=input1_bins,
                labels=False,
                include_lowest=True,
                duplicates="drop"
            ).astype("Int64")  # int or NaN

            # Calculate input2 bins
            input2_bins = np.linspace(input2_min, input2_max, self.resolution + 1)

            # Quantize input2 values
            input2_values = pd.cut(
                input2_values,
                bins=input2_bins,
                labels=False,
                include_lowest=True,
                duplicates="drop"
            ).astype("Int64")  # int or NaN

        # Convert input1 and input2 values to rounded Int64 if the label type is float or int
        # (because shifting converts ints in floats)
        if self.label_type in ["int", "float"]:
            input1_values = round(input1_values).astype("Int64")
            input2_values = round(input2_values).astype("Int64")

        # Fill the new CC column with the inputs concatenation
        self.df_train["CC"] = (input1_values.astype(str) + "|" + input2_values.astype(str)).astype("string")

    def train_common(self, co_name, input1, input1_timestep, input2, input2_timestep):
        """
        Perform the common training operations
        """

        # Build the CC -> Output mapping
        mapping = (
            self.df_train
            .groupby("CC")["L"]
            .apply(self.output_func)
        )

        # Store the mapping for this CO
        self.lookup[co_name] = mapping

        # Write the conditional output in the new CO column
        self.df_train[co_name] = self.df_train["CC"].map(mapping)

        # Set the correct CO column dtype
        if self.label_type == "int" and self.output_function == "mode":
            self.df_train[co_name] = self.df_train[co_name].astype("Int64")
        elif self.label_type == "int" and self.output_function != "mode":
            self.df_train[co_name] = self.df_train[co_name].astype("float")
        elif self.label_type == "float":
            self.df_train[co_name] = self.df_train[co_name].astype("float")
        else:
            self.df_train[co_name] = self.df_train[co_name].astype("string")

        # Add in CO_anag_table: CO, input1, input2, input1_timestep, input2_timestep
        self.df_anag.loc[len(self.df_anag), ["original_name", "new_name", "input1", "input2", "input1_timestep", "input2_timestep"]
        ] = [" n/a ", co_name, input1, input2, input1_timestep, input2_timestep]

        # Store in last_co the co_name
        self.last_co = co_name

        # Calculate metrics if they are iterative
        if self.metrics_type == "iterative" and self.metrics:
            self.calculate_metrics()

    def train_tcon1_2_3(self):
        """
        Train TCON1, TCON2, TCON3 models
        """

        # Calculate the number of features, nodes and COs
        layers_number = self.layers - 1 # Exclude the first layer which is the features layer
        rows_number = 1 # There is only one row (node) for each layer
        nodes_number = rows_number * layers_number # It's the number of nodes (features excluded)
        cos_number = nodes_number # It's the number of COs
        if self.verbose:
            print("COs number: ",cos_number)
            print("\nTraining started...")

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        # Define the starting variables for training
        co_number = 0
        input1 = None  # Input 1 column name
        input2 = None  # Input 2 column name
        input1_timestep = None  # Input 1 time-step
        input2_timestep = None  # Input 2 time-step
        input1_values = None  # Input 1 values
        input2_values = None  # Input 2 values

        # Start the training loop
        for l in range(layers_number):
            layer = l + 2
            co_number += 1
            co_name = str("L" + str(layer) + "N1T0") # CO name

            # Define CO's input1 and input2
            if layer == 2: # The first layer after the features layer
                input1 = "L" # L column
                input1_timestep = 1
                input1_values = self.df_train[input1].shift(input1_timestep)
                input2 = "L" # L column
                input2_timestep = 2
                input2_values = self.df_train[input2].shift(input2_timestep)
            else:
                input1 = str("L" + str(layer - 1) + "N1T0") # The previous CO. The column name is always expressed with "T0"
                input1_timestep = 0
                input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)

                # The models only vary for input 2 from layer 3
                if self.model == "TCON1":
                    input2 = str("L" + str(layer - 1) + "N1T0") # The previous CO. The column name is always expressed with "T0"
                    input2_timestep = 2 ** (layer - 2) # Exponential time step
                    input2_values = self.df_train[input2].shift(input2_timestep) # The previous CO in input2_timestep
                elif self.model == "TCON2":
                    input2 = str("L" + str(layer - 1) + "N1T0")  # The previous CO. The column name is always expressed with "T0"
                    input2_timestep = layer - 1  # Linear time step
                    input2_values = self.df_train[input2].shift(input2_timestep)  # The previous CO in input2_timestep
                elif self.model == "TCON3":
                    input2 = "L"  # L column
                    input2_timestep = layer  # Linear time step
                    input2_values = self.df_train[input2].shift(input2_timestep)  # L column in input2_timestep

            # Quantize input1_values and input2_values and write in the train table the CC column
            self.quantize(input1_values=input1_values, input2_values=input2_values)

            # Execute the common training operations
            self.train_common(co_name=co_name, input1=input1, input1_timestep=input1_timestep,
                              input2=input2, input2_timestep=input2_timestep)

            # Delete the useless columns in train table to keep RAM memory under control
            # If we are in the first CO don't drop anything, otherwise drop input1
            if co_number > 1:
                del self.df_train[input1]

            # Update pbar
            if self.verbose:
                pbar.n = co_number
                pbar.refresh()

        if self.verbose:
            pbar.close()
            print(f"Model trained.\n")
        self.create_o_column()

    def train_tcon3i(self):
        """
        Train TCON3I model
        """

        # Calculate the number of features, nodes and COs
        layers_number = self.layers - 1 # Exclude the first layer which is the features layer
        rows_number = 1 # In TCON1 there is only one row (node) for each layer
        nodes_number = rows_number * layers_number # It's the number of nodes (features excluded)
        cos_number = nodes_number # It's the number of COs
        if self.verbose:
            print("COs number: ",cos_number)
            print("\nTraining started...")

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        # Define the starting variables for training
        co_number = 0
        input1 = None  # Input 1 column name
        input2 = None  # Input 2 column name
        input1_timestep = None  # Input 1 time-step
        input2_timestep = None  # Input 2 time-step
        input1_values = None  # Input 1 values
        input2_values = None  # Input 2 values

        # Start the training loop
        for l in range(layers_number):
            layer = l + 2
            co_number += 1
            co_name = str("L" + str(layer) + "N1T0") # CO name

            # Define CO's input1 and input2
            if layer == 2: # The first layer after the features layer
                input1 = "L" # L column
                input1_timestep = self.layers # Start from the end
                input1_values = self.df_train[input1].shift(input1_timestep)
                input2 = "L" # L column
                input2_timestep = self.layers - co_number # Linear inverted time step
                input2_values = self.df_train[input2].shift(input2_timestep)
            else:
                input1 = str("L" + str(layer - 1) + "N1T0") # The previous CO. The column name is always expressed with "T0"
                input1_timestep = 0
                input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                input2 = "L"  # L column
                input2_timestep = self.layers - co_number  # Linear inverted time step
                input2_values = self.df_train[input2].shift(input2_timestep)  # L column in input2_timestep

            # Quantize input1_values and input2_values and write in the train table the CC column
            self.quantize(input1_values=input1_values, input2_values=input2_values)

            # Execute the common training operations
            self.train_common(co_name=co_name, input1=input1, input1_timestep=input1_timestep,
                              input2=input2, input2_timestep=input2_timestep)

            # Delete the useless columns in train table to keep RAM memory under control
            # If we are in the first CO don't drop anything, otherwise drop input1
            if co_number > 1:
                del self.df_train[input1]

            # Update pbar
            if self.verbose:
                pbar.n = co_number
                pbar.refresh()

        if self.verbose:
            pbar.close()
            print(f"Model trained.\n")
        self.create_o_column()

    def train_tcon3p(self):
        """
        Train TCON3P model
        """

        # Calculate the number of features, layers, nodes and COs
        features_number = self.time_window
        layers_number = (features_number - 1).bit_length() + 1 # = roundup(log2(f)) + 1; Include the first layer which is the features layer
        previous_layer_nodes = features_number # It's the number of inputs for the first COs layer (layer 2)
        nodes_number = 0 # Initial setting of nodes number
        for l in range(layers_number - 1): # Calculate the number of nodes for each COs layer
            layer_nodes = (previous_layer_nodes + 1) // 2 # = roundup((previous_layer_nodes / 2)
            nodes_number = nodes_number + layer_nodes
            previous_layer_nodes = layer_nodes # update for the next cycle
        nodes_number = nodes_number # It's the number of nodes (features excluded)
        cos_number = nodes_number # It's the number of COs
        if self.verbose:
            print("- Timesteps: ", features_number)
            print("- Layers number: ", layers_number)
            print("- COs number: ",cos_number)
            print("\nTraining started...")

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        # Define the starting variables for training
        co_number = 0
        layer_nodes = 0
        input1 = None  # Input 1 column name
        input2 = None  # Input 2 column name
        input1_timestep = None  # Input 1 time-step
        input2_timestep = None  # Input 2 time-step
        input1_values = None  # Input 1 values
        input2_values = None  # Input 2 values
        co_name = None
        just_one_input = None
        layer = None

        # Start the training loop
        for l in range(layers_number - 1):
            if l == 0: # If we are in the first COs layer (layer 2)
                previous_layer_nodes = features_number  # It's the number of inputs for the first COs layer (layer 2)
            else:
                previous_layer_nodes = layer_nodes  # Update with the last calculated layer
            layer_nodes = (previous_layer_nodes + 1) // 2 # = roundup((previous_layer_nodes / 2)
            input_number = 1 # Initial input progressive number in the layer
            for r in range(layer_nodes):
                layer = l + 2
                row = r + 1
                co_number += 1
                co_name = str("L" + str(layer) + "N" + str(row) + "T0") # CO name

                # Find if the inputs number for this layer is odd
                previous_layer_is_odd = previous_layer_nodes % 2 != 0 # True if the node number in the layer is odd

                # Find if the node is the last one in the layer
                last_layer_node = r + 1 == layer_nodes # True if the node is the last one in the layer

                # Find if this CO has just one input.
                # It has just one input if the previous layer has an odd number of nodes,
                # and if the node is the last one in the layer.
                if previous_layer_is_odd == True and last_layer_node == True:
                    just_one_input = True
                else:
                    just_one_input = False

                # Define CO's input1 and input2
                if layer == 2: # In the first layer after the features layer
                    if not just_one_input: # If the CO has 2 inputs
                        input1 = "L"
                        input1_timestep = input_number
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input_number += 1 # Increase the input number by one
                        input2 = "L"
                        input2_timestep = input_number
                        input2_values = self.df_train[input2].shift(input2_timestep)
                        input_number += 1 # Increase the input number by one
                    else: # If the CO has just 1 input
                        input1 = "L"
                        input1_timestep = input_number
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input2 = input1 # input2 = input1
                        input2_timestep = input1_timestep
                        input2_values = input1_values

                else: # From layer 3
                    if not just_one_input: # If the CO has 2 inputs
                        input1 = str("L" + str(layer - 1) + "N" + str(input_number) + "T0") # The CO with the input number
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input_number += 1 # Increase the input number by one
                        input2 = str("L" + str(layer - 1) + "N" + str(input_number) + "T0") # The CO with the input number
                        input2_timestep = 0
                        input2_values = self.df_train[input2].shift(input2_timestep)
                        input_number += 1 # Increase the input number by one
                    else: # If the CO has just 1 input
                        input1 = str("L" + str(layer - 1) + "N" + str(input_number) + "T0") # The CO with the input number
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input2 = input1 # input2 = input1
                        input2_timestep = input1_timestep
                        input2_values = input1_values

                # Quantize input1_values and input2_values and write in the train table the CC column
                self.quantize(input1_values=input1_values, input2_values=input2_values)

                # Execute the common training operations
                self.train_common(co_name=co_name, input1=input1, input1_timestep=input1_timestep,
                                  input2=input2, input2_timestep=input2_timestep)

                # Delete the useless columns in train table to keep RAM memory under control
                # If we are in layer 2 don't drop anything, otherwise drop input 1 & 2
                if layer >= 3:
                    # self.df_train=self.df_train.drop(columns=[input1, input2])
                    # self.df_train=self.df_train.copy()
                    if input1 == input2:
                        del self.df_train[input1]
                    else:
                        del self.df_train[input1]
                        del self.df_train[input2]

                # Update pbar
                if self.verbose:
                    pbar.n = co_number
                    pbar.refresh()

        if self.verbose:
            pbar.close()
            print(f"Model trained.\n")
        self.create_o_column()

    def train_tcon5(self):
        """
        Train TCON5 model
        """

        # Calculate the number of features, nodes and COs
        layers_number = self.layers - 1 # Exclude the first layer which is the features layer
        rows_number = self.time_window # There are as many rows as the time steps in time window
        nodes_number = rows_number * layers_number # It's the number of nodes (features excluded)
        cos_number = nodes_number # It's the number of COs
        if self.verbose:
            print("COs number: ",cos_number)
            print("\nTraining started...")

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        # Define the starting variables for training
        co_number = 0
        input1 = None  # Input 1 column name
        input2 = None  # Input 2 column name
        input1_timestep = None  # Input 1 time-step
        input2_timestep = None  # Input 2 time-step
        input1_values = None  # Input 1 values
        input2_values = None  # Input 2 values

        # Start the training loop
        for l in range(layers_number):
            for r in range(rows_number):
                layer = l + 2
                row = r + 1
                co_number += 1
                co_name = str("L" + str(layer) + "N" + str(row) + "T0") # CO name

                # Define CO's input1 and input2
                if layer == 2: # The first layer after the features layer
                    if row == 1: # The first node of the first COs layer
                        input1 = "L" # L column
                        input1_timestep = 1
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input2 = "L" # L column
                        input2_timestep = 2
                        input2_values = self.df_train[input2].shift(input2_timestep)
                    else:
                        input1 = str("L" + str(layer) + "N" + str(row - 1) + "T0") # The previous CO
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = "L"  # L column
                        input2_timestep = row  # Linear time step
                        input2_values = self.df_train[input2].shift(input2_timestep)  # L column in input2_timestep
                else: # from layer 3
                    if row == 1: # The first node of the layer
                        input1 = str("L" + str(layer - 1) + "N" + str(rows_number) + "T0") # The previous CO = The last CO of the previous layer
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = "L" # L column
                        input2_timestep = row  # Linear time step
                        input2_values = self.df_train[input2].shift(input2_timestep)
                    else:
                        input1 = str("L" + str(layer) + "N" + str(row - 1) + "T0") # The previous CO
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = "L"  # L column
                        input2_timestep = row  # Linear time step
                        input2_values = self.df_train[input2].shift(input2_timestep)

                # Quantize input1_values and input2_values and write in the train table the CC column
                self.quantize(input1_values=input1_values, input2_values=input2_values)

                # Execute the common training operations
                self.train_common(co_name=co_name, input1=input1, input1_timestep=input1_timestep,
                                  input2=input2, input2_timestep=input2_timestep)

                # Delete the useless columns in train table to keep RAM memory under control
                # If we are in the first CO don't drop anything, otherwise drop input1
                if co_number > 1:
                    del self.df_train[input1]

                # Update pbar
                if self.verbose:
                    pbar.n = co_number
                    pbar.refresh()

        if self.verbose:
            pbar.close()
            print(f"Model trained.\n")
        self.create_o_column()

    def train_tcon6(self):
        """
        Train TCON6 model
        """

        # Calculate the number of features, nodes and COs
        layers_number = self.layers - 1 # Exclude the first layer which is the features layer
        rows_number = self.time_window # There are as many rows as the time steps in time window
        nodes_number = rows_number * layers_number # It's the number of nodes (features excluded)
        cos_number = nodes_number # It's the number of COs
        if self.verbose:
            print("COs number: ",cos_number)
            print("\nTraining started...")

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        # Define the starting variables for training
        co_number = 0
        input1 = None  # Input 1 column name
        input2 = None  # Input 2 column name
        input1_timestep = None  # Input 1 time-step
        input2_timestep = None  # Input 2 time-step
        input1_values = None  # Input 1 values
        input2_values = None  # Input 2 values

        # Start the training loop
        for l in range(layers_number):
            for r in range(rows_number):
                layer = l + 2
                row = r + 1
                co_number += 1
                co_name = str("L" + str(layer) + "N" + str(row) + "T0") # CO name

                # Define CO's input1 and input2
                if layer == 2: # The first layer after the features layer
                    if row == 1: # The first CO of the layer
                        input1 = "L" # L column
                        input1_timestep = 1
                        input1_values = self.df_train[input1].shift(input1_timestep)
                        input2 = "L" # L column
                        input2_timestep = 2
                        input2_values = self.df_train[input2].shift(input2_timestep)
                    else:
                        input1 = str("L" + str(layer) + "N" + str(row - 1) + "T0") # The previous CO
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = "L"  # L column
                        input2_timestep = row  # Linear time step
                        input2_values = self.df_train[input2].shift(input2_timestep)  # L column in input2_timestep
                else: # from layer 3
                    if row == 1: # The first CO of the layer
                        input1 = str("L" + str(layer - 1) + "N" + str(rows_number) + "T0") # The previous CO = The last CO of the previous layer
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = str("L" + str(layer - 1) + "N" + str(row) + "T0") # The CO in the previous layer in the same row
                        input2_timestep = 0
                        input2_values = self.df_train[input2].shift(input2_timestep)
                    else:
                        input1 = str("L" + str(layer) + "N" + str(row - 1) + "T0") # The previous CO
                        input1_timestep = 0
                        input1_values = self.df_train[input1].shift(input1_timestep) # The previous CO at time step zero (the same time step)
                        input2 = str("L" + str(layer - 1) + "N" + str(row) + "T0") # The CO in the previous layer in the same row
                        input2_timestep = 0
                        input2_values = self.df_train[input2].shift(input2_timestep)

                # Quantize input1_values and input2_values and write in the train table the CC column
                self.quantize(input1_values=input1_values, input2_values=input2_values)

                # Execute the common training operations
                self.train_common(co_name=co_name, input1=input1, input1_timestep=input1_timestep,
                                  input2=input2, input2_timestep=input2_timestep)

                # Delete the useless columns in train table to keep RAM memory under control
                # If we are in layer 2 don't drop anything, otherwise drop input2
                if layer >= 3:
                    del self.df_train[input2]

                # Update pbar
                if self.verbose:
                    pbar.n = co_number
                    pbar.refresh()

        if self.verbose:
            pbar.close()
            print(f"Model trained.\n")
        self.create_o_column()

    def create_o_column(self):
        """
        Create the "O" column with the last CO
        """
        # Add in train table the "O" column with the values form the last CO
        self.df_train["O"] = self.df_train[self.last_co]
        # Move it to the end (in case pandas adds it elsewhere)
        self.df_train = self.df_train[[col for col in self.df_train.columns if col != "O"] + ["O"]]

        # Set self.output = "O" column, to retrieve the output outside the class
        self.output = self.df_train["O"]

        # Defragment the data frame to speed it up
        self.df_train = self.df_train.copy()

        # Add in CO_anag_table
        self.df_anag.loc[len(self.df_anag), ["original_name", "new_name"]] = [" n/a ", "O"]

        # Calculate metrics if they are final
        if self.metrics_type == "final" and self.metrics:
            self.calculate_metrics()

        self.show_metrics()

    def calculate_metrics(self):
        """
        The metrics depend on the output function:
        Mean, Median --> RMSE, rRMSE, MAE, rMAE, ANOVA p_value
        Mode --> Accuracy, rAccuracy, CHI2 p_value
        Note:
        rRMSE = (RMSE) / (global mean RMSE)
        rMAE = (MAE) / (global median MAE)
        rAccuracy = (Accuracy) - (global mode Accuracy)
        """

        last_co = self.last_co

        # Build mask of valid entries
        # mask is True if "L" and "O" values are valid (not NaN or <NA>)
        mask = (~pd.isna(self.df_train["L"])) & (~pd.isna(self.df_train[last_co]))
        # df_valid is the dataframe with only valid values for "L" and the last CO
        df_valid = self.df_train[mask]

        # Calculate metrics on valid values
        if self.output_function in ["mean", "median"]:
            self.RMSE = root_mean_squared_error(df_valid["L"], df_valid[last_co])
            global_rmse = root_mean_squared_error(df_valid["L"],
                                                  [self.global_value] * len(df_valid["L"]))
            try:
                self.rRMSE = format(self.RMSE / global_rmse, ".3f")
            except ZeroDivisionError:
                self.rRMSE = None
            self.MAE = mean_absolute_error(df_valid["L"], df_valid[last_co])
            global_mae = mean_absolute_error(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rMAE = format(self.MAE / global_mae, ".3f")
            except ZeroDivisionError:
                self.rMAE = None

            # ANOVA test
            if self.p_value_calculation:
                groups = [group["L"].values for _, group in df_valid.groupby("CC")]
                f_stat, p_value = stats.f_oneway(*groups)
                self.p_value = format(p_value, ".3f")
            else:
                self.p_value = None

        elif self.output_function == "mode":
            self.Accuracy = accuracy_score(df_valid["L"], df_valid[last_co])
            global_accuracy = accuracy_score(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rAccuracy = format(self.Accuracy - global_accuracy, ".3f")
            except ZeroDivisionError:
                self.rAccuracy = None
            self.Accuracy = format(self.Accuracy, ".3f")

            # CHI2 test
            if self.p_value_calculation:
                contingency_table = pd.crosstab(df_valid["CC"], df_valid["L"])
                chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
                self.p_value = format(p_value, ".3f")
            else:
                self.p_value = None

        new_row = None
        if self.output_function in ["mean", "median"]:
            new_row = {"CO": last_co, "RMSE": self.RMSE, "rRMSE": self.rRMSE, "MAE": self.MAE, "rMAE": self.rMAE,
                       "ANOVA p-value": self.p_value}
        elif self.output_function == "mode":
            new_row = {"CO": last_co, "Accuracy": self.Accuracy, "rAccuracy": self.rAccuracy,
                       "CHI2 p-value": self.p_value}
        new_row_df = pd.DataFrame([new_row])

        self.df_metrics = pd.concat([self.df_metrics, new_row_df], ignore_index=True)

    def show_metrics(self):
        """ Show the metrics """
        # Show the metrics, if verbose and if there are metrics
        if self.verbose and self.metrics:
            print("Training metrics:")

            if self.output_function in ["mean", "median"]:
                print("RMSE:", self.RMSE)
                print("rRMSE:", self.rRMSE)
                print("MAE:", self.MAE)
                print("rMAE:", self.rMAE)
                print("ANOVA p-value:", self.p_value)

            elif self.output_function == "mode":
                print("Accuracy:", self.Accuracy)
                print("rAccuracy:", self.rAccuracy)
                print("CHI2 p-value:", self.p_value)

        self.save()

    def save(self):
        """Save files"""
        if self.verbose:
            print("\nSaving files...")

        # Take the saving start time
        t1 = time.perf_counter()

        # Save CO_output_table.csv
        with open(self.output_table_path, "w", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["CO", "CC", "Output"])  # header
            for co, cc_map in self.lookup.items():
                for cc, output in cc_map.items():
                    writer.writerow([co, cc, output])

        # Save CO_anag.csv
        self.df_anag.to_csv(self.anag_path, sep=";", index=False)

        # Save CO_training_table.csv
        if self.save_table:
            # In train table drop every column except L, CC, O
            self.df_train = self.df_train[["L", "CC", "O"]]
            self.df_train.to_csv(self.training_path, sep=";", index=False)

        # Save metrics file only if metrics have been calculated
        if self.metrics:
            self.df_metrics.to_csv(self.metrics_path, sep=";", index=False)

        # Take the saving end time and calculate the elapsed time
        t2 = time.perf_counter()
        elapsed = t2 - t1
        minutes = int(elapsed // 60)
        seconds = elapsed % 60

        if self.verbose:
            print("Files saved.")
            print(f"Saving elapsed time: {minutes} min {seconds:.0f} sec")

        # Show and save the graph, if verbose and if there are metrics and if metrics are iterative:
        if self.verbose and self.metrics and self.metrics_type == "iterative":
            self.plot_metrics()

    def plot_metrics(self, max_xticks=24, figsize=(10, 5)):
        """
        Plot the metric as a line graph, with CO symbols on the x-axis.
        If there are many CO values, only a subset of tick labels is shown.
        """

        # Define the variables to plot
        df = self.df_metrics
        if self.output_function in ["mean", "median"]:
            metric1 = "rMAE"
            metric2 = "rRMSE"
            p_value = "ANOVA p-value"
        else:
            metric1 = "Accuracy"
            metric2 = "rAccuracy"
            p_value = "CHI2 p-value"

        # Ensure numeric dtypes
        numeric_cols = ["RMSE", "rRMSE", "MAE", "rMAE", "ANOVA p-value", "Accuracy", "rAccuracy", "CHI2 p-value"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Plot the lines
        fig, ax = plt.subplots(figsize=figsize)
        x = range(len(df))
        # PLot the metric1 and metric2
        ax.plot(x, df[metric1], marker="", linewidth=2.0, label=metric1, color="blue")
        ax.plot(x, df[metric2], marker="", linewidth=2.0, label=metric2, color="lime")
        # Plot the p-value
        if p_value in df.columns and df[p_value].notna().any():
            ax.plot(x, df[p_value], marker="", linewidth=2.0, label=p_value, color="dimgrey")

        # Show the legend
        ax.legend(loc="best")

        # X-axis: show CO labels, but thin them out if there are too many
        n = len(df)
        if n > max_xticks:
            step = max(1, n // max_xticks)
            tick_positions = list(range(0, n, step))
        else:
            tick_positions = list(x)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(df["CO"].iloc[tick_positions], rotation=45, ha="right")

        # Graph title
        ax.set_title("Train set metrics")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()

        # Save the graph
        fig.savefig(os.path.join(self.output_dir, "CO_training_metrics_graph.png"), dpi=150)

        # Show the graph
        plt.show()


class TCONpredict:
    """
    TCON - Predict
    """

    def __init__(self, ui):
        """
        Initialize this class with ui class, which must contain these attributes:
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
        """
        try:
            self.ui = ui
            self.df_test = ui.df_test.copy()
            self.anag_dir = ui.anag_dir
            self.replace_missing_predictions = ui.replace_missing_predictions.lower()
            self.save_table = ui.save_table
            self.verbose = ui.verbose
            self.metrics_type = ui.metrics_type.lower()
            self.p_value_calculation = ui.p_value_calculation
            self.testing_path = os.path.join(self.anag_dir, "CO_testing_table.csv")
            self.model_path = os.path.join(self.anag_dir, "CO_model.csv")
            self.anag_path = os.path.join(self.anag_dir, "CO_anag.csv")
            self.output_table_path = os.path.join(self.anag_dir, "CO_output_table.csv")
            self.metrics_path = os.path.join(self.anag_dir, "CO_testing_metrics.csv")
            self.df_model = None
            self.df_anag = None
            self.output_table = {}
            self.model = None
            self.output_function = None
            self.sleep_time = 0.000001 # Sleep time before pbar updates
            self.resolution = None
            self.quantized_vars = None
            self.nan_output = None
            self.nan_output_ratio = None
            self.label = None
            self.label_type = None
            self.global_value = None
            self.apply_resolution_to_label = None
            self.last_co = None
            self.output = None
            if self.metrics_type != "no":
                self.metrics = True
            else:
                self.metrics = False
            self.RMSE = None
            self.rRMSE = None
            self.MAE = None
            self.rMAE = None
            self.Accuracy = None
            self.rAccuracy = None
            self.p_value = None
            self.df_metrics = None
        except:
            raise ValueError("❌ Initialize this class with ui class, which must contain these attributes:\n"
            "self.df_test --> The pandas dataframe for testing. The temporal data must be in ascending order\n"
            "self.anag_dir --> The path of CO_anag.csv, CO_output_table.csv, CO_model.csv\n"
            "self.replace_missing_predictions:\n"
            "   'no' - Leave missing predictions empty\n"
            "   'global' - Always substitute missing predictions with the train set global value\n"
            "   'input1' - Where applicable, substitute missing predictions with input1, otherwise with the train set global value\n"
            "self.save_table --> True to save the testing table, otherwise False\n"
            "self.verbose --> True to keep messages, otherwise False\n"
            "self.metrics_type --> 'iterative', 'final' or 'no'\n"
            "self.p_value_calculation --> True to calculate p_value in metrics, otherwise False")

    def run(self):
        """Run the testing procedure if the class initialization is complete"""

        # Check if the test table is a pandas dataframe
        if not isinstance(self.df_test, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(self.df_test).__name__}")

        # Check if CO_anag.csv, CO_output_table.csv and CO_model.csv files exist
        if os.path.exists(self.anag_path) and os.path.exists(self.output_table_path) and os.path.exists(self.model_path):
            pass
        else:
            raise ValueError("❌ Invalid directory of CO_anag.csv, CO_output_table.csv and CO_model.csv files.")

        # Check if replace_missing_predictions is 'no', 'global' or 'input1'
        if self.replace_missing_predictions not in ["no", "global", "input1"]:
            raise ValueError("❌ replace_missing_predictions is not 'no', 'global' or 'input1'")

        # Check if save_table is True or False
        if not isinstance(self.save_table, bool):
            raise ValueError("❌ save_table is not True or False")

        # Check if verbose is True or False
        if not isinstance(self.verbose, bool):
            raise ValueError("❌ verbose is not True or False")

        # Check if metrics_type is 'iterative', 'final' or 'no'
        if self.metrics_type not in ['iterative','final','no']:
            raise ValueError("❌ metrics_type is not 'iterative', 'final' or 'no'")

        # Check if p_value_calculation is True or False
        if not isinstance(self.p_value_calculation, bool):
            raise ValueError("❌ p_value_calculation is not True or False")

        self.load_files()

    def load_files(self):
        """Load the files to be used for testing"""
        # Load CO_model.csv
        self.df_model = pd.read_csv(self.model_path, sep=";")
        # Load CO_anag.csv
        self.df_anag = pd.read_csv(self.anag_path, sep=";")
        # Load CO_output_table.csv
        with open(self.output_table_path, "r") as f:
            reader = csv.reader(f, delimiter=";")
            next(reader)  # skip header
            for CO, CC, Output in reader:
                if CO not in self.output_table:
                    self.output_table[CO] = {}
                self.output_table[CO][CC] = Output
        self.find_model()

    def find_model(self):
        """Print model infos and store the model name"""
        # Print CO_model.csv infos
        if self.verbose:
            df_str = self.df_model.astype(str)
            for _, row in df_str.iterrows():
                print(': '.join(row.values))
            print("")
        # Store the model name
        self.model = self.df_model.loc[self.df_model["variable"] == "Model", "value"].iloc[0]
        self.find_l_global_value()

    def find_l_global_value(self):
        """Find the global value of column L in the anag table"""
        self.global_value = self.df_anag.loc[self.df_anag["new_name"] == "L", "global_output"].iloc[0]
        self.find_output_function()

    def find_output_function(self):
        """Find the output function in column L in the anag table"""
        self.output_function = self.df_anag.loc[self.df_anag["new_name"] == "L", "output_function"].iloc[0]
        self.find_label_name()

    def find_label_name(self):
        """Find the label name in the anag table"""
        self.label = self.df_anag.loc[self.df_anag["new_name"] == "L", "original_name"].iloc[0]
        # Convert self.label to a string.
        # If it is a float, convert it to an int and then to a string.
        def to_clean_str(value):
            if isinstance(value, (float, np.floating)) and value == int(value):
                return str(int(value))
            return str(value)
        self.label = to_clean_str(self.label)
        self.find_label_original_type()

    def find_label_original_type(self):
        """Find the label original type"""
        self.label_type = self.df_anag.loc[self.df_anag["new_name"] == "L", "original_type"].iloc[0]
        self.find_resolution()

    def find_resolution(self):
        """Find the resolution value"""
        self.resolution = int(self.df_model.loc[self.df_model["variable"] == "Resolution", "value"].iloc[0])
        self.find_apply_resolution_to_label()

    def find_apply_resolution_to_label(self):
        """Find if to apply resolution to the label"""
        # Load the variable as a bool
        self.apply_resolution_to_label = str(self.df_model.loc[self.df_model["variable"] == "Apply resolution to label", "value"].iloc[0])
        if self.apply_resolution_to_label == "True":
            self.apply_resolution_to_label = True
        else:
            self.apply_resolution_to_label = False
        self.load_only_the_label()

    def load_only_the_label(self):
        """Load only the label from the training dataframe, and rename it"""
        self.df_test = self.df_test[[self.label]].copy()

        # Rename label → L
        self.df_test = self.df_test.rename(columns={self.label: "L"})

        self.check_for_label_presence()

    def check_for_label_presence(self):
        """Check for label presence and emptiness"""
        # Check if there is the label
        if "L" not in self.df_test.columns:
            self.metrics = False
            self.predict_tcon()
        # Check if the label is empty
        if self.df_test["L"].isna().all():
            self.metrics = False
        self.predict_tcon()

    def predict_tcon(self):
        """
        TCON - Predict the label on the basis of the output table.
        """
        if self.verbose:
            print("Prediction started...")

        output_table_lookup = self.output_table

        # idx is the row, in anag table, where the "new_name" column is "L"
        idx = self.df_anag.index[self.df_anag["new_name"] == "L"][0]
        # cos_number is the number of COs
        cos_number = self.df_anag.shape[0] - idx - 2
        co_number = 0
        label_type = self.label_type

        pbar = None
        if self.verbose:
            time.sleep(self.sleep_time) # Used to not show the pbar before the preceding text
            pbar = tqdm(total=cos_number, colour="green") # Define pbar total and color

        while True:
            idx += 1
            # Read from anag table the column name to add it in test table
            co_name = self.df_anag.loc[idx, "new_name"]

            # Break the loop if the value read is "O"
            if co_name == "O":
                break

            co_number += 1 # Keep the progressive number of the CO

            # Read input 1, input 2, input 1 timestep and input 2 timestep
            input1 = self.df_anag.loc[self.df_anag["new_name"] == co_name, "input1"].iloc[0]
            input2 = self.df_anag.loc[self.df_anag["new_name"] == co_name, "input2"].iloc[0]
            input1_timestep = self.df_anag.loc[self.df_anag["new_name"] == co_name, "input1_timestep"].iloc[0]
            input2_timestep = self.df_anag.loc[self.df_anag["new_name"] == co_name, "input2_timestep"].iloc[0]

            # Convert time steps in int
            input1_timestep = input1_timestep.astype("int")
            input2_timestep = input2_timestep.astype("int")

            # Calculate input1 and input2 values
            input1_values = self.df_test[input1].shift(input1_timestep)
            input2_values = self.df_test[input2].shift(input2_timestep)

            # Apply equal width binning to the inputs, if applicable.
            # Binning isn't applicable with mode as output function.
            if self.apply_resolution_to_label and self.output_function != "mode":

                # Retrieve min and max of input1 and input2 from df_anag.
                # Min and max are referred to the label.
                input1_row = self.df_anag.loc[self.df_anag["new_name"] == "L"].iloc[0]
                input1_min = input1_row["min"]
                input1_max = input1_row["max"]
                input2_min = input1_min
                input2_max = input1_max

                # Calculate input1 bins
                input1_bins = np.linspace(input1_min, input1_max, self.resolution + 1)

                # Quantize input1 values
                input1_values = pd.cut(
                    input1_values,
                    bins=input1_bins,
                    labels=False,
                    include_lowest=True,
                    duplicates="drop"
                ).astype("Int64")  # int or NaN

                # Calculate input2 bins
                input2_bins = np.linspace(input2_min, input2_max, self.resolution + 1)

                # Set to minus infinity the lower limit of the first bin,
                # and to plus infinity the upper limit of the last bin,
                # to eliminate the possibility to find non-binnable values in the evaluation set.
                input2_bins[0] = -np.inf
                input2_bins[-1] = np.inf

                # Quantize input2 values
                input2_values = pd.cut(
                    input2_values,
                    bins=input2_bins,
                    labels=False,
                    include_lowest=True,
                    duplicates="drop"
                ).astype("Int64")  # int or NaN

            # Convert input1 and input2 values to Int64 if the label type is float or int
            # (because shifting converts ints in floats)
            if self.label_type in ["int", "float"]:
                input1_values = round(input1_values).astype("Int64")
                input2_values = round(input2_values).astype("Int64")

            # Add the CC column in test table
            self.df_test["CC"] = (input1_values.astype(str) + "|" + input2_values.astype(str)).astype("string")

            # Write the conditional output in the new CO column
            # Create a dictionary mapping cc_values to Output for this co_name
            mapping = output_table_lookup.get(co_name, {})
            # Map the values
            self.df_test[co_name] = self.df_test["CC"].map(mapping)

            # Set the correct CO column dtype
            if label_type == "int" and self.output_function == "mode":
                self.df_test[co_name] = self.df_test[co_name].astype("Int64")
            elif label_type == "int" and self.output_function != "mode":
                self.df_test[co_name] = self.df_test[co_name].astype("float")
            elif label_type == "float":
                self.df_test[co_name] = self.df_test[co_name].astype("float")
            else:
                self.df_test[co_name] = self.df_test[co_name].astype("string")

            # Manage missing predictions

            # If replace_missing_predictions is 'no', just leave the missing predictions empty.
            # If replace_missing_predictions is 'global', always substitute missing predictions with the train set global value
            if self.replace_missing_predictions == "global":
                self.df_test[co_name] = self.df_test[co_name].fillna(self.global_value)

            # If replace_missing_predictions is 'input1', where applicable, substitute missing predictions with input1,
            # otherwise with the train set global value
            elif self.replace_missing_predictions == "input1":
                if self.model != "TCON3P": # All models except TCON3P
                    # If this is the first CO, fill the missing outputs with the train set global value
                    if co_number == 1:
                        self.df_test[co_name] = self.df_test[co_name].fillna(self.global_value)
                    # If this is not the first CO, fill the missing outputs with input1
                    else:
                        self.df_test[co_name] = self.df_test[co_name].fillna(self.df_test[input1])
                else: # TCON3P model
                    # If this is the first layer, fill the missing outputs with the train set global value
                    if input1 == "L":
                        self.df_test[co_name] = self.df_test[co_name].fillna(self.global_value)
                    # If this is not the first layer, fill the missing outputs with input1
                    else:
                        self.df_test[co_name] = self.df_test[co_name].fillna(self.df_test[input1])

            # Manage RAM usage on the basis of the model
            if self.model == "TCON3P": # If the model is "TCON3P"
                # If we are in layer 2 don't drop anything, otherwise drop input 1 & 2
                if input1 != "L":
                    if input1 == input2:
                        del self.df_test[input1]
                    else:
                        del self.df_test[input1]
                        del self.df_test[input2]
            elif self.model == "TCON6": # If the model is "TCON6"
                # If we are in layer 2 don't drop anything, otherwise drop input2
                if input2 != "L":
                    del self.df_test[input2]
            else: # For all the other models
                # If this is the first CO, don't drop anything, otherwise drop input 1
                if co_number > 1:
                    del self.df_test[input1]

            # Store in self.last_co the CO column name
            self.last_co = co_name

            # Calculate metrics if they are iterative
            if self.metrics_type == "iterative" and self.metrics:
                self.calculate_metrics()

            # Update pbar
            if self.verbose:
                pbar.n = co_number
                pbar.refresh()

        if self.verbose:
            pbar.close()

            # Print how missing outputs have been replaced
            if self.replace_missing_predictions == "global":
                print("Missing outputs have been replaced with the train set global value.")
            elif self.replace_missing_predictions == "input1":
                print(
                    "Missing outputs have been replaced with 'input1', where applicable, otherwise with the train set global value.")
            elif self.replace_missing_predictions == "no":
                print("Missing outputs have not been replaced.")
            print(f"Prediction ended.\n")

        self.create_o_column()

    def create_o_column(self):
        """
        Create the "O" column with the last CO
        """
        # Add in test table the "O" column with the values form the last CO
        self.df_test["O"] = self.df_test[self.last_co]
        # Move it to the end (in case pandas adds it elsewhere)
        self.df_test = self.df_test[[col for col in self.df_test.columns if col != "O"] + ["O"]]

        # Set self.output = "O" column, to retrieve the output outside the class
        self.output = self.df_test["O"]

        # Defragment the data frame to speed it up
        self.df_test = self.df_test.copy()

        # Calculate metrics if they are final
        if self.metrics_type == "final" and self.metrics:
            self.calculate_metrics()

        self.show_metrics()

    def calculate_metrics(self):
        """
        The metrics depend on the output function:
        Mean, Median --> RMSE, rRMSE, MAE, rMAE, ANOVA p_value
        Mode --> Accuracy, rAccuracy, CHI2 p_value
        Note:
        rRMSE = (RMSE) / (global mean RMSE)
        rMAE = (MAE) / (global median MAE)
        rAccuracy = (Accuracy) - (global mode Accuracy)
        """

        last_co = self.last_co

        # Calculate the number of NaN outputs and their ratio with the total rows
        self.nan_output = self.df_test[last_co].isna().sum()
        self.nan_output_ratio = format(self.nan_output / len(self.df_test), ".3f")

        # Build mask of valid entries
        # mask is True if "L" and "O" values are valid (not NaN or <NA>)
        mask = (~pd.isna(self.df_test["L"])) & (~pd.isna(self.df_test[last_co]))
        # df_valid is the dataframe with only valid values for "L" and the last CO
        df_valid = self.df_test[mask]

        # Calculate metrics on valid values
        if self.output_function in ["mean", "median"]:
            self.RMSE = root_mean_squared_error(df_valid["L"], df_valid[last_co])
            global_rmse = root_mean_squared_error(df_valid["L"],
                                                  [self.global_value] * len(df_valid["L"]))
            try:
                self.rRMSE = format(self.RMSE / global_rmse, ".3f")
            except ZeroDivisionError:
                self.rRMSE = None
            self.MAE = mean_absolute_error(df_valid["L"], df_valid[last_co])
            global_mae = mean_absolute_error(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rMAE = format(self.MAE / global_mae, ".3f")
            except ZeroDivisionError:
                self.rMAE = None

            # ANOVA test
            if self.p_value_calculation:
                groups = [group["L"].values for _, group in df_valid.groupby("CC")]
                f_stat, p_value = stats.f_oneway(*groups)
                self.p_value = format(p_value, ".3f")
            else:
                self.p_value = None

        elif self.output_function == "mode":
            self.Accuracy = accuracy_score(df_valid["L"], df_valid[last_co])
            global_accuracy = accuracy_score(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rAccuracy = format(self.Accuracy - global_accuracy, ".3f")
            except ZeroDivisionError:
                self.rAccuracy = None
            self.Accuracy = format(self.Accuracy, ".3f")

            # CHI2 test
            if self.p_value_calculation:
                contingency_table = pd.crosstab(df_valid["CC"], df_valid["L"])
                chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
                self.p_value = format(p_value, ".3f")
            else:
                self.p_value = None

        new_row = None
        if self.output_function in ["mean", "median"]:
            new_row = {"CO": last_co, "RMSE": self.RMSE, "rRMSE": self.rRMSE, "MAE": self.MAE, "rMAE": self.rMAE,
                       "ANOVA p-value": self.p_value, "Missing_Outputs_pct": self.nan_output_ratio}
        elif self.output_function == "mode":
            new_row = {"CO": last_co, "Accuracy": self.Accuracy, "rAccuracy": self.rAccuracy,
                       "CHI2 p-value": self.p_value,
                       "Missing_Outputs_pct": self.nan_output_ratio}
        new_row_df = pd.DataFrame([new_row])

        self.df_metrics = pd.concat([self.df_metrics, new_row_df], ignore_index=True)

    def show_metrics(self):
        """ Show the metrics """
        # Show the metrics, if verbose and if there are metrics
        if self.verbose and self.metrics:
            print("Prediction metrics:")

            if self.output_function in ["mean", "median"]:
                print("RMSE:", self.RMSE)
                print("rRMSE:", self.rRMSE)
                print("MAE:", self.MAE)
                print("rMAE:", self.rMAE)
                print("ANOVA p-value:", self.p_value)

            elif self.output_function == "mode":
                print("Accuracy:", self.Accuracy)
                print("rAccuracy:", self.rAccuracy)
                print("CHI2 p-value:", self.p_value)

            print("Missing outputs ratio:", self.nan_output_ratio)

        self.save()

    def save(self):
        """Save files"""
        if self.verbose:
            print("\nSaving files...")

        # Take the saving start time
        t1 = time.perf_counter()

        # Save CO_testing_table.csv
        if self.save_table:
            # In test table drop every column except L, CC, O
            self.df_test = self.df_test[["L", "CC", "O"]]
            self.df_test.to_csv(self.testing_path, sep=";", index=False)

        # Save metrics file only if metrics have been calculated
        if self.metrics:
            self.df_metrics.to_csv(self.metrics_path, sep=";", index=False)

        # Take the saving end time and calculate the elapsed time
        t2 = time.perf_counter()
        elapsed = t2 - t1
        minutes = int(elapsed // 60)
        seconds = elapsed % 60

        if self.verbose:
            print("Files saved.")
            print(f"Saving elapsed time: {minutes} min {seconds:.0f} sec")

        # Show and save the graph, if verbose and if there are metrics and if metrics are iterative:
        if self.verbose and self.metrics and self.metrics_type == "iterative":
            self.plot_metrics()

    def plot_metrics(self, max_xticks=24, figsize=(10, 5)):
        """
        Plot the metric as a line graph, with CO symbols on the x-axis.
        If there are many CO values, only a subset of tick labels is shown.
        """

        # Define the variables to plot
        df = self.df_metrics
        if self.output_function in ["mean", "median"]:
            metric1 = "rMAE"
            metric2 = "rRMSE"
            p_value = "ANOVA p-value"
        else:
            metric1 = "Accuracy"
            metric2 = "rAccuracy"
            p_value = "CHI2 p-value"

        # Ensure numeric dtypes
        numeric_cols = ["RMSE", "rRMSE", "MAE", "rMAE", "ANOVA p-value", "Accuracy", "rAccuracy",
                        "CHI2 p-value", "Missing_Outputs_pct"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Plot the lines
        fig, ax = plt.subplots(figsize=figsize)
        x = range(len(df))
        # PLot the metric1 and metric2
        ax.plot(x, df[metric1], marker="", linewidth=2.0, label=metric1, color="blue")
        ax.plot(x, df[metric2], marker="", linewidth=2.0, label=metric2, color="lime")
        # Plot the p-value
        if p_value in df.columns and df[p_value].notna().any():
            ax.plot(x, df[p_value], marker="", linewidth=2.0, label=p_value, color="dimgrey")
        # Plot the missing outputs ratio
        ax.plot(x, df["Missing_Outputs_pct"], marker="", linewidth=2.0,
                label="Missing outputs ratio", color="tomato")

        # Show the legend
        ax.legend(loc="best")

        # X-axis: show CO labels, but thin them out if there are too many
        n = len(df)
        if n > max_xticks:
            step = max(1, n // max_xticks)
            tick_positions = list(range(0, n, step))
        else:
            tick_positions = list(x)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(df["CO"].iloc[tick_positions], rotation=45, ha="right")

        # Graph title
        ax.set_title("Test set metrics")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()

        # Save the graph
        fig.savefig(os.path.join(self.anag_dir, "CO_testing_metrics_graph.png"), dpi=150)

        # Show the graph
        plt.show()
