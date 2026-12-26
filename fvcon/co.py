"""
Conditional Output (CO) is a simple, non-linear and non-parametric prediction model,
that predicts a label (numerical or categorical) on the basis of the classes of its features.
CO calculates the typical value (mean, median or mode) of the label for each class combination of all its features.
If the features are not categorical, they are quantized.

Complete, runnable examples are at https://github.com/fventrella/fvcon/tree/main/examples.

Reference paper at https://doi.org/10.5281/zenodo.24942373.

Author: Francesco Ventrella.
"""


import numpy as np
import pandas as pd
import os
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score
from collections import Counter
from scipy import stats


class COfit:
    """
    Conditional Output (CO) - Fit
    """

    def __init__(self, ui):
        """
        Initialize this class with ui class, which must contain these attributes:
        self.df_train --> The pandas dataframe for training
        self.output_dir --> The path of the output directory
        self.label --> The name of the field which contains the label
        self.output_function --> The output type: "mean", "median" or "mode"
        self.resolution --> The integer value of resolution (at least 1)
        self.apply_resolution_to_ints --> True if resolution is applied to ints, otherwise False
        self.save_table --> True to save the training table, otherwise False
        self.verbose --> True to keep messages, otherwise False
        """
        try:
            self.ui = ui
            self.df_train = ui.df_train.copy()
            self.output_dir = ui.output_dir
            self.label = ui.label
            self.output_function = ui.output_function.lower()
            self.resolution = ui.resolution
            self.apply_resolution_to_ints = ui.apply_resolution_to_ints
            self.save_table = ui.save_table
            self.verbose = ui.verbose
            self.training_path = os.path.join(self.output_dir, "CO_training_table.csv")
            self.anag_path = os.path.join(self.output_dir, "CO_anag.csv")
            self.output_table_path = os.path.join(self.output_dir, "CO_output_table.csv")
            self.metrics_path = os.path.join(self.output_dir, "CO_training_metrics.csv")
            self.model_path = os.path.join(self.output_dir, "CO_model.txt")
            self.df_anag = None
            self.label_type = None
            self.global_value = None
            self.lookup = None
            self.feature_names = None
            self.X = None
            self.output = None
            self.metrics = True
            self.RMSE = None
            self.rRMSE = None
            self.MAE = None
            self.rMAE = None
            self.Accuracy = None
            self.rAccuracy = None
            self.p_value = None
            self.df_metrics = None
        except:
            raise ValueError(
              "❌ Initialize this class with ui class, which must contain these attributes:\n"
              "self.df_train --> The pandas dataframe for training\n"
              "self.output_dir --> The path of the output directory\n"
              "self.label --> The name of the field which contains the label\n"
              "self.output_function --> The output type: mean, median or mode\n"
              "self.resolution --> The integer value of resolution (at least 1)\n"
              "self.apply_resolution_to_ints --> True if resolution is applied to ints, otherwise False\n"
              "self.save_table --> True to save the training table, otherwise False\n"
              "self.verbose --> True to keep messages, otherwise False")

    def run(self):
        """Run the CO training procedure if the class initialization is complete"""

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

        # Check if output type is "mean" or "median" or "mode"
        if self.output_function not in ["mean", "median", "mode"]:
            raise ValueError("❌ The output type is not \"mean\", \"median\" or \"mode\"")

        # Check if resolution is a positive integer
        if str(self.resolution).isdigit() and int(self.resolution) > 0:
            pass
        else:
            raise ValueError("❌ The resolution is not a positive integer")

        # Check if apply_resolution_to_ints is True or False
        if not isinstance(self.apply_resolution_to_ints, bool):
            raise ValueError("❌ The apply_resolution_to_ints is not True or False")

        # Check if save_table is True or False
        if not isinstance(self.save_table, bool):
            raise ValueError("❌ The save_table is not True or False")

        # Check if verbose is True or False
        if not isinstance(self.verbose, bool):
            raise ValueError("❌ Verbose is not True or False")

        self.create_model_file()

    def create_model_file(self):
        with open(self.model_path, "w") as f:
            f.write(f"variable;value\n")
            f.write(f"Model;CO\n")
            f.write(f"Label;{self.label}\n")
            f.write(f"Output function;{self.output_function}\n")
            f.write(f"Resolution;{self.resolution}\n")
            f.write(f"Apply resolution to ints;{self.apply_resolution_to_ints}\n")
        if self.verbose:
            # Print CO_model.csv infos
            df_model = pd.read_csv(self.model_path, sep=';')
            df_str = df_model.astype(str)
            for _, row in df_str.iterrows():
                print(': '.join(row.values))
            print("")
        self.create_anag_table()

    def create_anag_table(self):
        """Create 'CO_anag.csv' with predefined columns and fill it with training column names."""
        headers = [
            "original_name", "label", "output_type", "global_output", "original_type",
            "min", "max", "resolution", "new_name"
        ]

        # Create df_anag
        self.df_anag = pd.DataFrame(
            {col: pd.NA for col in headers},
            index=range(len(self.df_train.columns))
        )

        # Store in df_anag the column names of the train table as strings, under "original_name"
        column_names = pd.Index(self.df_train.columns).astype(str)
        self.df_anag["original_name"] = pd.Series(column_names, dtype="string")

        self.mark_label_variable()

    def mark_label_variable(self):
        """Mark which variable is the label in CO_anag.csv."""
        self.df_anag["label"] = self.df_anag["original_name"].apply(
            lambda x: "y" if str(x) == str(self.label) else "n"
        )
        self.fill_output_type()

    def fill_output_type(self):
        """Write the label type of output"""
        # Specify that "output_type" column contains strings, but preserve empty values as empty
        self.df_anag["output_type"] = self.df_anag["output_type"].astype("string")
        # Write the label type of output in the "output_type" column
        for idx, row in self.df_anag.iterrows():
            if row["label"] == "y":
                self.df_anag.at[idx, "output_type"] = self.output_function
        self.fill_original_types()

    def fill_original_types(self):
        """Detect each variable’s type ('int', 'float', 'string')."""
        type_map = {}
        for col in self.df_train.columns:
            dtype = self.df_train[col].dtype
            if pd.api.types.is_integer_dtype(dtype):
                type_map[col] = "int"
            elif pd.api.types.is_float_dtype(dtype):
                type_map[col] = "float"
            else:
                type_map[col] = "string"

        # Fill the original type column
        self.df_anag["original_type"] = self.df_anag["original_name"].map(type_map)

        # Determine the label type
        self.label_type = self.df_anag.loc[self.df_anag["label"] == "y", "original_type"].iloc[0]

        self.fill_global_output()

    def fill_global_output(self):
        """Write the global output of the label"""
        y = self.df_train[self.label]

        # Specify that "global_output" column contains strings if the label type is "string"
        if self.label_type == "string":
            self.df_anag["global_output"] = self.df_anag["global_output"].astype("string")

        if self.output_function == "mean":
            self.global_value = y.mean()
        elif self.output_function == "median":
            self.global_value = y.median()
        elif self.output_function == "mode":
            self.global_value = Counter(y).most_common(1)[0][0]

        for idx, row in self.df_anag.iterrows():
            if row["label"] == "y":
                self.df_anag.at[idx, "global_output"] = self.global_value
        self.fill_min()

    def fill_min(self):
        """Write the minimum for numeric variables."""
        for idx, row in self.df_anag.iterrows():
            if row["original_type"] in ["int", "float"]:
                self.df_anag.at[idx, "min"] = self.df_train[row["original_name"]].min()
        self.fill_max()

    def fill_max(self):
        """Write the maximum for numeric variables."""
        for idx, row in self.df_anag.iterrows():
            if row["original_type"] in ["int", "float"]:
                self.df_anag.at[idx, "max"] = self.df_train[row["original_name"]].max()
        self.apply_quantization()

    def apply_quantization(self):
        """
        Quantize numerical features (equal-width binning).
        The label column is excluded.
        """
        # --- Parameters ---
        resolution = int(self.resolution)
        apply_to_ints = self.apply_resolution_to_ints
        label_name = self.label.strip()

        # --- Set the resolution column as Int64 ---
        self.df_anag["resolution"] = self.df_anag["resolution"].astype("Int64")

        # --- Select numeric columns and exclude the label ---
        numeric_cols = self.df_train.select_dtypes(include=["Int64", "int64", "float64"]).columns.tolist()
        numeric_features = [col for col in numeric_cols if col.strip().lower() != label_name.lower()]

        # --- Apply quantization ---
        quantized_vars = []  # to store which columns were quantized
        for col in numeric_features:
            if self.df_train[col].dtype in ["Int64","int64"] and not apply_to_ints:
                continue  # skip integer vars if user selected False

            try:
                # Apply equal width binning
                self.df_train[col] = pd.cut(self.df_train[col], bins=resolution, labels=False, duplicates='drop')
                # Set the column type as Int64 to express empty values as <NA>
                self.df_train[col] = self.df_train[col].astype("Int64")
                # Write the resolution value in the "resolution" column in the anag table
                self.df_anag.loc[self.df_anag["original_name"] == col, "resolution"] = resolution
                quantized_vars.append(col)
            except Exception as e:
                print(f"⚠️ Could not quantize column '{col}': {e}")

        # --- Print summary ---
        if self.verbose:
            print(f"Quantization applied with {resolution} bins.")
            print(f"Applied to {'all numeric variables' if apply_to_ints else 'only float variables'}.")

        self.rename_columns()

    def rename_columns(self):
        """Rename columns (label → L, features → F1, F2, ...), update anag table."""
        label_name = self.label.strip()

        # Build new column mapping
        new_columns = {}
        feature_count = 1
        for col in self.df_train.columns:
            if col == label_name:
                new_columns[col] = "L"
            else:
                new_columns[col] = f"F{feature_count}"
                feature_count += 1

        self.df_train.rename(columns=new_columns, inplace=True)
        self.df_train = self.df_train[[col for col in self.df_train.columns if col != "L"] + ["L"]]

        self.df_anag["new_name"] = self.df_anag["new_name"].astype("string")
        for original_name, new_name in new_columns.items():
            self.df_anag.loc[self.df_anag["original_name"] == original_name, "new_name"] = new_name

        # Defragment the data frame to speed it up
        self.df_train = self.df_train.copy()

        self.train()

    def train(self):
        """
        Train the CO model.
        """

        if self.verbose:
            print("\nTraining started...")

        # Store in "X" the features data
        self.X = self.df_train[[col for col in self.df_train.columns if col not in ["L", "O", "CC"]]]

        # Fill the "CC" column with the features concatenation
        self.df_train["CC"] = self.X.astype(str).apply("|".join, axis=1)
        # Ensure CC is a string, even with only 1 value
        self.df_train["CC"] = self.df_train["CC"] + "|"

        # Choose output function
        output_func = None
        if self.output_function == "mean":
            output_func = "mean"
        elif self.output_function == "median":
            output_func = "median"
        elif self.output_function == "mode":
            output_func = lambda s: Counter(s).most_common(1)[0][0]
            # If there are many modes, the selected one is the first (by position)

        # Build the Output Table
        self.lookup = (
            self.df_train
            .groupby("CC")["L"]
            .apply(output_func)
            .reset_index(name="Output")
        )

        # Build a lookup dictionary from the output table: {CC: Output}
        cc_to_output = self.lookup.set_index("CC")["Output"].to_dict()

        # Map the Output values into df_train["O"]
        self.df_train["O"] = self.df_train["CC"].map(cc_to_output)

        # Set self.output = "O" column, to retrieve the output outside the class
        self.output = self.df_train["O"]

        if self.verbose:
            print("Model trained.\n")

        self.calculate_metrics()

    def calculate_metrics(self):
        """
        If verbosity is on, print and save the metrics.
        The metrics depend on the output function:
        Mean, Median --> RMSE, rRMSE, MAE, rMAE
        Mode --> Accuracy, rAccuracy
        Note:
        rRMSE = (model RMSE) / (global mean RMSE)
        rMAE = (model MAE) / (global median MAE)
        rAccuracy = (model Accuracy) / (global mode Accuracy)
        """
        # If verbosity is off, skip the metrics and save files
        if not self.verbose:
            self.metrics = False
            self.save()
            return # Exit
        else:
            print("Training metrics:")

        # Build mask of valid entries
        # mask is True if "L" and "O" values are valid (not NaN or <NA>)
        mask = (~pd.isna(self.df_train["L"])) & (~pd.isna(self.df_train["O"]))
        # df_valid is the dataframe with only valid values for "L" and "O"
        df_valid = self.df_train[mask]

        # Calculate metrics on valid values
        if self.output_function in ["mean", "median"]:
            self.RMSE = root_mean_squared_error(df_valid["L"], df_valid["O"])
            global_rmse = root_mean_squared_error(df_valid["L"],
                                                  [self.global_value] * len(df_valid["L"]))
            try:
                self.rRMSE = format(self.RMSE / global_rmse, ".1%")
            except ZeroDivisionError:
                self.rRMSE = None
            self.MAE = mean_absolute_error(df_valid["L"], df_valid["O"])
            global_mae = mean_absolute_error(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rMAE = format(self.MAE / global_mae, ".1%")
            except ZeroDivisionError:
                self.rMAE = None
            # ANOVA test
            groups = [group["L"].values for _, group in df_valid.groupby("CC")]
            f_stat, p_value = stats.f_oneway(*groups)
            self.p_value = format(p_value, ".1%")
            print("RMSE:", self.RMSE)
            print("rRMSE:", self.rRMSE)
            print("MAE:", self.MAE)
            print("rMAE:", self.rMAE)
            print("ANOVA p-value:", self.p_value)

        elif self.output_function == "mode":
            self.Accuracy = accuracy_score(df_valid["L"], df_valid["O"])
            global_accuracy = accuracy_score(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rAccuracy = format(self.Accuracy / global_accuracy, ".1%")
            except ZeroDivisionError:
                self.rAccuracy = None
            self.Accuracy = format(self.Accuracy, ".1%")
            # CHI2 test
            contingency_table = pd.crosstab(df_valid["CC"], df_valid["L"])
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
            self.p_value = format(p_value, ".1%")
            print("Accuracy:", self.Accuracy)
            print("rAccuracy:", self.rAccuracy)
            print("CHI2 p-value:", self.p_value)

        new_row = None
        if self.output_function in ["mean", "median"]:
            new_row = {"Scope": "training", "RMSE": self.RMSE, "rRMSE": self.rRMSE, "MAE": self.MAE, "rMAE": self.rMAE, "ANOVA p-value": self.p_value}
        elif self.output_function == "mode":
            new_row = {"Scope": "training", "Accuracy": self.Accuracy, "rAccuracy": self.rAccuracy, "CHI2 p-value": self.p_value}
        new_row_df = pd.DataFrame([new_row])

        self.df_metrics = pd.concat([new_row_df], ignore_index=False)

        self.save()

    def save(self):
        """Save files"""

        # Save CO_output_table.csv
        self.lookup.to_csv(self.output_table_path, sep=";", index=False)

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

        return # Exit


class COpredict:
    """
    Conditional Output (CO) - Predict
    """

    def __init__(self, ui):
        """
        Initialize this class with ui class, which must contain these attributes:
        self.df_test --> The pandas dataframe for testing
        self.anag_dir --> The path of "CO_anag.csv" and "CO_output_table.csv"
        self.replace_missing_predictions --> True to replace missing predictions, False to leave them empty
        self.save_table --> True to save the testing table, otherwise False
        self.verbose --> True to keep messages, otherwise False
        """
        try:
            self.ui = ui
            self.df_test = ui.df_test.copy()
            self.anag_dir = ui.anag_dir
            self.replace_missing_predictions = ui.replace_missing_predictions
            self.save_table = ui.save_table
            self.verbose = ui.verbose
            self.testing_path = os.path.join(self.anag_dir, "CO_testing_table.csv")
            self.anag_path = os.path.join(self.anag_dir, "CO_anag.csv")
            self.output_table_path = os.path.join(self.anag_dir, "CO_output_table.csv")
            self.metrics_path = os.path.join(self.anag_dir, "CO_testing_metrics.csv")
            self.df_anag = None
            self.df_output_table = None
            self.label_type = None
            self.output_function = None
            self.resolution = None
            self.quantized_vars = None
            self.nan_output = None
            self.nan_output_ratio = None
            self.global_value = None
            self.X = None
            self.output = None
            self.metrics = True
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
            "self.df_test --> The pandas dataframe for testing\n"
            "self.anag_dir --> The path of CO_anag.csv and CO_output_table.csv\n"
            "self.replace_missing_predictions --> True to replace missing predictions, False to leave them empty\n"
            "self.save_table --> True to save the testing table, otherwise False\n"
            "self.verbose --> True to keep messages, otherwise False")

    def run(self):
        """Run the CO testing procedure if the class initialization is complete"""

        # Check if the test table is a pandas dataframe
        if not isinstance(self.df_test, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(self.df_test).__name__}")

        # Check if anag_dir contains CO_anag.csv and CO_output_table.csv files
        anag_test = os.path.join(self.anag_dir, "CO_anag.csv")
        output_table_test = os.path.join(self.anag_dir, "CO_output_table.csv")
        if os.path.exists(anag_test) and os.path.exists(output_table_test):
            pass
        else:
            raise ValueError("❌ Invalid directory of CO_anag.csv and CO_output_table.csv files.")

        # Check if replace_missing_predictions is True or False
        if not isinstance(self.replace_missing_predictions, bool):
            raise ValueError("❌ The replace_missing_predictions is not True or False")

        # Check if save_table is True or False
        if not isinstance(self.save_table, bool):
            raise ValueError("❌ The save_table is not True or False")

        # Check if verbose is True or False
        if not isinstance(self.verbose, bool):
            raise ValueError("❌ Verbose is not True or False")

        self.load_anag()

    def load_anag(self):
        """Load CO_anag.csv"""
        self.df_anag = pd.read_csv(self.anag_path, sep=";")
        self.load_output_table()

    def load_output_table(self):
        """Load CO_output_table.csv"""
        self.df_output_table = pd.read_csv(self.output_table_path, sep=";")
        self.find_label_original_type()

    def find_label_original_type(self):
        """Find the label original type"""
        self.label_type = self.df_anag.loc[self.df_anag["new_name"] == "L", "original_type"].iloc[0]
        self.apply_quantization()

    def apply_quantization(self):
        """
        Find in anag table which features are quantized, and apply quantization (equal-width binning).
        """
        # Set the variable names as strings
        self.df_anag["original_name"] = self.df_anag["original_name"].astype(str)

        # Convert the column names of df_test to strings
        self.df_test.columns = self.df_test.columns.astype(str)

        # Check if all 'resolution' values are empty (zero or NaN)
        if self.df_anag["resolution"].fillna(0).eq(0).all():
            if self.verbose:
                print("No quantization applied\n")
        else:
            # Store the first non-zero resolution value as an integer
            self.df_anag["resolution"] = self.df_anag["resolution"].astype("Int64")
            self.resolution = int(self.df_anag.loc[self.df_anag["resolution"] != 0, "resolution"].iloc[0])

            # Store list of 'original_name' where resolution is non-empty and non-zero
            self.quantized_vars = self.df_anag.loc[
                (self.df_anag["resolution"].notna()) & (self.df_anag["resolution"] != 0),
                str("original_name")
            ].tolist()

            for col in self.quantized_vars:
                # Retrieve min and max for this feature from df_anag
                row = self.df_anag.loc[self.df_anag["original_name"] == col].iloc[0]
                f_min = row["min"]
                f_max = row["max"]

                # Compute bin edges (equal-width)
                bins = np.linspace(f_min, f_max, self.resolution + 1)

                # Apply equal-width binning using predefined range
                self.df_test[col] = pd.cut(
                    self.df_test[col],
                    bins=bins,
                    labels=False,
                    include_lowest=True,
                    duplicates="drop"
                ).astype("Int64")  # int or NaN

                # Set the column type as Int64 to express empty values as <NA>
                self.df_test[col] = self.df_test[col].astype("Int64")

            if self.verbose:
                print(f"Resolution: {self.resolution} bins\n")
        self.rename_columns()

    def rename_columns(self):
        """Rename columns as in anag table"""
        self.df_test = self.df_test.rename(
            columns=self.df_anag.set_index("original_name")["new_name"].to_dict()
        )

        # Defragment the data frame to speed it up
        self.df_test = self.df_test.copy()

        self.find_output_type()

    def find_output_type(self):
        """Find the output type in the anag table"""
        self.output_function = self.df_anag["output_type"].dropna().iloc[0]
        self.find_global_value()

    def find_global_value(self):
        """Find the global value in the anag table"""
        self.global_value = self.df_anag["global_output"].dropna().iloc[0]
        self.predict()

    def predict(self):
        """
        Predict the label on the basis of the output table.
        """
        if self.verbose:
            print("Prediction started...")

        # Store in "X" the features data
        self.X = self.df_test[[col for col in self.df_test.columns if col not in ["L", "O", "CC"]]]

        # Fill the "CC" column with the features concatenation
        self.df_test["CC"] = self.X.astype(str).apply("|".join, axis=1)
        # Ensure CC is a string, even with only 1 value
        self.df_test["CC"] = self.df_test["CC"] + "|"

        # Build a lookup dictionary from the output table: {CC: Output}
        cc_to_output = self.df_output_table.set_index("CC")["Output"].to_dict()

        # Map the Output values into df_test["O"]
        self.df_test["O"] = self.df_test["CC"].map(cc_to_output)

        if self.replace_missing_predictions:
            # Fill the missing outputs with the train set global value
            self.df_test["O"] = self.df_test["O"].fillna(self.global_value)

        # Set self.output = "O" column, to retrieve the output outside the class
        self.output = self.df_test["O"]

        if self.verbose:
            print("Prediction ended.\n")

        self.calculate_missing_ratio()

    def calculate_missing_ratio(self):
        """Calculate the number of NaN outputs and their ratio with the total rows"""
        self.nan_output = self.df_test["O"].isna().sum()
        self.nan_output_ratio = format(self.nan_output / len(self.df_test), ".1%")
        self.check_for_label_presence()

    def check_for_label_presence(self):
        # Check if there is the label, otherwise skip the metrics calculation
        if "L" in self.df_test.columns:
            self.check_for_label_emptiness()
        else:
            if self.verbose:
                print("No test set metrics, no label found.\n")
            self.metrics = False
            self.save()

    def check_for_label_emptiness(self):
        # Check if the label is empty, in that case skip the metrics calculation
        if self.df_test["L"].notna().any():
            self.calculate_metrics()
        else:
            if self.verbose:
                print("No test set metrics, the label is empty.\n")
            self.metrics = False
            self.save()

    def calculate_metrics(self):
        """
        If verbosity is on, print and save the metrics.
        The metrics depend on the output function:
        Mean, Median --> RMSE, rRMSE, MAE, rMAE
        Mode --> Accuracy, rAccuracy
        Note:
        rRMSE = (model RMSE) / (global mean RMSE)
        rMAE = (model MAE) / (global median MAE)
        rAccuracy = (model Accuracy) / (global mode Accuracy)
        """
        # If verbosity is off, skip the metrics and save files
        if not self.verbose:
            self.metrics = False
            self.save()
            return  # Exit
        else:
            print("Prediction metrics:")

        # Build mask of valid entries
        # mask is True if "L" and "O" values are valid (not NaN or <NA>)
        mask = (~pd.isna(self.df_test["L"])) & (~pd.isna(self.df_test["O"]))
        # df_valid is the dataframe with only valid values for "L" and "O"
        df_valid = self.df_test[mask]

        # Calculate metrics on valid values
        if self.output_function in ["mean", "median"]:
            self.RMSE = root_mean_squared_error(df_valid["L"], df_valid["O"])
            global_rmse = root_mean_squared_error(df_valid["L"],
                                                  [self.global_value] * len(df_valid["L"]))
            try:
                self.rRMSE = format(self.RMSE / global_rmse, ".1%")
            except ZeroDivisionError:
                self.rRMSE = None
            self.MAE = mean_absolute_error(df_valid["L"], df_valid["O"])
            global_mae = mean_absolute_error(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rMAE = format(self.MAE / global_mae, ".1%")
            except ZeroDivisionError:
                self.rMAE = None
            # ANOVA test
            groups = [group["L"].values for _, group in df_valid.groupby("CC")]
            f_stat, p_value = stats.f_oneway(*groups)
            self.p_value = format(p_value, ".1%")
            print("RMSE:", self.RMSE)
            print("rRMSE:", self.rRMSE)
            print("MAE:", self.MAE)
            print("rMAE:", self.rMAE)
            print("ANOVA p-value:", self.p_value)

        elif self.output_function == "mode":
            self.Accuracy = accuracy_score(df_valid["L"], df_valid["O"])
            global_accuracy = accuracy_score(df_valid["L"],
                                             [self.global_value] * len(df_valid["L"]))
            try:
                self.rAccuracy = format(self.Accuracy / global_accuracy, ".1%")
            except ZeroDivisionError:
                self.rAccuracy = None
            self.Accuracy = format(self.Accuracy, ".1%")
            # CHI2 test
            contingency_table = pd.crosstab(df_valid["CC"], df_valid["L"])
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
            self.p_value = format(p_value, ".1%")
            print("Accuracy:", self.Accuracy)
            print("rAccuracy:", self.rAccuracy)
            print("CHI2 p-value:", self.p_value)

        print("Missing_Outputs_pct:", self.nan_output_ratio)

        new_row = None
        if self.output_function in ["mean", "median"]:
            new_row = {"Scope": "testing", "RMSE": self.RMSE, "rRMSE": self.rRMSE, "MAE": self.MAE, "rMAE": self.rMAE,
                       "ANOVA p-value": self.p_value, "Missing_Outputs_pct": self.nan_output_ratio}
        elif self.output_function == "mode":
            new_row = {"Scope": "testing", "Accuracy": self.Accuracy, "rAccuracy": self.rAccuracy,
                       "CHI2 p-value": self.p_value,
                       "Missing_Outputs_pct": self.nan_output_ratio}
        new_row_df = pd.DataFrame([new_row])

        self.df_metrics = pd.concat([new_row_df], ignore_index=False)

        self.save()

    def save(self):
        """Save files"""

        # Save CO_testing_table.csv
        if self.save_table:
            # In test table drop every column except L, CC, O
            self.df_test = self.df_test[["L", "CC", "O"]]
            self.df_test.to_csv(self.testing_path, sep=";", index=False)

        # Save metrics file only if metrics have been calculated
        if self.metrics:
            self.df_metrics.to_csv(self.metrics_path, sep=";", index=False)

        return  # Exit
