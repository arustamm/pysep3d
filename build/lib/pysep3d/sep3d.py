from .step import ProcessingStep, ReaderStep, WriterStep
from typing import Dict, Union
import dask.dataframe as dd
from typing import List, Optional, Dict, Union, Any
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.signal import butter, sosfiltfilt, sosfilt


class PyArrowReader(ReaderStep):
    """
    Step to configure reading a Parquet dataset into a Dask DataFrame,
    allowing column selection. This must be the first step in the pipeline.
    """
    def __init__(self, 
                 path: str, 
                 columns: Optional[List[str]] = None, 
                 window_pars: Optional[Dict[str, Dict[str, Any]]] = {}):
        kw = {
            "dtype_backend" : "pyarrow",
            "split_row_groups" : True,
            "ignore_metadata_file" : False,
            "parquet_file_extension" : None,
            "arrow_to_pandas" : {
                "split_blocks" : True,
                "self_destruct" : True,
                "ignore_metadata" : False,
            },
        }
        super().__init__(path=path, columns=columns, engine=None, window_pars=window_pars, **kw)
        self.to_object = AsType({'data': object})

    def create(self) -> dd.DataFrame:
        ddf = super().create()
        return self.to_object.apply(ddf)

class PyArrowWriter(WriterStep):
    """
    Step to configure reading a Parquet dataset into a Dask DataFrame,
    allowing column selection. This must be the first step in the pipeline.
    """
    def __init__(self, 
                 path: str, 
                 batch = None,
                 **kwargs):
        self.path = path
        self.parq_kw = kwargs
        self.batch = batch
        if self.batch is not None:
            def partition_namer(partition_idx: int) -> str:
                return f"{self.batch}_part.{partition_idx}.pq"
        else:
            def partition_namer(partition_idx: int) -> str:
                return f"part.{partition_idx}.pq"
        self.name_function = partition_namer
        super().__init__(path, **self.parq_kw)
        self.to_pyarrow = AsType({'data': pd.ArrowDtype(pa.list_(pa.float32()))})

    def write(self, ddf: dd.DataFrame) -> dd.DataFrame:
        ddf = self.to_pyarrow.apply(ddf)
        return ddf.to_parquet(
                self.path,
                engine='pyarrow',
                write_index=True,
                compute=True,
                store_schema=False, # this is a workaround for the bug in pyarrow to pandas conversion
                name_function=self.name_function,
                **self.parq_kw
            )

class Sep3DStep(ProcessingStep):
    """
    Base class for all steps in the Sep3D pipeline.
    Each step must implement the apply() method that takes a Dask DataFrame
    and returns a transformed Dask DataFrame.
    """
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)
        self.schema_updates: Dict[str, pa.DataType] = {}
    
    def set_meta(self, ddf: dd.DataFrame) -> dd.DataFrame:
        """
        Enforces schema on the Dask DataFrame using map_partitions.
        This is called after a step's transformation (like Bin.apply)
        to stabilize the metadata before a shuffle (like Sort.apply).
        """
        # 1. Start with the input DataFrame's columns
        meta_dict = {}
        for col in ddf.columns:
            # Try to get the PyArrow type from the existing Dask metadata
            meta_dict[col] = pd.Series([], dtype=ddf._meta[col].dtype)
            
        # 2. Apply any step-specific schema updates
        for col, pa_type in self.schema_updates.items():
            if col in ddf.columns:
                # Use the PyArrow type's Pandas/NumPy equivalent for the metadata Series
                meta_dict[col] = pd.Series([], dtype=pd.ArrowDtype(pa_type))
            # Note: This automatically handles new columns created in 'apply'

        # 3. Create the final Pandas metadata object
        new_meta = pd.DataFrame(meta_dict)

        # 4. Apply map_partitions (the zero-cost schema enforcement)
        def pass_through(df: pd.DataFrame) -> pd.DataFrame:
            return df
        
        # NOTE: map_partitions is preferred for forcing metadata before a shuffle
        return ddf.map_partitions(pass_through, meta=new_meta)
        
class AsType(Sep3DStep):
    """
    Converts specified columns to a new dtype using .astype().
    This is used to convert pyarrow lists to 'object' (safe for
    shuffles) and then convert 'object' back to pyarrow lists.
    """
    def __init__(self, col_map: Dict[str, Any]):
        """
        Args:
            col_map: A dictionary of {column_name: new_dtype}
                     e.g., {"data": "object"}
                     or   {"data": pd.ArrowDtype(pa.list_(pa.float32()))}
        """
        super().__init__("AsType", col_map=col_map)
        self.col_map = col_map

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # 1. Define the new metadata for Dask
        new_meta = ddf._meta.copy()
        for col, new_dtype in self.col_map.items():
            new_meta[col] = pd.Series([], dtype=new_dtype)
        
        # 2. Define the function that runs on each partition
        def convert_partition(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy() # Avoid SettingWithCopyWarning
            for col, new_dtype in self.col_map.items():
                if col in df.columns:
                    # This .astype() call does all the work
                    df[col] = df[col].astype(new_dtype)
            return df

        # 3. Apply the conversion to all partitions
        return ddf.map_partitions(convert_partition, meta=new_meta)

class ComplexToFloat(Sep3DStep):
    """
    Converts a column of complex values (e.g., complex64) into interleaved 
    float values (e.g., float32) using a view. 
    
    The resulting array length will be 2 * ns.
    Layout: [Real_0, Imag_0, Real_1, Imag_1, ...]
    """
    def __init__(self, col: str = 'data'):
        super().__init__("ComplexToFloat", col=col)
        self.col = col

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:

        def _view_as_float(df: pd.DataFrame) -> pd.DataFrame:

            matrix = np.stack(np.asarray(df[self.col].values))
            
            # The last dimension doubles in size.
            if matrix.dtype == np.complex64:
                float_matrix = matrix.view(np.float32)
            elif matrix.dtype == np.complex128:
                float_matrix = matrix.view(np.float64)
            else:
                raise ValueError(f"Unsupported complex dtype: {matrix.dtype}")

            df = df.copy()
            df[self.col] = list(float_matrix)
            return df

        return ddf.map_partitions(_view_as_float, meta=ddf._meta)


class FloatToComplex(Sep3DStep):
    """
    Reconstructs complex values from interleaved float values.
    The resulting array length will be ns / 2.
    """
    def __init__(self, col: str = 'data'):
        super().__init__("FloatToComplex", col=col)
        self.col = col

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:

        def _view_as_complex(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty or len(df) == 0:
                return df
            matrix = np.stack(np.asarray(df[self.col].values))
            
            if matrix.dtype == np.float32:
                complex_matrix = matrix.view(np.complex64)
            elif matrix.dtype == np.float64:
                complex_matrix = matrix.view(np.complex128)
            else:
                raise ValueError(f"Unsupported complex dtype: {matrix.dtype}")

            df = df.copy()
            df[self.col] = list(complex_matrix)
            return df

        return ddf.map_partitions(_view_as_complex, meta=ddf)

class Window(Sep3DStep):

    def __init__(self, params: Dict[str, Dict[str, Union[int, float]]]):
        super().__init__("Window", params=params)
        self.params = params

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        filter_conditions = []
        
        for col_name, params in self.params.items():
            if col_name not in ddf.columns:
                print(f"Warning: Column '{col_name}' not found in Dask DataFrame. Skipping filter.")
                continue

            # Build the conditions
            if 'min' in params:
                filter_conditions.append(f"{col_name} >= {params['min']}")
            if 'max' in params:
                filter_conditions.append(f"{col_name} <= {params['max']}")
        
        if not filter_conditions:
            print("Warning: No coordinate filters defined. Returning original Dask DataFrame.")
            return ddf

        full_query = " and ".join(filter_conditions)
        
        # Apply the filter using Dask's .query()
        return ddf.query(full_query)

class Bin(Sep3DStep):
    """
    Calculates bin indices for specified keys onto a regular grid.
    This step is embarrassingly parallel (no shuffle).
    """
    def __init__(self, keys: List[str], grid_params: List[Dict[str, float]]):
        super().__init__("Bin", keys=keys, grid_params=grid_params)
        self.keys = keys
        self.grid_params = grid_params

    def apply(self, ddf: dd.DataFrame, meta=None) -> dd.DataFrame:
        
        # We build a dictionary of new columns for Dask's .assign()
        new_columns = {}
        bin_cols = []
        
        for key, params in zip(self.keys, self.grid_params):
            og = params['og']
            dg = float(params['dg'])
            ng = params['ng']
            bin_col_name = f'bin_{key}'
            bin_cols.append(bin_col_name)

            def make_bin_function(key_name, og_val, dg_val, ng_val):
                return lambda df: np.clip(
                    np.floor((df[key_name] - og_val) / dg_val).astype(np.int32), 
                    0, 
                    ng_val - 1
                )
            
            # Apply the bin calculation for this specific key
            ddf = ddf.assign(**{bin_col_name: make_bin_function(key, og, dg, ng)})

        return ddf
    
class Sort(Sep3DStep):
    """
    Sorts the Dask DataFrame globally by the specified bin keys.
    This triggers a Dask shuffle operation (expensive).
    """
    def __init__(self, keys: str):
        super().__init__("Sort", keys=keys)
        self.keys = keys

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        return ddf.sort_values(self.keys)
        
class SetIndex(Sep3DStep):
    """
    Set the Dask DataFrame index to the specified key.
    """
    def __init__(self, key: str, sorted=True, sort: bool = False):
        super().__init__("SetIndex", key=key, sorted=sorted, sort=sort)
        self.key = key
        self.sorted = sorted
        self.sort = sort

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        return ddf.set_index(self.key, sorted=self.sorted, sort=self.sort)
    
class Stack(Sep3DStep):
    """Stacks traces and averages header values within each bin."""
    def __init__(self, group_by: List[str], data_column: str = 'data'):
        super().__init__("Stack", group_by=group_by, data_column=data_column)
        self.group_by = group_by
        self.data_column = data_column

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # Define metadata for the output of the _stack_and_avg function (BEFORE reset_index)
        apply_meta = {}
        apply_meta[self.data_column] = object
        apply_meta['fold'] = np.int64
        for col in ddf.columns:
            if col not in [self.data_column] and col not in self.group_by:
                if pd.api.types.is_numeric_dtype(ddf[col].dtype):
                    apply_meta[col] = np.float64 
                else:
                    apply_meta[col] = ddf[col].dtype
        
        def _stack_and_avg(group: pd.DataFrame) -> pd.Series:
            numeric_means = group.mean(numeric_only=True)
            traces = np.vstack(group[self.data_column].values)
            stacked_data = np.mean(traces, axis=0)
            fold_count = len(group)
            non_numeric_vals = {col: group[col].iloc[0] for col in group.select_dtypes(exclude=np.number).columns if col != self.data_column}
            
            output_dict = {}
            for col_name in apply_meta.keys():
                if col_name == self.data_column: output_dict[col_name] = stacked_data
                elif col_name == 'fold': output_dict[col_name] = fold_count
                elif col_name in numeric_means: output_dict[col_name] = numeric_means[col_name]
                elif col_name in non_numeric_vals: output_dict[col_name] = non_numeric_vals[col_name]
            return pd.Series(output_dict)

        # Perform the groupby-apply-reset_index chain
        stacked_ddf = ddf.groupby(self.group_by).apply(_stack_and_avg, meta=apply_meta, include_groups=False)
        result_ddf = stacked_ddf.reset_index()

        # --- FIX: Explicitly define the FINAL metadata after reset_index ---
        # This is the crucial part that solves the metadata error.
        final_meta = pd.DataFrame()
        # 1. Add the grouping keys that were turned into columns by reset_index()
        for col in self.group_by:
            final_meta[col] = pd.Series(dtype=ddf[col].dtype)
        # 2. Add the columns from the apply function's result
        for col, dtype in apply_meta.items():
            final_meta[col] = pd.Series(dtype=dtype)

        # Enforce the correct final metadata structure on the result.
        # This tells Dask exactly what the DataFrame looks like now.
        return result_ddf.map_partitions(lambda part: part, meta=final_meta)
    

class Infill(Sep3DStep):
    """
    Fills missing bins with empty traces for each group.
    This step should be run after Binning and Stacking.
    """
    def __init__(self, grid_params: List[Dict[str, Any]], ns: int, 
                 infill_by: Union[str, List[str]],
                 bin_cols: List[str] = ['bin_sx', 'bin_sy']):
        super().__init__("Infill", grid_params=grid_params, ns=ns, infill_by=infill_by)
        self.grid_params = grid_params
        self.ns = ns
        self.bin_cols = bin_cols
        # Robustly handle whether infill_by is a string or a list of strings.
        if isinstance(infill_by, str):
            self.infill_by = [infill_by]
        else:
            self.infill_by = infill_by
        
        # Create the full, complete grid of bin indices
        ng_x = grid_params[0]['ng']
        ng_y = grid_params[1]['ng']
        x_bins = np.arange(ng_x)
        y_bins = np.arange(ng_y)
        self.full_grid_index = pd.MultiIndex.from_product([x_bins, y_bins], names=self.bin_cols)

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        # The output schema is identical to the input schema
        meta = ddf._meta
        final_column_order = meta.columns.tolist()

        def _infill_group(group: pd.DataFrame) -> pd.DataFrame:
            # This check handles cases where a partition might receive an empty group
            if group.empty:
                return group

            # --- FIX: Get the group ID from `group.name` instead of `group[col]` ---
            # When you groupby, the grouping key is moved to the index/name attribute.
            # It is no longer a column in the `group` DataFrame.
            group_name_vals = group.name
            if not isinstance(group_name_vals, tuple):
                group_name_vals = (group_name_vals,) # Ensure it's iterable for zip
            
            group_id_vals = dict(zip(self.infill_by, group_name_vals))
            # -------------------------------------------------------------------

            # Set bin indices as the index for easy reindexing
            group = group.set_index(self.bin_cols)
            
            # Reindex to the full grid, creating NaNs for missing bins
            infilled = group.reindex(self.full_grid_index)
            
            # Find the rows that were just added (i.e., are NaN)
            missing_mask = infilled['fold'].isnull()
            num_missing = missing_mask.sum()
            if num_missing > 0:
              # 1. Fill 'data' and 'fold' with 0 for the empty bins
              zero_trace = np.zeros(self.ns, dtype=np.float32)
              new_data = pd.Series([zero_trace] * num_missing, index=infilled.index[missing_mask])
              infilled.loc[missing_mask, 'data'] = new_data
              infilled.loc[missing_mask, 'fold'] = 0

            # 2. Use forward-fill then back-fill for all other header columns
            # This propagates the nearest neighbor's values into the empty bins.
            cols_to_fill = [c for c in infilled.columns if c not in ['data', 'fold'] + self.infill_by]
            infilled[cols_to_fill] = infilled[cols_to_fill].ffill().bfill()
            
            # 3. Restore the constant group key values
            for col, val in group_id_vals.items():
                infilled[col] = val
            
            final_df = infilled.reset_index()

            return final_df[final_column_order]

        # Group by the specified key (e.g., 'uniquenodeid') and apply the infill function
        return ddf.groupby(self.infill_by).apply(_infill_group, meta=meta, include_groups=False).reset_index(drop=True)

class Enumerate(Sep3DStep):
    """
    Assigns a unique, sequential integer ID to groups of rows based on the
    values in one or more columns. This is a Dask equivalent of 
    np.unique(..., return_inverse=True) and triggers a shuffle.
    
    It can optionally round columns before grouping, which is useful for
    enumerating physical coordinates.
    """
    def __init__(self, 
                 group_by_cols: List[str], 
                 new_col_name: str, 
                 precision: Optional[Dict[str, int]] = None):
        """
        Args:
            group_by_cols: List of column names to group by (e.g., ['rx', 'ry']).
            new_col_name: The name for the new ID column (e.g., 'global_receiver_id').
            precision: Optional dict mapping column names to an integer 
                       precision for rounding before grouping. 
                       E.g., {'rx': 0, 'ry': 0} rounds to the nearest integer.
        """
        super().__init__("Enumerate", 
                         group_by_cols=group_by_cols, 
                         new_col_name=new_col_name, 
                         precision=precision)
        self.group_by_cols = group_by_cols
        self.new_col_name = new_col_name

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
    
        # 2. Use groupby().ngroup() to get unique, sequential IDs
        # This is the Dask operation that performs the global enumeration.
        unique_combinations = ddf[self.group_by_cols].drop_duplicates().compute()
        
        # IMPORTANT: Sort to ensure deterministic, consistent ordering
        unique_combinations = unique_combinations.sort_values(
            by=self.group_by_cols
        ).reset_index(drop=True)
        
        # Assign sequential IDs
        unique_combinations[self.new_col_name] = np.arange(
            len(unique_combinations), 
            dtype=np.int32
        )
        
        # Step 3: Convert to Dask DataFrame with SINGLE partition
        # This is crucial - multiple partitions can cause merge issues
        global_id_map = dd.from_pandas(unique_combinations, npartitions=1)

        result_ddf = ddf.merge(
            global_id_map,
            on=self.group_by_cols,
            how='left'
        )
        
        return result_ddf

class Rotate(Sep3DStep):
    """
    Applies a 2D coordinate rotation to a pair of columns (x, y) by a 
    given angle. This is an embarrassingly parallel step.
    
    The rotation formula is:
    x' = x * cos(theta) - y * sin(theta)
    y' = x * sin(theta) + y * cos(theta)
    """
    def __init__(self, 
                 x_col: str, 
                 y_col: str, 
                 angle_degrees: float, 
                 new_x_col: str, 
                 new_y_col: str):
        """
        Args:
            x_col: The name of the column containing x-coordinates.
            y_col: The name of the column containing y-coordinates.
            angle_degrees: The rotation angle in degrees (counter-clockwise).
            new_x_col: The name for the new rotated x-column (e.g., 'sx_rot').
            new_y_col: The name for the new rotated y-column (e.g., 'sy_rot').
        """
        super().__init__("Rotate", 
                         x_col=x_col, y_col=y_col, 
                         angle_degrees=angle_degrees, 
                         new_x_col=new_x_col, new_y_col=new_y_col)
        self.x_col = x_col
        self.y_col = y_col
        self.angle_degrees = angle_degrees
        self.new_x_col = new_x_col
        self.new_y_col = new_y_col
        
        # Pre-calculate trig values in radians
        angle_rad = np.deg2rad(self.angle_degrees)
        self.cos_theta = np.cos(angle_rad)
        self.sin_theta = np.sin(angle_rad)

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # Use ddf.assign() to create the new columns in parallel
        # We use .astype(np.float64) to ensure Dask metadata is correct
        result_ddf = ddf.assign(**{
            self.new_x_col: lambda df: (
                df[self.x_col] * self.cos_theta - df[self.y_col] * self.sin_theta
            ).astype(np.int32),
            
            self.new_y_col: lambda df: (
                df[self.x_col] * self.sin_theta + df[self.y_col] * self.cos_theta
            ).astype(np.int32)
        })
        
        return result_ddf

class Merge(Sep3DStep):
    """
    Merges the current Dask DataFrame with another Parquet dataset
    using an 'inner' join, which only keeps overlapping rows.
    """
    def __init__(self, 
                 other_df: dd.DataFrame, 
                 on: List[str],
                 **kwargs):
        """
        Args:
            other_df: Dask Dataframe path to merge.
            on: A list of column names to use as the merge key(s).
        """
        super().__init__("Merge", other_df=other_df, on=on)
        self.other_df = other_df
        self.on = on
        self.kwargs = kwargs

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        result_ddf = ddf.merge(
            self.other_df,
            on=self.on,
            how='inner', # preserve the order of the caller
            **self.kwargs
        )

        return result_ddf


class PZsum(Sep3DStep):
    """
    Separates the wavefield into Up-going and Down-going components.
    
    Input:
        type=1: Pressure (P)
        type=2: Vertical Velocity (Vz)
        
    Output:
        type=1: Up-going (P_up)
        type=2: Down-going (P_down)
    """
    def __init__(self, 
                 scale: float, 
                 match_keys: List[str],
                 type_col: str = 'type',
                 type_p: int = 1,
                 type_z: int = 2,
                 data_col: str = 'data'):
        """
        Args:
            scale: The scaling factor to match Z to P.
            match_keys: List of columns that uniquely identify a trace 
                        (e.g. ['sx', 'sy', 'rx', 'ry']).
            type_col: The name of the header defining P vs Z (default 'type').
            data_col: The name of the column containing the trace data.
        """
        super().__init__("PZSum", scale=scale)
        self.scale = scale
        self.match_keys = match_keys
        self.type_col = type_col
        self.type_p = type_p
        self.type_z = type_z
        self.data_col = data_col

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # 1. Split the dataset
        # We isolate P traces and Z traces
        ddf_p = ddf[ddf[self.type_col] == self.type_p]
        ddf_z = ddf.loc[ddf[self.type_col] == self.type_z, self.match_keys + [self.data_col]]

        # 2. Align the data (Merge)
        # We MUST merge on geometry keys to ensure we don't mix up traces.
        # 'suffixes' keeps P columns as is, adds '_z' to Z columns.
        merged = ddf_p.merge(
            ddf_z, 
            on=self.match_keys, 
            how='inner', 
            suffixes=('', '_z')
        )
        
        # 3. Define the calculation (runs on each partition)
        def calc_up_down(df: pd.DataFrame) -> pd.DataFrame:
            # Stack arrays into a matrix for fast vectorized math
            # p_matrix shape: (n_traces, n_samples)
            p_matrix = np.stack(np.asarray(df[self.data_col].values))
            z_matrix = np.stack(np.asarray(df[f"{self.data_col}_z"].values))
            
            # Up   = (P + scale * Z) / 2
            # Down = (P - scale * Z) / 2
            up_matrix = (p_matrix + self.scale * z_matrix) / 2.0
            down_matrix = (p_matrix - self.scale * z_matrix) / 2.0
            
            # --- Rebuild the DataFrame ---
            # We take the P-rows as a template for the output metadata
            df.drop(columns=[f"{self.data_col}_z"], inplace=True)
            df_up = df.copy()
            df_down = df.copy()
            
            # Assign the new Up/Down data
            # We assume the dataframe holds lists or arrays
            df_up[self.data_col] = list(up_matrix)
            df_down[self.data_col] = list(down_matrix)
            
            # Label the output types
            df_up[self.type_col] = self.type_p
            df_down[self.type_col] = self.type_z
            
            # Concatenate vertically to return a single dataframe
            return pd.concat([df_up, df_down], ignore_index=True)

        # 4. Apply using map_partitions
        # The output metadata is strictly the same as the P input (ddf_p)
        # because we dropped the _z columns inside the function.
        result_ddf = merged.map_partitions(
            calc_up_down,
            meta=ddf_p._meta
        )

        return result_ddf

class Bandpass(Sep3DStep):
    """
    Applies a Butterworth bandpass filter to the data column.
    """
    def __init__(self, 
                 lowcut: float, 
                 highcut: float, 
                 fs: float, 
                 order: int = 5, 
                 data_col: str = 'data',
                 zero_phase: bool = False):
        """
        Args:
            lowcut: The low frequency cutoff (in Hz).
            highcut: The high frequency cutoff (in Hz).
            fs: The sample rate of the data (in Hz).
            order: The order of the filter (default 5).
            data_col: The column containing the trace data.
        """
        super().__init__("Bandpass", lowcut=lowcut, highcut=highcut, fs=fs, order=order)
        self.data_col = data_col
        self.axis = -1 # Apply along the last axis (time samples)

        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        
        # Use Second-Order Sections (SOS) for numerical stability
        self.sos = butter(order, [low, high], btype='bandpass', analog=False, output='sos')
        if zero_phase:
            self.filter = sosfiltfilt
        else:
            self.filter = sosfilt

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        def _apply_filter_partition(df: pd.DataFrame) -> pd.DataFrame:
            # 2. Convert column of lists to 2D NumPy Matrix
            traces_matrix = np.stack(np.asarray(df[self.data_col].values))
            
            # 3. Apply the Scipy Filter
            filtered_matrix = self.filter(self.sos, traces_matrix, axis=self.axis)
            
            # 4. Assign back to DataFrame
            df = df.copy()
            
            # Convert 2D matrix back to list of 1D arrays
            df[self.data_col] = list(filtered_matrix)

            return df

        # 5. Map partitions
        # The metadata (schema) does not change, so we reuse ddf._meta
        return ddf.map_partitions(_apply_filter_partition, meta=ddf._meta)

class Math(Sep3DStep):
    """
    Applies basic arithmetic (add, sub, mul, div) to a specific column.
    Automatically handles both scalar headers (e.g., sx, ry) and 
    array columns (e.g., data).
    """
    def __init__(self, 
                 col: str, 
                 val: float, 
                 op: str = 'add'):
        """
        Args:
            col: The name of the column to modify.
            val: The value to apply (scalar).
            op: The operation to perform. Options: 'add', 'sub', 'mul', 'div', 'pow'.
        """
        super().__init__("Math", col=col, val=val, op=op)
        self.col = col
        self.val = val
        self.op = op.lower()

        valid_ops = ['add', 'sub', 'mul', 'div', 'pow']
        if self.op not in valid_ops:
            raise ValueError(f"Operation '{op}' not supported. Choose from {valid_ops}")

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # Define the worker function that runs on each partition
        def _apply_math(df: pd.DataFrame) -> pd.DataFrame:
            if self.col not in df.columns or df.empty:
                return df
            
            df = df.copy()
            
            # 1. Inspect the first element to check if we are dealing with arrays (traces)
            #    or simple scalars (headers).
            first_val = df[self.col].iloc[0]
            is_array_column = isinstance(first_val, (np.ndarray, list))

            # 2. Extract data as a NumPy array/matrix
            if is_array_column:
                # Stack lists into a 2D matrix for vectorized math
                # Shape: (n_traces, n_samples)
                values = np.stack(np.asarray(df[self.col].values))
            else:
                # Standard scalar column
                # Shape: (n_traces,)
                values = df[self.col].values

            # 3. Perform the arithmetic
            if self.op == 'add':
                values = values + self.val
            elif self.op == 'sub':
                values = values - self.val
            elif self.op == 'mul':
                values = values * self.val
            elif self.op == 'div':
                values = values / self.val
            elif self.op == 'pow':
                values = values ** self.val

            # 4. Assign back to DataFrame
            if is_array_column:
                # Convert 2D matrix back to list of 1D arrays
                df[self.col] = list(values)
            else:
                # Assign 1D array directly (Dask handles the dtype inference)
                df[self.col] = values

            return df

        return ddf.map_partitions(_apply_math, meta=ddf._meta)

class FFT(Sep3DStep):
    """
    Performs a Fast Fourier Transform (1D) along the trace axis.
    Converts Time Domain -> Frequency Domain (or vice versa).
    """
    def __init__(self, 
                 col: str = 'data', 
                 inverse: bool = False, 
                 n: Optional[int] = None):
        """
        Args:
            col: The column containing trace data.
            inverse: If True, performs IFFT (Freq -> Time).
            n: Length of the transformed axis. If None, defaults to input length.
        """
        name = "IFFT" if inverse else "FFT"
        super().__init__(name, col=col, inverse=inverse, n=n)
        self.col = col
        self.inverse = inverse
        self.n = n

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        def _apply_fft(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty: return df
            
            # 1. Stack into Matrix (n_traces, n_samples)
            matrix = np.stack(np.asarray(df[self.col].values))
            
            # 2. Perform FFT or IFFT
            if self.inverse:
                res_matrix = np.fft.ifft(matrix, n=self.n, axis=-1, norm='ortho')
            else:
                res_matrix = np.fft.fft(matrix, n=self.n, axis=-1, norm='ortho')
            
            df = df.copy()
            df[self.col] = list(res_matrix)
            return df

        return ddf.map_partitions(_apply_fft, meta=ddf._meta)

from scipy.interpolate import interp1d

class Subsample(Sep3DStep):
    """
    Resamples data traces from an input geometry to a target geometry.
    This performs simultaneous Interpolation and Windowing.
    
    Logic:
    1. Reconstructs physical time axis for input: t_old = o_old + [0...ns-1]*d_old
    2. Constructs physical time axis for output:  t_new = o_new + [0...n_new-1]*d_new
    3. Interpolates values from t_old to t_new.
    """
    def __init__(self, 
                 o_old: float, 
                 d_old: float, 
                 o_new: float, 
                 d_new: float, 
                 n_new: int,
                 col: str = 'data', 
                 kind: str = 'linear',
                 fill_value: float = 0.0):
        """
        Args:
            o_old: Origin of the input data (e.g., 0.0 or 1.5).
            d_old: Sampling rate of input data (e.g., 0.004).
            o_new: Target origin (start time of the window).
            d_new: Target sampling rate.
            n_new: Number of samples in the output trace (determines window length).
            col:   Column to resample.
            kind:  'linear', 'cubic', 'nearest'.
            fill_value: Value to use if t_new is outside the range of t_old (padding).
        """
        super().__init__("Subsample", o_old=o_old, d_old=d_old, 
                         o_new=o_new, d_new=d_new, n_new=n_new, kind=kind)
        self.o_old = o_old
        self.d_old = d_old
        self.o_new = o_new
        self.d_new = d_new
        self.n_new = n_new
        self.col = col
        self.kind = kind
        self.fill_value = fill_value

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        def _resample_partition(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty: return df
            
            matrix = np.stack(np.asarray(df[self.col].values))
            ns_old = matrix.shape[-1]
            
            old_axis = self.o_old + np.arange(ns_old) * self.d_old
            new_axis = self.o_new + np.arange(self.n_new) * self.d_new
            
            f = interp1d(old_axis, matrix, axis=-1, kind=self.kind, 
                         bounds_error=False, fill_value=self.fill_value)
            
            new_matrix = f(new_axis).astype(matrix.dtype)
            
            df = df.copy()
            df[self.col] = list(new_matrix)
            
            return df

        return ddf.map_partitions(_resample_partition, meta=ddf._meta)


class HMO(Sep3DStep):
    """
    """
    def __init__(self, 
                 v_water: float, 
                 dt: float, 
                 const_shift: float = 0.0,
                 sx_col: str = 'sx', sy_col: str = 'sy', sz_col: str = 'sz',
                 rx_col: str = 'rx', ry_col: str = 'ry', rz_col: str = 'rz',
                 data_col: str = 'data'):
        
        super().__init__("HMO", v_water=v_water, dt=dt)
        self.v_water = v_water
        self.dt = dt
        self.const_shift = const_shift
        self.coords = {
            'sx': sx_col, 'sy': sy_col, 'sz': sz_col,
            'rx': rx_col, 'ry': ry_col, 'rz': rz_col
        }
        self.data_col = data_col

    def _shift_traces_2d(self, data, shifts, fill_value=0):
        n_traces, n_samples = data.shape
        rows = np.arange(n_traces)[:, None]
        
        # New_Index = Old_Index - Shift (Negative shift moves Left/Up)
        original_col_indices = np.arange(n_samples)[None, :] - shifts[:, None]
        
        valid_mask = (original_col_indices >= 0) & (original_col_indices < n_samples)
        safe_cols = np.clip(original_col_indices, 0, n_samples - 1)
        
        result = data[rows, safe_cols]
        result[~valid_mask] = fill_value
        return result

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        def _apply_hmo_partition(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty: return df
            
            dist = np.sqrt(
                (df[self.coords['rx']] - df[self.coords['sx']]).astype(np.float32)**2 + 
                (df[self.coords['ry']] - df[self.coords['sy']]).astype(np.float32)**2 + 
                ((df[self.coords['rz']] - df[self.coords['sz']]).astype(np.float32))**2
            )

            # We want to REMOVE travel time, so we shift LEFT (Negative)
            travel_time_samples = (dist / self.v_water / self.dt - self.const_shift)
            shift_indices = -1 * travel_time_samples.astype(np.int32)

            # Convert column of lists/arrays to a 2D Matrix (n_traces, n_samples)
            trace_matrix = np.stack(np.asarray(df[self.data_col].values))

            corrected_matrix = self._shift_traces_2d(trace_matrix, shift_indices.values)

            df = df.copy()
            df[self.data_col] = list(corrected_matrix)
            
            return df

        # Metadata doesn't change, so we can reuse ddf._meta
        return ddf.map_partitions(_apply_hmo_partition, meta=ddf._meta)

class PartitionByHeader(Sep3DStep):
    """
    Repartition the dataset so that each partition contains exactly 
    'count' unique values of the specified key (e.g., 5 shots per partition).
    
    This triggers a Dask shuffle (set_index).
    """
    def __init__(self, key: str, count: int):
        """
        Args:
            key: The column name to partition by (e.g., 's_ids').
            count: Number of unique keys to include in each partition.
        """
        super().__init__(f"PartitionByHeader(key={key}, count={count})")
        self.key = key
        self.count = count

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        print(f"--- Calculating partitions: {self.count} '{self.key}'s per partition ---")
        
        unique_keys = ddf[self.key].unique().compute().sort_values().values

        # Calculate Divisions
        divisions = list(unique_keys[::self.count])
        # Handle the final boundary
        last_key = unique_keys[-1]
        
        if divisions[-1] <= last_key:
            # Check type to determine increment
            if pd.api.types.is_integer_dtype(unique_keys.dtype):
                upper_bound = last_key + 1
            else:
                upper_bound = last_key + 1e-5 # Small epsilon for floats
            
            divisions.append(upper_bound)

        print(f"Result: {len(divisions)-1} partitions for {len(unique_keys)} unique keys.")
        return ddf.set_index(self.key, divisions=divisions, sorted=False).reset_index()

class FilterByValues(Sep3DStep):
    """
    Filters the dataset to only include rows where 'key' is present 
    in the provided 'keep_values' list.
    """
    def __init__(self, key: str, keep_values: list):
        """
        Args:
            key: The column name to filter by (e.g., 's_ids').
            keep_values: A list/array of values to keep.
        """
        self.keep_values = set(keep_values) 
        self.key = key
        
        # Super init for logging
        count = len(self.keep_values)
        super().__init__(f"FilterByValues(key={key}, keep_count={count})")

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        print(f"--- Filtering: Keeping {len(self.keep_values)} specific values in '{self.key}' ---")
        
        # Check if the key is the index (much faster optimization)
        if self.key == ddf.index.name:
            return ddf[ddf.index.isin(self.keep_values)]
        
        # Standard column filtering
        return ddf[ddf[self.key].isin(self.keep_values)]

def series_to_pyarrow(series):
    arr = pa.array(series)
    if isinstance(arr, pa.lib.ChunkedArray):
        arr = arr.combine_chunks()
    return arr.values

def to_pyarrow_list(arr, list_len):
    ch = len(arr) // list_len
    offsets = np.arange(0, len(arr) + ch, ch, dtype=int)
    return pa.ListArray.from_arrays(offsets, arr)
