from .step import ProcessingStep, ReaderStep, WriterStep
from typing import Dict, Union
import dask.dataframe as dd
from typing import List, Optional, Dict, Union, Any
import numpy as np
import pandas as pd
import pyarrow as pa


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
        
class ConvertDtype(Sep3DStep):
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
        super().__init__("ConvertDtype", col_map=col_map)
        self.col_map = col_map
        
        # This helps Dask's metadata propagation
        for col, new_dtype in self.col_map.items():
            if isinstance(new_dtype, pd.ArrowDtype):
                self.schema_updates[col] = new_dtype.pyarrow_dtype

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

    def write(self, ddf: dd.DataFrame) -> dd.DataFrame:
        print(f"--- Writing to: {self.path} ---")
        return ddf.to_parquet(
                self.path,
                engine='pyarrow',
                write_index=False,
                compute=True,
                store_schema=False, # this is a workaround for the bug in pyarrow to pandas conversion
                name_function=self.name_function,
                **self.parq_kw
            )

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

            # Dask .assign takes a function that operates on the whole Dask DataFrame
            # The calculation is automatically applied in parallel to each Pandas partition.
            def make_bin_function(key_name, og_val, dg_val, ng_val):
                return lambda df: np.clip(
                    np.floor((df[key_name] - og_val) / dg_val).astype(np.int32), 
                    0, 
                    ng_val - 1
                )
            
            # Apply the bin calculation for this specific key
            ddf = ddf.assign(**{bin_col_name: make_bin_function(key, og, dg, ng)})

        # --- 2. Calculate the Flattened Index (bin_id) ---
        # Ensure we have exactly 2 keys for the 2D formula (N_x * N_y) 
        # N_y = self.grid_params[1]["ng"]
        
        # # Dask assignment for the flattened index calculation
        # ddf = ddf.assign(
        #     bin_id=lambda df: (
        #         df[bin_cols[0]].astype(np.int64) * N_y + 
        #         df[bin_cols[1]].astype(np.int64)
        #     )
        # )
        # ddf = self.set_meta(ddf)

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

def series_to_pyarrow(series):
    arr = pa.array(series)
    if isinstance(arr, pa.lib.ChunkedArray):
        arr = arr.combine_chunks()
    return arr.values

def to_pyarrow_list(arr, list_len):
    ch = len(arr) // list_len
    offsets = np.arange(0, len(arr) + ch, ch, dtype=int)
    return pa.ListArray.from_arrays(offsets, arr)
