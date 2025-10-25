from .step import ProcessingStep, ReaderStep
from typing import Dict, Union
import dask.dataframe as dd
from typing import List, Optional, Dict, Union, Any
import numpy as np

class PyArrowReader(ReaderStep):
    """
    Step to configure reading a Parquet dataset into a Dask DataFrame,
    allowing column selection. This must be the first step in the pipeline.
    """
    def __init__(self, 
                 path: str, 
                 columns: Optional[List[str]] = None, 
                 engine: str = 'pyarrow',
                 window_pars: Optional[Dict[str, Dict[str, Any]]] = {}):
        kw = {
            "dtype_backend" : "pyarrow",
            "split_row_groups" : True,
            "ignore_metadata_file" : True,
            "parquet_file_extension" : None,
            "arrow_to_pandas" : {
                "split_blocks" : True,
                "self_destruct" : True,
                "ignore_metadata" : True,
            }
        }
        super().__init__(path=path, columns=columns, engine=engine, window_pars=window_pars, **kw)

class Window(ProcessingStep):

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

class Bin(ProcessingStep):
    """
    Calculates bin indices for specified keys onto a regular grid.
    This step is embarrassingly parallel (no shuffle).
    """
    def __init__(self, keys: List[str], grid_params: List[Dict[str, float]]):
        super().__init__("Bin", keys=keys, grid_params=grid_params)
        self.keys = keys
        self.grid_params = grid_params

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        # We build a dictionary of new columns for Dask's .assign()
        new_columns = {}
        bin_cols = []
        
        for key, params in zip(self.keys, self.grid_params):
            og = params['og']
            dg = params['dg']
            ng = params['ng']
            bin_col_name = f'bin_{key}'
            bin_cols.append(bin_col_name)

            # Dask .assign takes a function that operates on the whole Dask DataFrame
            # The calculation is automatically applied in parallel to each Pandas partition.
            new_columns[bin_col_name] = lambda df, og=og, dg=dg, ng=ng: (
                np.clip(
                    np.floor((df[key] - og) / dg).astype(np.int32), 
                    0, 
                    ng - 1
                )
            )

        # Use Dask's .assign() to add all new bin columns
        ddf = ddf.assign(**new_columns)

        # --- 2. Calculate the Flattened Index (bin_id) ---
        # Ensure we have exactly 2 keys for the 2D formula (N_x * N_y) 
        N_y = self.grid_params["ng"][1]
        
        # Dask assignment for the flattened index calculation
        ddf = ddf.assign(
            bin_id=lambda df: (
                df[bin_cols[0]].astype(np.int64) * N_y + 
                df[bin_cols[1]].astype(np.int64)
            )
        )

        return ddf
    
class Sort(ProcessingStep):
    """
    Sorts the Dask DataFrame globally by the specified bin keys.
    This triggers a Dask shuffle operation (expensive).
    """
    def __init__(self, key: str):
        super().__init__("Sort", key=key)
        self.key = key

    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
        return ddf.set_index(
            self.key, 
            sorted=True,       # Ensures the partitions are correctly sorted
            npartitions='auto' # Dask will determine optimal partitions after the shuffle
        )
    
# class StackStep(ProcessingStep):
#     """
#     Stacks traces within bins (Dask equivalent of SEPlib Stack3d).
#     Requires the input DDF to be indexed by the grouping keys (bin_sx, bin_sy).
#     """
#     def __init__(self, group_by: List[str], data_column: str = 'data', normalize: bool = True):
#         super().__init__("Stack", group_by=group_by, data_column=data_column, normalize=normalize)
#         self.group_by = group_by
#         self.data_column = data_column
#         self.normalize = normalize

#     def _stack_traces_pandas(self, group: pd.DataFrame) -> pd.Series:
#         """
#         The custom function to be applied to each bin group on the worker.
#         This logic is run sequentially on the small Pandas group.
#         """
#         # 1. Stack the traces using NumPy
#         # np.vstack converts the list of 1D arrays/lists into a 2D matrix
#         traces = np.vstack(group[self.data_column].values)
        
#         # 2. Perform mean or sum (Stacking/Averaging)
#         stacked = np.mean(traces, axis=0) if self.normalize else np.sum(traces, axis=0)

#         # 3. Compute other metrics (Fold, Mean Offset, etc.)
#         output = {
#             self.data_column: stacked,
#             'fold': len(group),
#         }
        
#         # Add mean values for other columns if they exist
#         if 'offset' in group.columns:
#             output['mean_offset'] = group['offset'].mean()
#         if 'sx' in group.columns:
#             output['sx_mean'] = group['sx'].mean()
#         if 'sy' in group.columns:
#             output['sy_mean'] = group['sy'].mean()
            
#         return pd.Series(output)

#     def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        
#         # CRITICAL CHECK: The DDF must be indexed by the grouping columns (result of SortStep)
#         # We group by the index level 0 (the bin keys).
        
#         # 1. Define Output Metadata (Required for Dask apply)
#         # The stacked trace is a NumPy array, which must be represented by 'object' dtype in Dask.
#         meta = {
#             # Stacked trace data: 'object' is used for variable-sized arrays/lists
#             self.data_column: 'object', 
#             'fold': np.int64,
#             # Placeholder for other mean columns, based on expected input dtypes
#             'mean_offset': np.float64, 
#             'sx_mean': np.float64,
#             'sy_mean': np.float64,
            
#             # NOTE: The grouping columns (bin_sx, bin_sy) are automatically handled by 
#             # Dask as they are part of the index.
#         }

#         # 2. Distributed Groupby and Apply
#         stacked_ddf = ddf.groupby(level=0).apply(
#             func=self._stack_traces_pandas,
#             # Pass custom parameters to the function
#             meta=meta,
#             data_column=self.data_column,
#             normalize=self.normalize,
#             # The result of apply is a DDF indexed by the bin keys
#         )

#         # 3. Reset the index to make the bin keys (bin_sx, bin_sy) regular columns
#         return stacked_ddf.reset_index()