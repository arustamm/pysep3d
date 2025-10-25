from abc import ABC, abstractmethod
import dask.dataframe as dd
from typing import Dict, Any, List, Optional

class ProcessingStep(ABC):
    """Abstract base class for a single processing command/step."""
    
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs
        
    @abstractmethod
    def apply(self, ddf: dd.DataFrame) -> dd.DataFrame:
        """Apply the operation to the input Dask DataFrame."""
        raise NotImplementedError("Subclasses must implement this method.")
    
    def __repr__(self):
        return f"<{self.name}Step {self.kwargs}>"
    
    def set_meta(self, meta: Dict[str, Any]):
        """The default way to propagate metadata in the pipeline."""
        raise NotImplementedError("Subclasses must implement this method if they use metadata.")
    
class ReaderStep(ProcessingStep):
    """
    Step to configure reading a Parquet dataset into a Dask DataFrame,
    allowing column selection. This must be the first step in the pipeline.
    """
    def __init__(self, 
                 path: str, 
                 columns: Optional[List[str]] = None, 
                 engine: str = 'pyarrow',
                 window_pars: Optional[Dict[str, Dict[str, Any]]] = {},
                 **kwargs):
        
        super().__init__("Reader", path=path, columns=columns, engine=engine, **kwargs)
        self.path = path
        self.columns = columns
        self.engine = engine
        self.read_kwargs = kwargs
        self.window_pars = window_pars

    def apply(self, ddf: dd.DataFrame, meta=None) -> dd.DataFrame:
        """
        In the pipeline context, this method is primarily used by the
        DaskPipeline.execute() to initialize the Dask DataFrame.
        """
        # When called within the DaskPipeline loop, it signals to the 
        # orchestrator that the DDF needs to be created first.
        # This implementation simply returns a placeholder Dask DataFrame 
        # (or raises an error if improperly chained).
        
        # If the pipeline is designed correctly, this method should only be
        # used *outside* the loop to gather parameters.
        
        raise RuntimeError(
            "ReaderStep.apply() should not be called within the execution loop. "
            "It is used by DaskPipeline.execute() for initialization."
        )

    # --- New Helper Method for the Pipeline ---
    def read(self) -> dd.DataFrame:
        
        # 1. Convert the 'window_pars' (self.kwargs) into the Dask 'filters' format
        read_filters = []
        
        for col_name, params in self.window_pars.items():
            if 'min' in params:
                read_filters.append((col_name, '>=', params['min']))
            if 'max' in params:
                read_filters.append((col_name, '<=', params['max']))
        
        # 2. Call dd.read_parquet with the filters
        return dd.read_parquet(
            self.path,
            columns=self.columns,
            engine=self.engine,
            filters=read_filters if read_filters else None,  
            **self.read_kwargs
        )
    
class WriterStep(ProcessingStep):
    """
    Step to configure reading a Parquet dataset into a Dask DataFrame,
    allowing column selection. This must be the first step in the pipeline.
    """
    def __init__(self, 
                 path: str, 
                 **kwargs):
        self.output_path = path
        self.kwargs = kwargs
        super().__init__('WriterStep', output_path=path, **kwargs)

    def apply(self, ddf: dd.DataFrame, meta=None) -> dd.DataFrame:
        """
        In the pipeline context, this method is primarily used by the
        DaskPipeline.execute() to initialize the Dask DataFrame.
        """
        # When called within the DaskPipeline loop, it signals to the 
        # orchestrator that the DDF needs to be created first.
        # This implementation simply returns a placeholder Dask DataFrame 
        # (or raises an error if improperly chained).
        
        # If the pipeline is designed correctly, this method should only be
        # used *outside* the loop to gather parameters.
        
        raise RuntimeError(
            "WriterStep.apply() should not be called within the execution loop. "
            "It is used by DaskPipeline.execute() for writing."
        )

    def write(self, ddf):
        raise NotImplementedError("Subclasses must implement this method.")