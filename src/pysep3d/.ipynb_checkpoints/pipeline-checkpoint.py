from .step import ProcessingStep, ReaderStep
from typing import List, Optional
import dask.dataframe as dd

class DaskPipeline:
    def __init__(self, output_path: str = None, engine: str = 'pyarrow'):
        self.output_path = output_path
        self.engine = engine
        self.steps: List[ProcessingStep] = []
        self.reader_step: Optional[ReaderStep] = None

    def add(self, step: ProcessingStep):
        """Add a processing step to the end of the chain."""
        if self.reader_step is None and not isinstance(step, ReaderStep):
            raise TypeError("The first step added to the pipeline must be a ReaderStep.")
        
        if isinstance(step, ReaderStep):
            if self.reader_step is not None:
                 raise ValueError("Only one ReaderStep is allowed per pipeline.")
            self.reader_step = step
        else:
            self.steps.append(step)

    def execute(self, overwrite: bool = False, repartition_n: Optional[int] = None):
        """
        Executes the entire lazy Dask graph and writes the output.
        Returns a Dask Delayed object representing the write operation.
        """
        print("--- Pipeline Execution Started ---")
        print(f"--- Writing to: {self.output_path} ---")
        # 1. Initialize the Dask DataFrame (Lazy Read)
        if self.reader_step is None:
            raise RuntimeError("Cannot execute pipeline: A ReaderStep must be added first.")
        ddf = self.reader_step.read()
        print(f"Initial Dask DataFrame created with {ddf.npartitions} partitions.")

        # 2. Chain the steps
        for step in self.steps:
            ddf = step.apply(ddf)

        # 3. Get the result
        if self.output_path is None:
            print("--- Computing result into a single Pandas DataFrame (requires sufficient RAM)... ---")
            result_df = ddf.compute()    
            print("--- Computation Complete (Result in Memory) ---")
            return result_df # Returns a Pandas DataFrame
        
        else:
            print(f"--- Writing to disk: {self.output_path} ")
            result = ddf.to_parquet(
                self.output_path,
                engine=self.engine,
                write_index=False,
                overwrite=overwrite,
                compute=True # Trigger immediate execution
            )
            print("--- Disk Write Complete ---")
            return result # Returns None if compute=True