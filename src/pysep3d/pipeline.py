from .step import ProcessingStep, ReaderStep, WriterStep
from typing import List, Optional
import dask.dataframe as dd

class DaskPipeline:
    def __init__(self, steps: Optional[List[ProcessingStep]] = []):
        self.steps: List[ProcessingStep] = []
        self.reader: Optional[ReaderStep] = None
        self.writer: Optional[WriterStep] = None
        if steps:
            for step in steps:
                self.add(step)
           
    def add(self, step: ProcessingStep):
        """Add a processing step to the end of the chain."""
        if self.reader is None and not isinstance(step, ReaderStep):
            raise TypeError("The first step added to the pipeline must be a ReaderStep.")
        
        if isinstance(step, ReaderStep):
            if self.reader is not None:
                 raise ValueError("Only one ReaderStep is allowed per pipeline.")
            self.reader = step

        elif isinstance(step, WriterStep):
            if self.writer is not None:
                raise ValueError("Only one WriterStep is allowed per pipeline.")
            # The writer step is stored but NOT added to self.steps
            self.writer = step
        else:
            if self.reader is None:
                raise TypeError("The first step added to the pipeline must be a ReaderStep.")
            # Ensure no processing steps are added after the writer is defined
            if self.writer is not None:
                raise ValueError("Cannot add processing steps after the WriterStep has been added.")
            self.steps.append(step)

    def execute(self, return_pandas: bool = True):
        """
        Executes the entire lazy Dask graph and writes the output.
        Returns a Dask Delayed object representing the write operation.
        """
        print("--- Pipeline Execution Started ---")
        # 1. Initialize the Dask DataFrame (Lazy Read)
        if self.reader is None:
            raise RuntimeError("Cannot execute pipeline: A ReaderStep must be added first.")
        ddf = self.reader.create()
        print(f"Initial Dask DataFrame created with {ddf.npartitions} partitions.")

        # 2. Chain the steps
        for step in self.steps:
            ddf = step.apply(ddf)

        # 3. Write the output
        if self.writer:
            self.writer.write(ddf)
        elif return_pandas:
            return ddf.compute()
        else:
            return ddf