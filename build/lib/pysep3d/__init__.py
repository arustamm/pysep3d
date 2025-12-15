# src/pyseis3d/__init__.py

from .pipeline import DaskPipeline
from .step import ProcessingStep, ReaderStep, WriterStep
from .sep3d import (
    PyArrowReader,
    PyArrowWriter,
    Window,
    Bin,
    Sort,
    Stack,
    AsType,
    Infill,
    Enumerate,
    Rotate,
    Merge,
    PZsum,
    Bandpass,
    SetIndex,
    ComplexToFloat,
    FloatToComplex,
    FFT,
    Subsample,
    Math,
    HMO,
    PartitionByHeader,
    FilterByValues,
    SplitTrace
)
# from .utils import (
#     convert_survey_to_zarrvector,
#     get_files_with_extension,
# )

__all__ = [
    # Pipeline
    'DaskPipeline',
    
    # Base classes
    'ProcessingStep',
    'ReaderStep',
    'WriterStep',
    
    # Processing steps
    'Sep3DStep',
    'PyArrowReader',
    'PyArrowWriter',
    'Window',
    'Bin',
    'Sort',
    'Stack',
    'AsType',
    'Infill',
    'Enumerate',
    'Rotate',
    'Merge',
    'PZsum',
    'Bandpass',
    'SetIndex',
    'ComplexToFloat',   
    'FloatToComplex',
    'FFT',
    'Subsample',
    'Math',
    'HMO',
    'PartitionByHeader',
    'FilterByValues',
    'SplitTrace',
    # Conversion functions
    # 'convert_survey_to_zarrvector',
    # 'get_files_with_extension',
]