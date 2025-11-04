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
    ConvertDtype,
    Infill,
    Enumerate,
    Rotate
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
    'PyArrowReader',
    'PyArrowWriter',
    'Window',
    'Bin',
    'Sort',
    'Stack',
    'ConvertDtype',
    'Infill',
    'Enumerate',
    'Rotate',
    
    # Conversion functions
    # 'convert_survey_to_zarrvector',
    # 'get_files_with_extension',
]