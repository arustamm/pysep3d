import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pathlib
import os
import dask
from dask.distributed import wait
import segyio
import math
import logging
import re
from typing import List, Dict, Tuple

 # Configure logging
logging.basicConfig(filename='segy_to_parquet.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filemode='w')

def calculate_grid_params(x_min: float, x_max: float, y_min: float, y_max: float, bin_size: float) -> list:
    """
    Calculates the number of grid points (ng) for X and Y dimensions.

    Args:
        x_min: The minimum X coordinate (e.g., sx).
        x_max: The maximum X coordinate.
        y_min: The minimum Y coordinate (e.g., sy).
        y_max: The maximum Y coordinate.
        bin_size: The desired size of each square bin.

    Returns:
        A list of dictionaries formatted for the Bin step.
    """
    # Use ceiling division to ensure the grid covers the entire range.
    # Add 1 to include the last bin edge.
    ng_x = int(np.ceil((x_max - x_min) / bin_size)) + 1
    ng_y = int(np.ceil((y_max - y_min) / bin_size)) + 1
    
    print(f"Calculated Grid Size: Nx = {ng_x}, Ny = {ng_y}")

    grid_params = [
        {"ng": ng_x, "og": x_min, "dg": bin_size},
        {"ng": ng_y, "og": y_min, "dg": bin_size},
    ]
    return grid_params

def parse_history_file(h_file_path: str) -> Dict:
    """
    Parses the main SEP history (.H) file to get data file and header format file paths.
    Treats file paths within the file as absolute paths.
    """
    params = {}
    with open(h_file_path, 'r') as f:
        for line in f:
            pairs = re.findall(r'(\w+)=(".*?"|\S+)', line)
            for key, value in pairs:
                params[key] = value.strip('"')

    # Treat paths found inside the file as absolute
    if 'in' in params:
        params['in_path'] = pathlib.Path(params['in'])
    if 'hff' in params:
        params['hff_path'] = pathlib.Path(params['hff'])

    return params

def parse_header_format_file(hff_file_path: pathlib.Path) -> Tuple[List[Dict], pathlib.Path]:
    """
    Parses the header format (.H@@) file to get the header schema AND
    the path to the binary header values file (.H@@@).
    """
    headers = []
    hfff_path = None  # Path to the .H@@@ file
    
    # Regex for header definitions
    header_pattern = re.compile(r'hdrkey(\d+)="(.*?)"\s+hdrtype\d+="(.*?)"\s+hdrfmt\d+="(.*?)"')
    
    with open(hff_file_path, 'r') as f:
        for line in f:
            # Check for header definitions
            header_match = header_pattern.search(line)
            if header_match:
                header_info = {
                    "name": header_match.group(2),
                    "type": header_match.group(3),
                    "format": header_match.group(4)
                }
                headers.append(header_info)
                continue # Move to the next line

            # Check for the 'in=' path pointing to the .H@@@ file
            if 'in=' in line:
                path_match = re.search(r'in=(".*?"|\S+)', line)
                if path_match:
                    # Get path, remove quotes, and treat as absolute
                    hfff_path = pathlib.Path(path_match.group(1).strip('"'))

    if hfff_path is None:
        raise ValueError(f"Could not find the 'in=' line pointing to the header data file in {hff_file_path}")
        
    return headers, hfff_path

def sep3d_to_parquet(h_file_path: str, path_to_save: str, batch_size: int):
    """
    Reads a SEP3D dataset in batches and streams it to a Parquet file.
    """
    logging.info(f"Attempting to process {h_file_path}")
    
    try:
        # --- FILENAME LOGIC ---
        save_dir = pathlib.Path(path_to_save)
        save_dir.mkdir(parents=True, exist_ok=True)
        file_stem = pathlib.Path(h_file_path).stem
        output_path = save_dir / (file_stem + ".pq")

        # 1. Get all metadata
        hist_params = parse_history_file(h_file_path)
        header_schema_def, hfff_path = parse_header_format_file(hist_params['hff_path'])
        
        n1 = int(hist_params['n1'])
        n2 = int(hist_params['n2'])
        data_path = hist_params['in_path']
        
        # Get endianness from history file or default to native
        esize = hist_params.get('esize', '4')
        data_format = hist_params.get('data_format', 'xdr_float')
        
        # Determine endianness
        if 'xdr' in data_format.lower():
            endian = '>'  # big-endian
        else:
            endian = '<'  # little-endian (or use '=' for native)

        # 2. Improved data type mapping
        def get_numpy_dtype(header_info, endian):
            htype = header_info['type'].lower()
            if 'float' in htype or 'real' in htype:
                if '64' in htype or 'double' in htype:
                    return f'{endian}f8'
                else:
                    return f'{endian}f4'
            elif 'int' in htype:
                if '64' in htype:
                    return f'{endian}i8'
                elif '16' in htype or 'short' in htype:
                    return f'{endian}i2'
                elif '8' in htype or 'byte' in htype:
                    return f'{endian}i1'
                else:
                    return f'{endian}i4'
            else:
                # Default fallback
                return f'{endian}f4'

        header_dtype_list = [(h['name'], get_numpy_dtype(h, endian)) for h in header_schema_def]
        header_dtype = np.dtype(header_dtype_list)
        header_itemsize = header_dtype.itemsize

        trace_dtype = np.dtype(f'{endian}f4')
        trace_itemsize = trace_dtype.itemsize * n1
        
        # 3. Validate file existence
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        if not hfff_path.exists():
            raise FileNotFoundError(f"Header file not found: {hfff_path}")
        
        # 4. Initialize Parquet writer and loop through batches
        writer = None
        num_batches = math.ceil(n2 / batch_size)
        logging.info(f"Total traces: {n2}. Outputting to: {output_path}")

        for i in range(num_batches):
            start_trace = i * batch_size
            num_traces_in_batch = min(batch_size, n2 - start_trace)
            
            # Read headers with error checking
            header_offset = start_trace * header_itemsize
            try:
                batch_headers = np.fromfile(hfff_path, dtype=header_dtype, count=num_traces_in_batch, offset=header_offset)
                if len(batch_headers) != num_traces_in_batch:
                    logging.warning(f"Expected {num_traces_in_batch} headers, got {len(batch_headers)}")
            except Exception as e:
                logging.error(f"Error reading headers at batch {i}: {e}")
                raise

            # Read trace data with error checking
            trace_offset = start_trace * trace_itemsize
            try:
                batch_trace_data = np.fromfile(data_path, dtype=trace_dtype, count=num_traces_in_batch * n1, offset=trace_offset)
                if len(batch_trace_data) != num_traces_in_batch * n1:
                    logging.warning(f"Expected {num_traces_in_batch * n1} samples, got {len(batch_trace_data)}")
                batch_trace_data = batch_trace_data.reshape(num_traces_in_batch, n1)
                
                # CRITICAL FIX: Convert to native byte order for PyArrow compatibility
                if batch_trace_data.dtype.byteorder not in ('=', '|'):
                    batch_trace_data = batch_trace_data.astype(np.float32)
                    
            except Exception as e:
                logging.error(f"Error reading trace data at batch {i}: {e}")
                raise

            # 5. Build PyArrow Table for the current batch
            try:
                offsets = pa.array(np.arange(0, (num_traces_in_batch + 1) * n1, n1, dtype=np.int32))
                values = pa.array(batch_trace_data.flatten())
                trace_array = pa.ListArray.from_arrays(offsets, values)

                pyarrow_arrays = [trace_array]
                pyarrow_fields = [pa.field("data", pa.list_(pa.float32()))]

                for header in header_schema_def:
                    header_name = header['name']
                    if header_name in batch_headers.dtype.names:
                        column_data = batch_headers[header_name]
                        
                        # CRITICAL FIX: Convert header data to native byte order
                        if column_data.dtype.byteorder not in ('=', '|'):
                            if np.issubdtype(column_data.dtype, np.floating):
                                if column_data.dtype.itemsize == 8:
                                    column_data = column_data.astype(np.float64)
                                else:
                                    column_data = column_data.astype(np.float32)
                            elif np.issubdtype(column_data.dtype, np.integer):
                                if column_data.dtype.itemsize == 8:
                                    column_data = column_data.astype(np.int64)
                                elif column_data.dtype.itemsize == 2:
                                    column_data = column_data.astype(np.int16)
                                elif column_data.dtype.itemsize == 1:
                                    column_data = column_data.astype(np.int8)
                                else:
                                    column_data = column_data.astype(np.int32)
                        
                        pyarrow_arrays.append(pa.array(column_data))
                        pyarrow_fields.append(pa.field(header_name, pa.from_numpy_dtype(column_data.dtype)))
                    else:
                        logging.warning(f"Header field '{header_name}' not found in data")
                
                schema = pa.schema(pyarrow_fields)
                table = pa.Table.from_arrays(pyarrow_arrays, schema=schema)

                if writer is None:
                    writer = pq.ParquetWriter(output_path, table.schema, compression='snappy')
                
                writer.write_table(table)
                logging.info(f"Processed batch {i+1}/{num_batches} for {pathlib.Path(h_file_path).name}")
                
            except Exception as e:
                logging.error(f"Error creating PyArrow table at batch {i}: {e}")
                raise

        if writer:
            writer.close()
        logging.info(f"✅ Successfully finished writing to {output_path}")

    except FileNotFoundError as e:
        logging.error(f"SKIPPING: Could not process {h_file_path}. Reason: {e}")
        print(f"❌ ERROR: Skipping {pathlib.Path(h_file_path).name} because a required file was not found. See log for details.")
    except Exception as e:
        logging.error(f"SKIPPING: An unexpected error occurred while processing {h_file_path}. Reason: {e}")
        print(f"❌ ERROR: Skipping {pathlib.Path(h_file_path).name} due to an unexpected error. See log for details.")


def segy_to_parquet(file: pathlib.PosixPath, path_to_save: str, headers: Dict, batch: int):
    """
    Converts a SEGY file to Parquet, handling both standard segyio fields
    and custom raw byte-level header fields.
    """
    try:
        with segyio.open(file, "r", ignore_geometry=True) as f:
            # Create the base Parquet dataset
            base = pathlib.Path(path_to_save)
            base.mkdir(exist_ok=True)
            name, _ = os.path.splitext(file.name)
            path = base / (name + ".pq")

            num_samples = f.samples.size
            metadata = {
                "nt": str(num_samples),
                "dt": str(segyio.tools.dt(f) / 1_000_000),
                "ot": str(0),
            }
            
            writer = None
            num_traces = len(f.trace)
            if batch is None:
                batch = num_traces

            num_full_batches = int(num_traces // batch)
            remaining = num_traces % batch
            if remaining > 0:
                num_full_batches += 1

            for i in range(num_full_batches):
                start = int(i * batch)
                end = int(min(start + batch, num_traces))
                num_traces_in_batch = end - start
                
                if num_traces_in_batch == 0:
                    continue

                # --- 1. EFFICIENT TRACE CONVERSION ---
                # Read the whole batch of traces as a 2D numpy array
                traces_np = f.trace.raw[start:end]  # Shape: (batch_size, num_samples)
                
                # Ensure native byte order for PyArrow (like in your sep3d func)
                if traces_np.dtype.byteorder not in ('=', '|'):
                    traces_np = traces_np.astype(np.float32)

                # Create the PyArrow ListArray efficiently
                offsets = pa.array(np.arange(0, (num_traces_in_batch + 1) * num_samples, num_samples, dtype=np.int32))
                values = pa.array(traces_np.flatten())
                trace_arr = pa.ListArray.from_arrays(offsets, values)

                data = [trace_arr]
                fields = [pa.field("data", pa.list_(pa.float32()))]

                # --- 2. NEW HEADER LOGIC ---
                # Read the raw 240-byte headers for the entire batch
                # Shape: (batch_size, 240)
                raw_headers_batch = np.stack([f.header[j].buf for j in range(start, end)])

                for col_name, read_spec in headers.items():
                    read_method = read_spec[0]
                    
                    if read_method == "segyio":
                        # Standard segyio field
                        segyio_field = read_spec[1]
                        h_arr = f.attributes(segyio_field)[start:end]
                        
                        # Ensure native byte order
                        if h_arr.dtype.byteorder not in ('=', '|'):
                             h_arr = h_arr.astype(h_arr.dtype.newbyteorder('='), copy=False)
                    
                    elif read_method == "bytes":
                        # Custom byte extraction
                        start_byte_1based = read_spec[1]
                        num_bytes = read_spec[2]
                        struct_fmt = read_spec[3]  # e.g., '>i'
                        
                        # Convert 1-based byte start to 0-based index
                        start_index = start_byte_1based - 1
                        end_index = start_index + num_bytes
                        
                        # Get the raw byte slice from all headers in the batch
                        byte_slice = raw_headers_batch[:, start_index:end_index]
                        
                        # Define source (big-endian) and target (native) dtypes
                        if struct_fmt == '>i':
                            source_dtype = np.dtype('>i4')
                            target_dtype = np.int32
                        elif struct_fmt == '>h':
                            source_dtype = np.dtype('>i2')
                            target_dtype = np.int16
                        elif struct_fmt == '>f':
                            source_dtype = np.dtype('>f4')
                            target_dtype = np.float32
                        # Add other formats as needed (e.g., '>q' for int64)
                        else:
                            raise ValueError(f"Unsupported struct format: {struct_fmt}")

                        # Make slice contiguous, view as big-endian, then cast to native
                        h_arr = np.ascontiguousarray(byte_slice).view(source_dtype).flatten()
                        h_arr = h_arr.byteswap().newbyteorder()
                    
                    else:
                         raise ValueError(f"Unknown read method: {read_method}")

                    fields.append(pa.field(col_name, type=pa.from_numpy_dtype(h_arr.dtype)))
                    data.append(pa.array(h_arr))

                # --- 3. WRITE BATCH (same as before) ---
                schema = pa.schema(fields, metadata=metadata)
                table = pa.Table.from_arrays(data, schema=schema)
                
                if writer is None:
                    writer = pq.ParquetWriter(path, schema, compression='snappy')
                
                writer.write_table(table)
                logging.info(f"Processed {name} traces batch {i+1}/{num_full_batches}")

            if writer:
                writer.close()
                
        logging.info(f"✅ Successfully finished writing to {path}")

    except Exception as e:
        logging.error(f"SKIPPING: An unexpected error occurred while processing {file}. Reason: {e}")
        print(f"❌ ERROR: Skipping {file.name} due to an unexpected error. See log for details.")

def segy_to_parquet_dask(client, files: list, path_to_save: str, headers: dict, trace_batch=None, file_batch:int=None, file_format='segy'):

    if file_batch is None:
        file_batch = len(files)
    
    num_full_batches = int(len(files) // file_batch)
    remaining_files = len(files) % file_batch
    if remaining_files > 0: num_full_batches += 1

    # Process full batches
    for i in range(num_full_batches):
        start = i * file_batch
        end = min(start + file_batch, len(files))
        batch = files[start:end]
        if file_format == 'segy':
            # For SEGY files
            results = client.map(
                segy_to_parquet, 
                batch, 
                [path_to_save] * len(batch), 
                [headers] * len(batch), 
                [trace_batch] * len(batch)
            )
        elif file_format == 'sep3d':
            results = client.map(
                sep3d_to_parquet,
                batch,
                [path_to_save] * len(batch),
                [trace_batch] * len(batch)
            )
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        wait(results)
        logging.info(f"Processed file batch {i+1}/{num_full_batches}")
    

def get_files_with_extension(directory: str, extension: str) -> list:
  path = pathlib.Path(directory)
  return list(path.glob(f"*.{extension}"))

