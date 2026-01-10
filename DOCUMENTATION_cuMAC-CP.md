# cuMAC-CP Source Code Documentation
## Line-by-Line Analysis of all C++/CUDA Files

This document provides detailed line-by-line explanations of all cuMAC-CP source code files.

---

## Table of Contents
- [main.cpp](#maincpp) - Application entry point
- [cumac_cp_handler.cpp](#cumac_cp_handlercpp) - Message handler implementation
- [cumac_cp_handler.hpp](#cumac_cp_handlerhpp) - Message handler interface
- [cumac_task.cpp](#cumac_taskcpp) - Task execution implementation

---

## main.cpp

**Location:** `/home/user/aerial-cuda-accelerated-ran/cuMAC-CP/src/main.cpp`

**Purpose:** Entry point for the cuMAC Control Plane application. Initializes logging, parses command-line arguments, sets up signal handlers for crash diagnostics, and starts the IPC message receiver.

### Line-by-Line Explanation

**Lines 1-16:** Apache 2.0 license header
- Standard NVIDIA copyright and Apache License boilerplate

**Lines 18-26:** System includes
- Line 18: `string.h` - String manipulation functions
- Line 19: `sys/time.h` - Time structures (struct timeval)
- Line 20: `signal.h` - Signal handling (SIGSEGV, SIGABRT)
- Line 21: `execinfo.h` - Backtrace generation for crash diagnostics
- Line 22-24: `stdio.h`, `stdlib.h`, `unistd.h` - Standard C library
- Line 25: `dlfcn.h` - Dynamic linking (for symbol resolution)

**Lines 27-34:** Project includes
- Line 27: `nvlog.hpp` - NVIDIA structured logging framework (FMT-based)
- Line 28: `nv_utils.h` - Common utilities
- Line 30: `nv_phy_utils.hpp` - PHY layer utilities
- Line 31: `cumac_cp_configs.hpp` - Configuration management
- Line 32: `cumac_app.hpp` - Application-level structures
- Line 33: `msg_recv.hpp` - IPC message receiver
- Line 34: `signal_handler.hpp` - Signal handling utilities

**Lines 36-37:** Namespace declarations
- Line 36: `using namespace std` - C++ standard library
- Line 37: `using namespace nv` - NVIDIA utilities namespace

**Line 39:** Logging tag definition
- `NVLOG_TAG_BASE_CUMAC_CP + 1` creates unique tag "CUMCP.MAIN" for log filtering

**Lines 42-43:** Signal handler constants
- Line 42: `BT_BUF_SIZE 100` - Backtrace buffer size (max 100 stack frames)
- Line 43: `sys_sa_handlers` - Array to save original signal handlers (size: __SIGRTMAX)

**Lines 46-50:** `usage()` function
- Prints command-line usage instructions via nvlog
- Expected format: `cumac_cp <Fxx> <xC> [DL/UL] [--channels <channel names>]`
- Example: `cumac_cp F08 2C --channels PDSCH+PDCCH_DL+PDCCH_UL+PBCH`

**Lines 53-75:** `print_backtrace()` function
- Line 54-57: Declare variables for backtrace buffer and strings
- Line 59: Call `backtrace(buffer, BT_BUF_SIZE)` to capture stack frames
- Line 60: Log number of captured addresses
- Line 63: Convert addresses to symbol strings via `backtrace_symbols()`
- Lines 64-68: Error handling if symbol resolution fails
- Lines 70-72: Loop through backtrace and log each frame
- Line 74: Free allocated strings

**Lines 78-98:** `sigaction_handler()` signal handler function
- Line 80: Log which signal was received with description (via `sigabbrev_np`/`sigdescr_np`)
- Line 82: Call `print_backtrace()` to dump stack trace
- Line 84: Sleep 1 second to allow log flush to disk
- Line 88-92: Validate signal number is in valid range
- Line 95: Restore original signal handler to trigger core dump
- Line 97: Print exit message (using printf, not logger, since we're crashing)

**Lines 101-108:** `register_signal()` function
- Line 103-104: Create new `sigaction` structure and pointer to save original handler
- Line 106: Set handler function to `sigaction_handler`
- Line 107: Register signal handler and save old handler to `sys_sa_handlers` array

**Lines 111-115:** `signal_setup()` function
- Line 113: Register handler for SIGSEGV (segmentation fault)
- Line 114: Register handler for SIGABRT (assertion failure)
- Purpose: Ensures backtrace is printed before program crashes

**Lines 117-143:** `parse_integer_value()` function
- Parses command-line integer arguments supporting binary (0b), octal (0), decimal, and hex (0x)
- Line 119-123: Null pointer check
- Line 124: Log the argument being parsed
- Line 127-134: Parse based on prefix:
  - `0b`/`0B` prefix: Binary (base 2) via `strtoull(..., 2)`
  - Otherwise: Auto-detect (octal/decimal/hex) via `strtoull(..., 0)`
- Lines 136-140: Validation - check if entire string was parsed
- Returns 0 on success, -1 on error

**Lines 146-283:** `main()` function - Application entry point

**Lines 149-162:** Startup diagnostics
- Line 149: Print CPU core number where process started (helps debug CPU affinity issues)
- Lines 152-161: Get and format current timestamp with microsecond precision
  - Used for debugging startup timing issues
- Line 162: Print startup timestamp
- Line 164: Set thread name to "cumac_cp_init" for debugging

**Lines 165-223:** Command-line argument parsing (within try-catch)
- Line 167-171: Initialize local variables:
  - `show_thrput`: Enable throughput display
  - `no_validation`: Disable test vector validation
  - `cell_mask`: Bitmask of enabled cells
  - `channel_mask`: Bitmask of enabled channels
  - `mode`: Operating mode
- Line 172: Default launch pattern file
- Line 173: Default config YAML file (`CONFIG_CUMAC_CONFIG_YAML`)
- Lines 174-223: Loop through command-line arguments:
  - **Lines 176-184:** `--channels <channels>`: Parse channel names (code commented out)
  - **Lines 185-193:** `--cells <bitmask>`: Parse cell bitmask (binary/octal/decimal/hex)
  - **Lines 194-202:** `--mode <value>`: Parse operating mode
  - **Lines 203-208:** `--config <yaml>`: Override config file path
  - **Lines 209-213:** `--thrput`: Enable throughput display
  - **Lines 214-217:** `--no-validation`: Disable test vector validation
  - **Lines 218-222:** Default case: Append argument to launch pattern filename

**Lines 227-233:** Load YAML configuration
- Line 227-228: Construct full path to `cumac_cp_config.yaml` using `get_full_path_file()`
  - `CONFIG_CUBB_ROOT_DIR_RELATIVE_NUM` defines relative path depth
- Line 229: Log YAML file path
- Lines 231-233: Parse YAML file and get root node

**Lines 236-243:** CPU core affinity configuration
- Line 237: Check if YAML defines `low_priority_core` setting
- Line 238: Read core number from YAML
- Lines 240-241: Bind current thread to specified CPU core if configured
- Line 243: Log assigned CPU core

**Lines 246-254:** Initialize nvlog (NVIDIA logging framework)
- Line 246: Read log name from YAML
- Line 247: Read IPC transport type from YAML
- Line 249-250: Construct full path to nvlog config file (`NVLOG_DEFAULT_CONFIG_FILE`)
- Line 252: Initialize nvlog with config file and log name, returns background thread ID
- Line 253: Initialize thread-local nvlog context
- Line 254: Log thread initialization confirmation

**Lines 256-257:** Setup signal handlers
- Line 257: Call `generic_signal_setup()` (likely handles SIGINT, SIGTERM, SIGSEGV, etc.)

**Lines 259-262:** Finalize configuration
- Line 259: Append `.yaml` to launch pattern filename
- Line 260: Log application name and launch pattern
- Line 262: Set pthread name to "cumac_cp" for debugging

**Lines 264-270:** Create objects and start message receiver
- Line 264: Create `cumac_cp_configs` object from YAML root node
- Line 266: Create `cumac_receiver` object with YAML and configs
- Line 267: Start receiver thread
- Line 270: Join receiver thread (blocks until receiver exits - infinite loop until shutdown)

**Line 272:** Close nvlog background thread

**Lines 274-278:** Exception handling
- Catches any `std::exception`, logs error message, sleeps 1 second for log flush, returns -1

**Lines 281-282:** Normal exit
- Log normal exit message and return 0

---

## cumac_cp_handler.cpp

**Location:** `/home/user/aerial-cuda-accelerated-ran/cuMAC-CP/src/cumac_cp_handler.cpp`

**Purpose:** Implements the message handler for cuMAC Control Plane. Processes scheduling requests from L2 stack via IPC, marshals data to/from cuMAC library, and manages task execution.

### Line-by-Line Explanation

**Lines 1-16:** Apache 2.0 license header

**Lines 18-43:** Includes
- Lines 18-22: System includes (string, time, new)
- Lines 23-38: Project includes:
  - nvlog, utilities, cuMAC API headers
  - IPC transport headers (`nv_phy_mac_transport.hpp`, `nv_phy_epoll_context.hpp`)
  - cuMAC CP headers (handler, task, test vectors, CUDA)

**Lines 40-43:** Namespace and tag
- Line 40-42: Using namespaces (std, nv, cumac, chrono)
- Line 45: Logging tag "CUMCP.HANDLER"

**Lines 47-72:** Utility macros for validation

**Lines 47-54:** `CHECK_PTR_NULL_FATAL` macro
- Checks if pointer is nullptr
- Logs fatal error with file, line, and pointer name if null
- Uses `NVLOGF_FMT` which terminates the process after logging

**Lines 56-63:** `CHECK_VALUE_EQUAL_ERR` macro
- Compares two values for equality
- Logs error (not fatal) if values don't match
- Useful for validating configuration consistency across cells

**Lines 65-72:** `CHECK_VALUE_MAX_ERR` macro
- Checks if value exceeds maximum
- Logs error if value > max
- Casts to uint32_t for printing

**Lines 75-89:** `cumac_init_msg_header()` template function
- Initializes IPC message header
- **Line 77:** Get message size from template type
- **Lines 78-81:** Set IPC message header fields:
  - `msg_id`: Message identifier
  - `cell_id`: Cell identifier
  - `msg_len`: Total message length
  - `data_len`: Payload data length (initially 0)
- **Lines 83-87:** Initialize cuMAC message header:
  - `message_count`: Number of messages (always 1)
  - `handle_id`: Cell handle
  - `type_id`: Message type
  - `body_len`: Message body size (excluding header)
- **Line 88:** Return pointer to message body (cast to template type `T`)

**Lines 91-96:** `sched_slot_data::init_slot_data()`
- Initializes scheduling slot data structure
- **Line 92:** Save cell count
- **Line 93:** Save handler pointer
- **Line 94:** Resize message vector for all cells
- **Line 95:** Initialize task pointer to nullptr

**Lines 98-140:** `sched_slot_data::reset_slot_data()`
- Resets slot data for new slot processing
- **Line 99:** Log reset operation with SFN/slot
- **Line 101:** Reset current cell ID to 0
- **Lines 103-121:** Check for incomplete previous slot:
  - **Line 103:** If task exists (previous slot not completed)
  - **Lines 104-105:** Log error - dropping incomplete slot
  - **Lines 108-117:** Release any unreleased IPC message buffers from previous slot
  - **Lines 119-120:** Free the cumac_task buffer
- **Lines 124-126:** Reset per-cell message caches
- **Lines 128-131:** Validate handler and task_ring pointers
- **Line 133:** Save new slot SFN/slot
- **Lines 134-137:** Allocate new task from ring pool:
  - Returns nullptr if ring is full (processing can't keep up)
  - Logs warning and drops slot
- **Line 139:** Reset the allocated task

**Lines 142-169:** `cumac_cp_handler::cumac_cp_handler()` constructor
- **Lines 142-144:** Initialize member variables, store references
- **Line 146:** Initialize configured cell count to 0
- **Line 147:** Initialize global tick counter
- **Line 148:** Calculate total group buffer size (max data size × cell count)
- **Lines 150-151:** Initialize task ring pointer and current SFN/slot
- **Lines 153-154:** Resize cell configs and throughput vectors
- **Line 156:** Zero-initialize buffer number structure
- **Lines 158-161:** Initialize all slot buffers (SCHED_SLOT_BUF_NUM = 4)
- **Lines 163-166:** Parse group test vector (for validation)
- **Line 168:** Initialize GPU semaphore for slot concurrency control

**Lines 171-175:** `cumac_cp_handler::~cumac_cp_handler()` destructor
- Frees `blerTargetActUe` array if allocated

**Lines 177-283:** `cumac_cp_handler::check_config_params()`
- Validates configuration parameters and allocates task buffers

**Lines 179-180:** Initialize group parameters
- **Line 179:** Zero-initialize entire `group_params` structure
- **Line 180:** Set noise variance `sigmaSqrd = 1.0`

**Lines 182-243:** Accumulate and validate per-cell parameters
- **Lines 182-242:** Loop through all cells:
  - **Lines 186-190:** Accumulate totals across cells:
    - `nUe`: Total UEs (scheduled UEs per cell × num cells)
    - `nCell`: Number of cells
    - `totNumCell`: Total number of cells
    - `nMaxSchdUePerRnd`: Max scheduled UEs per round
    - `nActiveUe`: Total active UEs
  - **Lines 192-216:** For first cell (cell_id == 0), initialize group parameters:
    - **Line 194:** `nPrbGrp`: Number of PRB groups
    - **Lines 196-197:** `nBsAnt`, `nUeAnt`: Base station and UE antennas
    - **Line 200:** `W`: Subcarrier count (12 × spacing × PRBs per PRG)
    - **Lines 202-208:** Copy scheduler parameters (max UEs, beta coeff, precoding/receiver schemes, allocation type)
    - **Lines 210-216:** Copy advanced parameters (column major, singular value threshold, MCS selection parameters, HARQ)
  - **Lines 218-241:** For subsequent cells, validate parameters match first cell:
    - Uses `CHECK_VALUE_EQUAL_ERR` macro for each parameter
    - Ensures all cells have consistent configuration

**Lines 245-251:** Log group parameters
- **Line 245:** Get current timestamp
- **Lines 248-251:** Log all important group parameters across two log lines

**Lines 253-277:** Initialize all task objects in ring pool
- **Line 253:** Get ring length (number of pre-allocated task slots)
- **Lines 255-277:** Loop through each task slot:
  - **Lines 257-261:** Get task buffer address and validate
  - **Lines 264-269:** Use placement new to construct `cumac_task` object in pre-allocated memory
  - **Lines 271-276:** Call `initiate_cumac_task()` to allocate GPU/CPU memory for task

**Lines 279-282:** Log completion and return
- **Line 279:** Get end timestamp
- **Lines 280-281:** Log buffer allocation duration and configuration summary
- **Line 282:** Return 0 (success)

**Lines 285-313:** `cumac_cp_handler::check_task_buf_size()`
- Validates that task buffer sizes don't exceed allocated sizes
- Returns early if task is nullptr
- Uses `CHECK_VALUE_MAX_ERR` macro for each buffer type:
  - UE_SELECTION buffers (lines 293-300)
  - PRB_ALLOCATION buffers (lines 303-310)

**Lines 315-319:** `cumac_task_callback_func()` callback wrapper
- Static C-style callback function
- Casts `void* arg` back to `cumac_cp_handler*`
- Calls member function `cumac_task_callback()`

**Lines 321-328:** `cumac_cp_handler::cumac_task_callback()`
- Called when cuMAC task completes
- Loops through all cells and sends SCH_TTI response for each

**Line 330:** Define `CUMAC_GPU_ALIGN_BYTES` (16-byte alignment for GPU buffers)

**Lines 333-361:** `cumac_cp_handler::malloc_cumac_buf()` template function
- Allocates memory for cuMAC buffers (CPU or GPU)
- **Lines 335-338:** If running on CPU or forced host memory:
  - Allocate pinned host memory via `cudaMallocHost()`
- **Lines 339-349:** If using contiguous group buffer:
  - **Line 342:** Get pointer within pre-allocated group buffer
  - **Line 343:** Advance offset by buffer size
  - **Lines 345-348:** Align offset to 16-byte boundary and validate size
- **Lines 351-354:** Otherwise allocate separate GPU memory via `cudaMalloc()`
- **Lines 356-359:** Optionally save buffer element count
- Returns 0 on success

**Lines 363-579:** `cumac_cp_handler::initiate_cumac_task()`
- Initializes a cumac_task with allocated memory

**Lines 365-369:** Validate task pointer

**Lines 371-378:** Set basic task properties
- **Lines 371-373:** Set callback function and arguments
- **Line 374:** Set cell number
- **Lines 375-376:** Copy debug option and group buffer enabled flag
- **Line 377:** Resize TTI request vector
- **Line 378:** Reset group buffer offset

**Lines 381-386:** Allocate debug buffer (host-pinned memory for GPU→CPU copies during debugging)

**Lines 389-409:** Allocate cell descriptor arrays
- **Lines 389-394:** Allocate CPU array of cell_desc_t structures
- **Lines 396-397:** Allocate GPU arrays for cell descriptors and task info
- **Lines 400-401:** Allocate large GPU buffers (per-cell buffer and group buffer)
- **Lines 403-409:** Initialize cell descriptor home pointers

**Lines 412-429:** Configure CPU/GPU execution mode
- **Line 412-415:** If `run_in_cpu == 1`: Force CPU execution
- **Line 416-419:** If `run_in_cpu == 2`: Alternate (even task_id → GPU, odd → CPU)
- **Line 420-423:** Default: GPU execution
- **Lines 426-429:** Create CUDA stream if multi-stream enabled and running on GPU

**Lines 431-436:** Set additional task configuration
- **Line 431:** Copy slot concurrent enable flag
- **Lines 433-436:** Set test vector pointer if available

**Lines 439-462:** Set group parameters
- **Line 439-441:** Get pointers to task's group parameter structures
- **Lines 443-469:** Copy parameters from `group_params` to task structures:
  - Basic counts (UEs, cells, active UEs)
  - Antenna/PRB configuration
  - Transmit power calculations
  - Precoding/receiver schemes
  - Scheduling parameters

**Lines 472-476:** Allocate PRG mask pointer array
- **Line 472:** Allocate host-pinned array of pointers (one per cell)
- **Lines 473-476:** Allocate GPU buffers for each cell's PRG mask

**Lines 478-500:** Calculate buffer sizes and allocate large buffers
- **Lines 478-480:** Calculate sizes for precoding, detection, and channel estimate buffers
- **Lines 482-500:** Allocate all major buffers:
  - Cell IDs, cell association matrices
  - BLER targets, wideband SINR
  - Post-equalization SINR, singular values
  - Precoding/detection matrices, channel estimates

**Lines 487-488:** Initialize cell association buffers to zero

**Lines 490-491:** Copy BLER targets from host to device

**Lines 503-518:** Allocate scheduling solution buffers
- **Lines 503-513:** Allocate based on allocation type:
  - **Type 1 (consecutive):** Allocate PFM metric/ID arrays with power-of-2 sizing
  - **Type 0 (non-consecutive):** Simpler allocation
- **Lines 520-521:** Allocate layer and MCS selection solution buffers

**Lines 523-528:** Allocate UE status buffers (average rates, new data, TB error status)

**Lines 531-532:** Allocate PFM sort buffers

**Lines 535-546:** Initialize static CUDA buffers
- Write cell IDs to GPU memory (0, 1, 2, ...)

**Lines 549-558:** Allocate host-pinned input/output buffers for block copy operations
- These enable efficient CPU-GPU data transfer
- Force allocation in CPU memory (parameter = 1)

**Lines 560-572:** Copy structure metadata to GPU
- Copy group parameters, UE status, scheduling solution structures to GPU memory
- If group buffer enabled, also copy PRG mask pointer array

**Line 575:** Initialize cuMAC algorithm modules (creates CPU/GPU scheduler objects)

**Lines 577-578:** Log buffer allocation summary and return success

**Lines 581-584:** `cumac_cp_handler::set_task_ring()`
- Sets task ring pool and semaphore pointers

**Lines 586-636:** `cumac_cp_handler::on_config_request()`
- Handles CONFIG.request message from L2

**Lines 588-592:** Parse message and get cell configuration
- **Line 588:** Cast message buffer to config request structure
- **Line 589:** Get reference to cell configuration storage
- **Line 592:** Copy configuration from message body

**Lines 594-602:** Allocate BLER target array (first time only)
- **Line 594:** Check if this is first cell
- **Lines 596-601:** Allocate memory for all cells' BLER targets

**Lines 604-610:** Copy BLER target values
- Validate pointer and copy from message body

**Lines 612-613:** Log received configuration parameters

**Lines 616-619:** Finalize configuration when all cells configured
- **Line 616:** Increment configured cell count
- **Lines 617-619:** When all cells configured, call `check_config_params()`

**Lines 622-635:** Send CONFIG.response message
- **Lines 622-627:** Allocate response message from transport
- **Line 629:** Initialize message header
- **Line 630:** Set error code (0 = success)
- **Line 632:** Log sending response
- **Lines 634-635:** Send and post message

**Lines 638-654:** `cumac_cp_handler::on_start_request()`
- Handles START.request message
- Simply allocates response message, sets error code to 0, and sends

**Lines 656-672:** `cumac_cp_handler::on_stop_request()`
- Handles STOP.request message
- Simply allocates response message, sets error code to 0, and sends

**Lines 675-688:** `copy_from_ipc_buf()` template helper function
- Copies data from IPC buffer to task buffer (CPU or GPU)
- **Lines 677-680:** If running on CPU: Copy directly using transport helper
- **Lines 681-685:** If running on GPU without group buffer: Async GPU copy
- **Line 686:** Increment destination offset

**Lines 690-724:** `cumac_cp_handler::cell_copy_task()`
- Copies cell-specific channel estimate data for PRB_ALLOCATION task
- **Lines 692-695:** Get request header and calculate block size
- **Lines 699-723:** If PRB_ALLOCATION task enabled:
  - **Lines 709-713:** Cast buffers to multi-dimensional arrays for indexing
  - **Lines 711-714:** Copy channel estimates for each PRB group, inserting into cell-specific slot in group buffer

**Lines 727-866:** `cumac_cp_handler::on_sch_tti_request()`
- Main handler for SCH_TTI.request messages containing scheduling data

**Lines 729-737:** Parse message header
- Extract cell_id, SFN/slot, transport reference, configuration

**Lines 739-743:** Validate task pointer

**Line 745:** Set task bitmask from request

**Lines 747-749:** Get pointers to task structures

**Line 751:** Validate cell_id is within range

**Lines 753-783:** Validate common parameters (for 4T4R modules)
- Check cell ID, UE counts, antenna configuration match expectations
- Validate pointers are not null

**Lines 786:** Get source data buffer pointer

**Lines 788-822:** Process UE_SELECTION task data
- **Lines 790-807:** Populate cell association buffers (GPU memset or CPU memset)
- **Lines 809-811:** Increment data counters
- **Lines 813-821:** Copy PRG mask, wideband SINR, average rates from IPC buffer

**Lines 824-837:** Process PRB_ALLOCATION task data
- **Line 827:** Increment channel estimate counter
- **Lines 829-836:** Copy post-EQ SINR, singular values, detection/precoding matrices

**Lines 839-844:** Process MCS_SELECTION task data
- Copy TB error status from IPC buffer

**Lines 847-855:** Process PFM_SORT task data
- Copy PFM cell info structure

**Lines 857-862:** Handle group buffer mode
- If enabled, copy entire IPC data buffer to GPU group buffer in one async transfer

**Lines 864-865:** Log received message details

**Lines 868-882:** `cumac_cp_handler::print_cumac_cp_thrput()`
- Prints throughput statistics for all cells
- Logs slots processed and error count
- Resets counters after printing

**Lines 884-899:** `cumac_cp_handler::push_cumac_task()`
- Pushes completed task into processing queue
- **Lines 886-890:** Get task and log push operation
- **Lines 893-894:** Calculate output data sizes and validate buffer sizes
- **Lines 896-898:** Record enqueue timestamp, enqueue task, post semaphore

**Lines 901-989:** `cumac_cp_handler::send_sch_tti_response()`
- Sends SCH_TTI.response message back to L2 with scheduling results

**Lines 903-916:** Setup and allocate response message
- Get transport, allocate message descriptor

**Lines 918-922:** Initialize response header with SFN/slot

**Line 924:** Get scheduled UE count
**Line 925:** Initialize IPC offset

**Lines 927-944:** Copy UE_SELECTION results
- **Lines 929-930:** Copy scheduled UE IDs from task output buffer
- **Lines 932-937:** Remap global UE IDs to per-cell UE IDs
- **Lines 938-939:** Set buffer offset in response
- **Lines 940-943:** Optional debug logging

**Lines 946-953:** Copy PRB_ALLOCATION results
- Calculate allocation solution size based on allocation type
- Copy to IPC buffer and set offset

**Lines 955-961:** Copy LAYER_SELECTION results

**Lines 963-969:** Copy MCS_SELECTION results

**Lines 971-976:** Copy PFM_SORT results

**Line 978:** Set total data length

**Lines 980-984:** Send response
- Log response details
- Send and notify transport
- Increment throughput counter

**Lines 991-993:** `cumac_cp_handler::get_sched_slot_data()`
- Returns reference to scheduling slot data
- Uses lower 2 bits of slot number as index (4 slot buffers)

**Lines 995-1066:** `cumac_cp_handler::handle_slot_msg()`
- Main message dispatcher for slot-level messages

**Lines 997-1001:** Log incoming message

**Lines 1003-1008:** Skip if not all cells configured yet

**Lines 1010-1022:** Handle first message of new slot
- **Line 1010:** Get slot data structure
- **Lines 1011-1021:** If this is a new slot:
  - Increment global tick
  - Reset slot data for new slot
  - Record start timestamp

**Lines 1025-1065:** Dispatch based on message type
- **Lines 1027-1039:** `CUMAC_SCH_TTI_REQUEST`: Save message descriptor (don't release yet)
- **Lines 1040-1061:** `CUMAC_TTI_END`:
  - Increment cell counter
  - If all cells processed:
    - Record timestamp
    - Push task to queue
    - Print throughput if 1 second elapsed
  - Release message

**Lines 1068-1090:** `cumac_cp_handler::handle_slot_msg_reorder()`
- Variant with message reordering support
- **Lines 1074-1081:** Reset slot data on new slot
- **Line 1083:** Push message into per-cell cache
- **Lines 1086-1089:** Pull and process messages in order

---

## cumac_cp_handler.hpp

**Location:** `/home/user/aerial-cuda-accelerated-ran/cuMAC-CP/src/cumac_cp_handler.hpp`

**Purpose:** Header file defining the cuMAC Control Plane handler interface, data structures, and message processing classes.

### Line-by-Line Explanation

**Lines 1-16:** Apache 2.0 license header

**Lines 18-19:** Include guard
- `#ifndef _CUMAC_CP_HANDLER_HPP_` / `#define _CUMAC_CP_HANDLER_HPP_`
- Prevents multiple inclusion

**Lines 21-43:** System and project includes
- Lines 21-26: System includes (string, time, semaphore, atomic, vector)
- Lines 28-43: Project includes (cuMAC API, nvlog, IPC utilities, task management)

**Lines 46-51:** Constants
- **Line 51:** `SCHED_SLOT_BUF_NUM 4` - Number of slot buffers for pipelining
  - Allows simultaneous handling of 4 slots at different stages
- **Line 54:** `MAX_MSG_NUM_PER_CELL 4` - Maximum messages per cell per slot

**Line 57:** Type alias
- `cumac_cell_configs_t` = `MAC_SCH_CONFIG_REQUEST` structure

**Lines 64-96:** `cumac_cp_thrput_t` class
- Throughput statistics tracker

**Lines 71-73:** Constructor
- Initializes all counters to zero via `reset()`

**Lines 80-82:** Copy constructor
- Resets counters rather than copying (unusual but intentional)

**Lines 87-90:** `reset()` method
- Sets atomic counters to zero

**Lines 92-94:** Member variables
- **Line 92:** `cumac_slots` - Number of processed slots
- **Line 94:** `error` - Error indication counter
- Both are atomic for thread-safe access

**Lines 103-114:** Placeholder structures
- `cell_ctrl_data_t` and `du_config_data_t`
- Currently just contain placeholder `cell_tti_data` field

**Line 116:** Forward declaration of `cumac_cp_handler`

**Lines 124-189:** `cell_msg_cache` class
- Message cache for reordering support

**Lines 130-133:** Constructor
- Initializes push/pull indices to 0

**Lines 142-151:** `reset_cell_data()` method
- Resets cache only if all messages have been pulled
- Returns 0 on success, -1 if messages still pending

**Lines 160-168:** `push_msg()` method
- Adds message to cache
- Returns -1 if cache is full

**Lines 175-182:** `pull_msg()` method
- Returns pointer to next message, or nullptr if empty
- Increments pull index

**Line 184:** Member variable
- `cell_msgs[MAX_MSG_NUM_PER_CELL]` - Array of cached messages

**Lines 187-188:** Private members
- `push_index` and `pull_index` for managing cache

**Lines 197-237:** `sched_slot_data` class
- Container for per-slot state

**Lines 203-209:** Constructor
- Initializes all members to default/invalid values

**Line 219:** `init_slot_data()` declaration
- Takes handler pointer and cell count

**Line 226:** `reset_slot_data()` declaration
- Takes SFN/slot identifier

**Lines 228-233:** Public member variables
- **Line 228:** `curr_cell_id` - Current cell being processed
- **Line 229:** `cell_num` - Total cell count
- **Line 231:** `ss_sched` - SFN/slot identifier
- **Line 232:** `task` - Associated cuMAC task pointer
- **Line 233:** `slot_msgs` - Vector of per-cell message caches

**Lines 235-236:** Private members
- `handler` - Pointer to parent handler

**Lines 247-490:** `cumac_cp_handler` class
- Main control plane handler

**Lines 256:** Constructor declaration
- Takes configuration and transport wrapper

**Line 261:** Destructor declaration

**Line 269:** `set_task_ring()` declaration
- Sets task ring pool and semaphore

**Line 276:** `print_cumac_cp_thrput()` declaration
- Prints throughput statistics

**Line 283:** `push_cumac_task()` declaration
- Pushes task for processing

**Lines 290-311:** Message handler method declarations
- `on_config_request()` - CONFIG.request handler
- `on_param_request()` - PARAM.request handler (not implemented in .cpp)
- `on_start_request()` - START.request handler
- `on_stop_request()` - STOP.request handler
- `on_sch_tti_request()` - SCH_TTI.request handler
- `cell_copy_task()` - Cell data copy helper

**Lines 336-362:** Callback and response methods
- `cumac_task_callback()` - Task completion callback
- `send_sch_tti_response()` - Send response to L2
- `handle_slot_msg()` - Message dispatcher
- `handle_slot_msg_reorder()` - Message dispatcher with reordering

**Lines 369-372:** `get_cell_ctrl_data()` accessor
- Returns reference to cell control data

**Lines 381:** `get_sched_slot_data()` declaration
- Gets slot data for specific SFN/slot

**Lines 390-392:** `get_cumac_task()` accessor
- Returns task pointer for specific slot

**Lines 401:** `transport()` accessor
- Returns transport for specific cell

**Lines 408:** `transport_wrapper()` accessor
- Returns transport wrapper reference

**Line 410:** Public member variable
- `task_ring` - Lock-free ring pool pointer

**Line 412:** Public member variable
- `configs` - Configuration reference

**Lines 419-422:** `get_buf_num()` accessor
- Returns buffer element counts

**Line 424:** Public member variable
- `gpu_sem` - GPU synchronization semaphore

**Lines 426-464:** Private method declarations
- `initiate_cumac_task()` - Task initialization
- `check_config_params()` - Configuration validation
- `check_task_buf_size()` - Buffer size validation
- `malloc_cumac_buf()` - Buffer allocation template

**Lines 466-489:** Private member variables
- **Line 466:** `global_tick` - Global tick counter
- **Line 468:** `ss_curr` - Current SFN/slot (atomic)
- **Line 470:** `trans_wrapper` - Transport wrapper reference
- **Line 472:** `task_sem` - Task semaphore pointer
- **Line 474:** `cell_ctrl_data` - Per-cell control data
- **Line 476:** `sched_slots[SCHED_SLOT_BUF_NUM]` - Slot buffer array
- **Line 478:** `group_params` - Cell group parameters
- **Line 480:** `buf_num` - Buffer element counts
- **Line 482:** `group_buf_size` - Group buffer size in bytes
- **Line 483:** `configured_cell_num` - Number of configured cells
- **Line 484:** `cell_configs` - Per-cell configuration vector
- **Line 485:** `blerTargetActUe` - BLER target array pointer
- **Line 487:** `group_tv` - Test vector data
- **Line 489:** `thrputs` - Per-cell throughput statistics vector

**Line 492:** End of include guard

---

## cumac_task.cpp

**Location:** `/home/user/aerial-cuda-accelerated-ran/cuMAC-CP/src/cumac_task.cpp`

**Purpose:** Implements the cuMAC task execution framework. Manages setup, execution, and completion of MAC scheduler tasks on CPU or GPU.

### Line-by-Line Explanation

**Lines 1-16:** Apache 2.0 license header

**Lines 18-34:** Includes
- System includes (string, time, semaphore)
- Project includes (nvlog, PHY utilities, cuMAC API, task/handler headers, CUDA helpers)

**Lines 36:** Using namespace
- `using namespace cumac`

**Line 38:** Logging tag
- "CUMCP.TASK"

**Line 40:** Debug constant
- `CPU_COPY_TEST 0` - CPU copy testing disabled

**Lines 42-49:** `CHECK_VALUE_EQUAL_ERR` macro
- Validates two values are equal, logs error if not

**Lines 52:** Static variable
- `task_instance_id` - Global counter for unique task IDs

**Lines 54-76:** `cumac_task::cumac_task()` constructor
- **Line 56:** Assign unique task ID and increment counter
- **Line 57:** Initialize SFN/slot to invalid value
- **Lines 59-75:** Create CUDA events for timing:
  - `ev_start`, `ev_copy1`, `ev_copy2`, `ev_setup_end` - Setup phase
  - `ev_run_start`, `ev_run1-4`, `ev_run_end` - Execution phase
  - `ev_callback_start`, `ev_callback_end` - Callback phase
  - `ev_debug` - Debug timing

**Lines 78-137:** `cumac_task::reset_cumac_task()` method
- Resets task for new slot processing

**Line 80:** Set new SFN/slot

**Lines 82-112:** Reset timing and flag variables
- Task bitmask, timestamps, timing measurements
- HARQ, half-precision, baseline MCS, CQI/RI flags
- DL indicator, column major flags

**Lines 114-115:** Set cell parameters

**Lines 117-118:** Log reset with all parameters

**Line 120:** Zero data number structure

**Lines 122-131:** Reset cell association buffers
- Clear buffers on CPU or GPU depending on execution mode

**Lines 134-136:** Initialize PFM sort task structure

**Lines 139-151:** `cumac_task::calculate_output_data_num()` method
- Calculates expected output buffer sizes
- **Lines 141-144:** Validate nUe = numUeSchdPerCellTTI × nCell
- **Lines 145-150:** Set output sizes based on allocation type

**Lines 153-173:** `cumac_task::init_cumac_modules()` method
- Creates CPU or GPU scheduler module objects
- **Lines 156-162:** If running on CPU: Create CPU scheduler objects
- **Lines 163-172:** If running on GPU: Create GPU scheduler objects and PFM sort

**Lines 175-229:** `cumac_task::compare_array()` template method
- Compares test vector data with cuMAC output for validation

**Lines 177-183:** Validate pointers are not null

**Lines 185-195:** If GPU data, copy to CPU debug buffer first

**Lines 197-221:** Perform byte-wise comparison
- **Lines 197:** Use `memcmp()` for fast comparison
- **Lines 199-218:** If mismatch found:
  - Find first differing element
  - Log test vector values
  - Log cuMAC values
  - Set error flag

**Lines 223-226:** Log success if arrays match

**Lines 231-257:** `cumac_task::print_array()` template method
- Prints array contents for debugging

**Lines 234-238:** Validate pointer

**Lines 240-252:** Copy GPU data to CPU if needed

**Lines 254-256:** Format and log array contents

**Lines 259-461:** `cumac_task::setup()` method
- Prepares task for execution by copying input data

**Lines 261-262:** Log setup start

**Lines 264-268:** Record start timestamp and CUDA event

**Lines 270-277:** Loop through cells and call handler methods:
- `on_sch_tti_request()` - Process scheduling request
- `cell_copy_task()` - Copy cell-specific data

**Line 279:** Get buffer number reference

**Lines 281-301:** Validate buffer sizes match expectations
- Check UE_SELECTION buffers
- Check PRB_ALLOCATION buffers
- Check PFM_SORT buffers

**Lines 303-312:** If group buffer enabled:
- Copy cell descriptors to GPU
- Call CUDA kernel to reorganize data in group buffer

**Lines 314-335:** Optional debug: Print input buffers

**Lines 338-370:** Copy channel estimate buffer
- **Lines 346-359:** Copy from CPU to GPU (or skip if group buffer mode)
- **Lines 361-369:** Optional debug: Print PRB_ALLOCATION buffers

**Lines 372-375:** Optional: Validate against test vectors

**Lines 377-381:** Record setup end timestamp and event

**Lines 384-454:** Call setup() for each cuMAC module
- **Lines 384-396:** UE_SELECTION setup (CPU or GPU)
- **Lines 398-412:** PRB_ALLOCATION setup (CPU or GPU)
- **Lines 414-426:** LAYER_SELECTION setup (CPU or GPU)
- **Lines 428-440:** MCS_SELECTION setup (CPU or GPU)
- **Lines 442-454:** PFM_SORT setup (GPU only, CPU not supported)

**Lines 456-460:** Record final setup event and return

**Lines 464-731:** `cumac_task::run()` method
- Executes cuMAC scheduling algorithms

**Lines 465-469:** Wait for previous slot if slot concurrency disabled
- Implements mutual exclusion via semaphore

**Lines 471-472:** Log run start with parameters

**Lines 476-481:** Record run start timestamp and CUDA event

**Lines 484-512:** Execute UE_SELECTION
- **Lines 486-495:** Run algorithm (CPU or GPU)
- **Lines 497-511:** Copy output (scheduled UE IDs) to CPU buffer

**Lines 514-517:** Record timing event

**Lines 520-593:** Execute PRB_ALLOCATION
- **Lines 524-528:** Remap avgRatesActUe to avgRates based on selected UEs
- **Lines 531-543:** Copy avgRates to cuMAC buffer (CPU, GPU, or group buffer)
- **Lines 545-558:** Optional debug: Print buffers
- **Lines 563-572:** Run algorithm (CPU or GPU)
- **Lines 574-592:** Copy output (allocation solution) to CPU buffer

**Lines 595-598:** Record timing event

**Lines 601-634:** Execute LAYER_SELECTION
- Similar structure: run algorithm, copy output

**Lines 636-639:** Record timing event

**Lines 642-704:** Execute MCS_SELECTION
- **Lines 645-649:** Remap tbErrLastActUe to tbErrLast
- **Lines 652-669:** Copy tbErrLast to cuMAC buffer
- **Lines 674-683:** Run algorithm (CPU or GPU)
- **Lines 685-703:** Copy output (MCS solution) to CPU buffer

**Lines 707-718:** Execute PFM_SORT
- GPU only, directly writes to output buffer

**Lines 720-728:** Finalize execution
- Record final event
- Synchronize stream and release semaphore if concurrency disabled

**Lines 733-856:** `cumac_task::callback()` method
- Called after task completes, sends results back to L2

**Lines 737:** Record callback timestamp

**Lines 739-761:** If GPU mode:
- **Lines 741-758:** Copy all output buffers to CPU asynchronously
- **Lines 759-760:** Record timing events and synchronize

**Lines 763-774:** Special handling for allocType=0
- Remap allocation solution to per-cell UE IDs

**Line 776:** Record response timestamp

**Line 778:** Call user callback function

**Lines 781-786:** Release IPC buffers
- Loop through cells and release message descriptors

**Line 788:** Record end timestamp

**Lines 790-794:** Optional: Validate outputs against test vectors

**Lines 796-820:** Optional debug: Print output buffers

**Lines 822-847:** If GPU mode, calculate and log timing metrics
- Event elapsed times for each phase
- CPU timestamps converted to milliseconds

**Lines 850-853:** Log detailed CPU timing breakdown

**Line 855:** Return task bitmask

**Lines 858-897:** `cumac_task::validate_buffer_setup()` method
- Validates input buffers against test vectors during setup

**Lines 860-863:** Return if no test vector

**Line 865:** Synchronize stream

**Lines 867-877:** Validate UE_SELECTION buffers

**Lines 879-890:** Validate PRB_ALLOCATION buffers

**Lines 892-895:** Validate PFM_SORT buffers

**Lines 899-949:** `cumac_task::validate_buffer_callback()` method
- Validates output buffers against test vectors after completion

**Lines 901-906:** Return if no test vector, synchronize stream

**Lines 908-916:** Validate UE_SELECTION outputs

**Lines 918-930:** Validate PRB_ALLOCATION outputs

**Lines 932-935:** Validate LAYER_SELECTION outputs

**Lines 937-942:** Validate MCS_SELECTION outputs

**Lines 944-947:** Validate PFM_SORT outputs

---

## Summary

The cuMAC-CP component consists of approximately 4 main source files implementing the MAC scheduler control plane:

1. **main.cpp** (284 lines): Application entry point with initialization, argument parsing, and signal handling
2. **cumac_cp_handler.cpp** (1090 lines): Message processing, configuration management, and task orchestration
3. **cumac_cp_handler.hpp** (492 lines): Class interfaces and data structure definitions
4. **cumac_task.cpp** (950 lines): Task execution framework with CPU/GPU support

**Total: ~2,816 lines of code** implementing:
- IPC-based message handling for L2 integration
- Multi-cell MAC scheduler coordination
- GPU-accelerated scheduling algorithms with CPU fallback
- Pipelined slot processing (4 concurrent slots)
- Test vector validation
- Comprehensive logging and diagnostics
