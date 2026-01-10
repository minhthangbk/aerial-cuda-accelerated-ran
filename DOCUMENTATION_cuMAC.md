# cuMAC Component Documentation

## Overview
This document provides comprehensive line-by-line documentation for all C++/CUDA source files in the cuMAC (CUDA-accelerated MAC scheduler) component. cuMAC implements GPU-accelerated MAC layer scheduling algorithms for 5G NR, supporting both 4T4R (SU-MIMO) and 64T64R (MU-MIMO) configurations.

**Total Files**: 112
**Component Purpose**: MAC scheduler library providing GPU-accelerated scheduling algorithms including UE selection, PRB allocation, layer selection, and MCS selection.

---

## Table of Contents
1. [API Files](#api-files)
2. [4T4R Algorithm Files](#4t4r-algorithm-files)
3. [64T64R Algorithm Files](#64t64r-algorithm-files)
4. [Utility Files](#utility-files)
5. [Example Files](#example-files)

---

## API Files

### `/home/user/aerial-cuda-accelerated-ran/cuMAC/src/api.h`
**Lines**: 894
**Purpose**: Core API header defining all data structures, constants, and interfaces for the cuMAC library. This is the primary interface for integrating cuMAC into L2 stack applications.

#### Line-by-Line Documentation:

**Lines 1-16**: Apache 2.0 license header
- Standard NVIDIA copyright and license information
- SPDX identifiers for automated license compliance

**Line 18**: `#pragma once`
- Include guard to prevent multiple inclusion of this header file

**Lines 20-24**: CUDA and complex number includes
- **Line 20**: `cuda_fp16.h` - CUDA half-precision floating-point support for FP16 operations
- **Line 21**: `cuda.h` - Core CUDA driver API
- **Line 22**: `cuda_runtime.h` - CUDA runtime API for device management and memory operations
- **Line 23**: `cuComplex.h` - CUDA complex number types (cuComplex, cuDoubleComplex)
- **Line 24**: `cuda_bf16.h` - CUDA bfloat16 precision support for ML workloads

**Lines 26-27**: Namespace declaration
- **Line 27**: Opens the `cumac` namespace to encapsulate all cuMAC library symbols

**Lines 28-45**: Core system constants
- **Line 29**: `maxNumCoorCells_ = 20` - Maximum number of coordinated cells in a cell group (for CoMP)
- **Line 30**: `maxNumActUePerCell_ = 1024` - Maximum active UEs per cell, must be power of 2
- **Line 31**: `maxNumUegPerCell_ = 128` - Maximum UE groups per cell for MU-MIMO, power of 2
- **Line 32**: `maxNumSchdUePerCellTTI_ = 16` - Maximum scheduled UEs per cell per TTI
- **Line 33**: `maxNumUeSchdPerCell_ = 16` - Maximum UEs that can be scheduled per cell
- **Line 34**: `maxNumLayerPerGrpDL_ = 16` - Maximum MIMO layers per UE group for downlink
- **Line 35**: `maxNumLayerPerGrpUL_ = 8` - Maximum MIMO layers per UE group for uplink
- **Line 36**: `totNumPuschDmrsPort_ = 8` - Total PUSCH DMRS antenna ports (uplink reference signals)
- **Line 37**: `totNumPdschDmrsPort_ = 8` - Total PDSCH DMRS antenna ports (downlink reference signals)
- **Line 38**: `maxNumBsAnt_ = 64` - Maximum base station antenna ports (supports massive MIMO)
- **Line 39**: `maxNumUeAnt_ = 4` - Maximum UE antenna ports (4x4 MIMO)
- **Line 40**: `maxNumPrgPerCell_ = 273` - Maximum PRB groups per cell (for 100 MHz @ 30 kHz SCS)
- **Line 41**: `maxNumUeForGrpPerCell_ = 128` - Maximum UEs considered for grouping, power of 2
- **Line 42**: `maxNumUeGrpSchdPerCell_ = 16` - Maximum UE groups scheduled per cell
- **Line 43**: `maxNumLayerPerUe_ = 4` - Maximum MIMO layers per individual UE
- **Line 44**: `minPow2MaxNumUeGrpPercell_ = 16` - Smallest power of 2 >= maxNumUeGrpSchdPerCell_

**Lines 46-71**: `multiCellMuGrpList` structure - MU-MIMO UE grouping list
- **Line 47**: Structure definition for multi-cell MU-MIMO UE grouping results
- **Lines 48-53**: `numUeInGrp` pointer and documentation
  - **Line 48**: Pointer to array of UE counts per group
  - **Line 49-53**: Format specification: 1D array of size `maxNumCoorCells_*maxNumUegPerCell_`
  - Index calculation: `cIdx*maxNumUegPerCell_ + uegIdx` gives number of UEs in group
- **Lines 55-62**: `ueId` pointer and documentation
  - **Line 55**: Pointer to array of UE identifiers in each group
  - **Line 57**: Array size: `maxNumCoorCells_*maxNumUegPerCell_*maxNumLayerPerGrpDL_`
  - **Line 61**: Index: `cIdx*maxNumUegPerCell_*maxNumLayerPerGrpDL_ + uegIdx*maxNumLayerPerGrpDL_ + uIdx`
  - **Line 62**: `0xFFFF` indicates invalid/unused element
- **Lines 64-70**: `subbandId` pointer and documentation
  - **Line 64**: Pointer to subband allocation indices for each UE group
  - **Line 66**: Array size: `maxNumCoorCells_*maxNumUegPerCell_`
  - **Line 69**: Index: `cIdx*maxNumUegPerCell_ + uegIdx`
  - **Line 70**: `-1` indicates no subband allocation for group

**Lines 73-271**: `cumacCellGrpUeStatus` structure - Per-UE status information
This structure maintains per-UE state that persists across TTIs.

- **Lines 76-84**: `lastSchdSlotActUe` - Last scheduled slot index per UE
  - **Line 76**: `uint32_t*` pointer to slot indices
  - **Line 78**: Used for both 4TR SU-MIMO and 64TR MU-MIMO
  - **Line 79**: 1D array of size `nActiveUe`
  - **Line 81**: `lastSchdSlotActUe[uIdx]` = last scheduled slot for UE uIdx
  - **Line 82**: Range: [0, 0xFFFFFFFE]
  - **Line 83**: `0xFFFFFFFF` = UE never scheduled
  - **Line 84**: Must be maintained throughout entire session

- **Lines 86-90**: `ueTxPow` - UE transmit power
  - **Line 86**: `float*` pointer to power values in Watts
  - **Line 87**: Total uplink TX power across all UE antennas
  - **Line 88**: 1D array of size `nActiveUe`
  - **Line 90**: `ueTxPow[uIdx]` = TX power in Watts for UE uIdx

- **Lines 92-96**: `noiseVarActUe` - Per-UE noise variance
  - **Line 92**: `float*` pointer to noise variance values
  - **Line 93**: Per-Rx-antenna noise variance in Watts
  - **Line 94**: 1D array of size `nActiveUe`
  - **Line 96**: `noiseVarActUe[uIdx]` = noise variance for UE uIdx

- **Lines 98-103**: `avgRates` - Average data rates for selected UEs
  - **Line 98**: `float*` pointer to rate values
  - **Line 99**: For 4TR SU-MIMO only
  - **Line 100**: Long-term average data rates per TTI
  - **Line 101**: 1D array of size `nUe` (selected UEs)
  - **Line 103**: `avgRates[uIdx]` = average rate for selected UE uIdx

- **Lines 105-111**: `avgRatesActUe` - Average data rates for all active UEs
  - **Line 105**: `float*` pointer to rate values
  - **Line 106**: For both 4TR SU-MIMO and 64TR MU-MIMO
  - **Line 107**: Long-term average rates for all active UEs
  - **Line 108**: Must persist throughout session
  - **Line 109**: 1D array of size `nActiveUe`
  - **Line 111**: `avgRatesActUe[uIdx]` = average rate for active UE uIdx

- **Lines 113-119**: `cqiActUe` - Channel Quality Indicators
  - **Line 113**: `int8_t*` pointer to CQI values
  - **Line 114**: Most recent reported CQI levels
  - **Line 115**: 1D array of size `nActiveUe`
  - **Line 117**: `cqiActUe[uIdx]` = CQI level for UE uIdx
  - **Line 118**: `-1` indicates invalid element
  - **Line 119**: If NULL, SRS-based MCS selection used; otherwise CQI-based

- **Lines 121-128**: `riActUe` - Rank Indicators
  - **Line 121**: `int8_t*` pointer to RI values
  - **Line 122**: Most recent reported rank (number of layers)
  - **Line 123**: 1D array of size `nActiveUe`
  - **Line 125**: `riActUe[uIdx]` = RI value for UE uIdx
  - **Line 126**: Should be initialized to 1 for each UE
  - **Line 127**: `-1` indicates invalid
  - **Line 128**: If NULL, SRS-based layer selection; otherwise RI-based

- **Lines 130-136**: `pmiActUe` - Precoding Matrix Indicators
  - **Line 130**: `int8_t*` pointer to PMI values
  - **Line 131**: Most recent reported PMI values
  - **Line 132**: 1D array of size `nActiveUe`
  - **Line 134**: `pmiActUe[uIdx]` = PMI for UE uIdx
  - **Line 135**: `-1` indicates invalid
  - **Line 136**: Assumes CQI, RI, PMI all from same CSI report

- **Lines 138-148**: `prioWeightActUe` - Priority weights for UE selection
  - **Line 138**: `uint16_t*` pointer to weight values
  - **Line 139**: For 4TR SU-MIMO only
  - **Line 140**: Priority weights for all active UEs
  - **Line 141**: For priority-based UE selection
  - **Line 142**: Used by both Round Robin UE selection and PRG allocation
  - **Line 143**: Must persist throughout session
  - **Line 144**: 1D array of size `nActiveUe`
  - **Line 146**: `prioWeightActUe[uIdx]` = priority weight
  - **Line 147**: Should be initialized to 0 for each UE
  - **Line 148**: `0xFFFF` indicates invalid

- **Lines 150-155**: `bufferSize` - UE buffer depth
  - **Line 150**: `uint32_t*` pointer to buffer sizes
  - **Line 151**: For both 4TR SU-MIMO and 64TR MU-MIMO
  - **Line 152**: Per-UE buffer depth in bytes
  - **Line 153**: 1D array of size `nActiveUe`
  - **Line 155**: `bufferSize[uIdx]` = buffer depth in bytes for UE uIdx

- **Lines 157-167**: `tbErrLastActUe` - Transport Block error indicators (all active UEs)
  - **Line 157**: `int8_t*` pointer to error indicators
  - **Line 158**: For both 4TR SU-MIMO and 64TR MU-MIMO
  - **Line 159**: TB decoding error indicators
  - **Line 160**: Must persist throughout session
  - **Line 161**: 1D array of size `nActiveUe`
  - **Line 163**: `tbErrLastActUe[uIdx]` values:
    - `-1`: Last TX was retransmission (not new data)
    - `0`: CRC pass
    - `1`: CRC failure
  - **Line 167**: Set to -1 if last TX was retransmission

- **Lines 169-182**: `tbErrLast` - Transport Block error indicators (selected UEs)
  - **Line 169**: `int8_t*` pointer to error indicators
  - **Line 170**: TB decoding errors for selected UEs last transmission
  - **Lines 171-174**: For 4TR SU-MIMO
    - 1D array of size `nUe`
    - `tbErrLast[uIdx]` = error indicator for selected UE uIdx
  - **Lines 175-182**: For 64TR MU-MIMO
    - 1D array of size `nActiveUe`
    - Values: -1 (retrans), 0 (pass), 1 (fail)

- **Lines 184-194**: HARQ-related parameters section header
  - **Line 185**: Note: HARQ currently only supports type-1 PRG allocation
  - **Lines 186-194**: `newDataActUe` - New data indicator
    - For both 4TR and 64TR
    - Must persist throughout session
    - 1D array of size `nActiveUe`
    - Values: 0 (retransmission), 1 (new data), -1 (invalid)

- **Lines 196-209**: `allocSolLastTx` - Last PRG allocation solution
  - **Line 196**: `int16_t*` pointer to allocation indices
  - **Line 197**: PRG allocation from last transmission
  - **Line 198**: Currently only type-1 allocation
  - **Lines 199-203**: For 4TR SU-MIMO
    - Array size: `2*nUe`
    - Two elements per UE: [start PRG, end PRG+1)
    - `-1` = no PRG allocation
  - **Lines 204-209**: For 64TR MU-MIMO
    - Array size: `2*nActiveUe`
    - `allocSolLastTx[2*uIdx]` = start PRG
    - `allocSolLastTx[2*uIdx+1]` = end PRG + 1

- **Lines 211-227**: `mcsSelSolLastTx` - Last MCS selection
  - **Line 211**: `int16_t*` pointer to MCS indices
  - **Line 212**: MCS from last transmission
  - **Lines 213-220**: For 4TR SU-MIMO
    - Array size: `nUe`
    - Values: 0-27 (MCS index table 2, TS 38.214)
    - `-1` = invalid
  - **Lines 221-227**: For 64TR MU-MIMO
    - Array size: `nActiveUe`
    - Same MCS table support

- **Lines 229-242**: `layerSelSolLastTx` - Last layer selection
  - **Line 229**: `uint8_t*` pointer to layer counts
  - **Line 230**: Number of layers from last transmission
  - **Lines 231-236**: For 4TR SU-MIMO
    - Array size: `nUe`
    - Assumes layers with largest singular values selected
    - `0xFF` = invalid
  - **Lines 237-242**: For 64TR MU-MIMO
    - Array size: `nActiveUe`
    - Range: 0 to nUeAnt-1
    - `0xFF` (255) = invalid

- **Lines 244-251**: `beamformGainCurrTx` - Current beamforming gains
  - **Line 244**: `float*` pointer to gain values in dB
  - **Line 245**: For 64TR MU-MIMO only
  - **Line 246**: Per-UE beamforming gains for current transmission
  - **Line 247**: 1D array of size `nActiveUe`
  - **Line 249**: `beamformGainCurrTx[uIdx]` = BF gain in dB
  - **Line 250**: Initialize to -100.0 dB
  - **Line 251**: -100.0 indicates invalid

- **Lines 253-261**: `bfGainPrgCurrTx` - Per-PRG beamforming gains (current)
  - **Line 253**: `float*` pointer to PRG-level gains
  - **Line 254**: For 64TR MU-MIMO only
  - **Line 255**: Per-UE and per-PRG BF gains
  - **Line 256**: Array size: `nActiveUe*nPrbGrp`
  - **Line 259**: Index: `uIdx*nPrbGrp + prgIdx`
  - **Line 260**: Initialize to -100.0 dB
  - **Line 261**: -100.0 = invalid

- **Lines 263-270**: `beamformGainLastTx` - Last beamforming gains
  - **Line 263**: `float*` pointer to gain values
  - **Line 264**: For 64TR MU-MIMO only
  - **Line 265**: Per-UE BF gains from last transmission
  - **Line 266**: Array size: `nActiveUe`
  - **Line 268**: `beamformGainLastTx[uIdx]` = BF gain in dB
  - **Line 269**: Initialize to -100.0 dB
  - **Line 270**: -100.0 = invalid

**Lines 273-648**: `cumacCellGrpPrms` structure - Coordinated cell group parameters
This structure contains all configuration parameters and data buffers for the coordinated cell group.

- **Lines 275-280**: `dlSchInd` - DL/UL scheduling indicator
  - **Line 275**: `uint8_t` field, default = 1
  - **Line 276**: For both 4TR and 64TR
  - **Line 278**: 0 = UL scheduling, 1 = DL scheduling
  - **Line 280**: Default is 1 (downlink)

- **Lines 282-287**: `harqEnabledInd` - HARQ enable flag
  - **Line 282**: `uint8_t` field, default = 1
  - **Line 283**: For both 4TR and 64TR
  - **Line 285**: 0 = HARQ disabled, 1 = HARQ enabled
  - **Line 287**: Default is 1 (enabled)

- **Lines 289-292**: `nCell` - Number of cells
  - **Line 289**: `uint16_t` field
  - **Line 290**: For both 4TR and 64TR
  - **Line 291**: Total number of cells in coordinated cell group
  - **Line 292**: Range: [1, maxNumCoorCells_]

- **Lines 294-298**: `nUe` - Number of selected UEs
  - **Line 294**: `uint16_t` field
  - **Line 295**: For 4TR SU-MIMO only
  - **Line 296**: Total scheduled UEs for all cells per TTI
  - **Line 297**: `nUe = nCell*numUeSchdPerCellTTI`
  - **Line 298**: Upperbound when numUeSchdPerCellTTIArr is used

- **Lines 300-303**: `nActiveUe` - Total active UEs
  - **Line 300**: `uint16_t` field
  - **Line 301**: For both 4TR and 64TR
  - **Line 302**: Total active UEs in all coordinated cells
  - **Line 303**: Range: [0, maxNumCoorCells_*maxNumActUePerCell_]

- **Lines 305-312**: `numUeSchdPerCellTTI` - Scheduled UEs per cell per TTI
  - **Line 305**: `uint8_t` field, default = 16
  - **Line 306**: For 4TR SU-MIMO
  - **Line 307**: Number of UEs scheduled per TTI per cell
  - **Line 308**: Upperbound if numUeSchdPerCellTTIArr is used
  - **Line 309**: Assumption: 6 <= numUeSchdPerCellTTI <= 16
  - **Line 310**: For 64TR MU-MIMO
  - **Line 311**: Maximum total SU-MIMO and MU-MIMO UEs per TTI per cell
  - **Line 312**: Same range: 6 <= numUeSchdPerCellTTI <= 16

- **Lines 314-316**: `numUeForGrpPerCell` - UEs for grouping consideration
  - **Line 314**: `uint16_t` field, default = 16
  - **Line 315**: For 64TR MU-MIMO
  - **Line 316**: Number of UEs considered for MU-MIMO grouping per cell

- **Lines 318-332**: Maximum layers per UE parameters
  - **Lines 318-320**: `nMaxLayerPerUeSuDl` = 4 (SU-MIMO DL max layers)
  - **Lines 322-324**: `nMaxLayerPerUeSuUl` = 4 (SU-MIMO UL max layers)
  - **Lines 326-328**: `nMaxLayerPerUeMuDl` = 2 (MU-MIMO DL max layers per UE)
  - **Lines 330-332**: `nMaxLayerPerUeMuUl` = 2 (MU-MIMO UL max layers per UE)

- **Lines 334-348**: Maximum UEs and layers per group
  - **Lines 334-336**: `nMaxUePerGrpUl` = 8 (max UEs per group, UL)
  - **Lines 338-340**: `nMaxUePerGrpDl` = 16 (max UEs per group, DL)
  - **Lines 342-344**: `nMaxLayerPerGrpUl` = 8 (max layers per group, UL)
  - **Lines 346-348**: `nMaxLayerPerGrpDl` = 16 (max layers per group, DL)

- **Lines 350-358**: Maximum UE groups per cell
  - **Lines 350-353**: `nMaxUegPerCellDl` = 4 (max UE groups per cell, DL)
    - Range: [1, 16]
  - **Lines 355-358**: `nMaxUegPerCellUl` = 4 (max UE groups per cell, UL)
    - Range: [1, 16]

- **Lines 360-370**: MU-MIMO grouping parameters
  - **Lines 360-364**: `muGrpSrsSnrMaxGap` = 100.0 dB
    - Maximum SRS SNR gap among UEs in same MU group
    - Default: 6.0 dB
    - Set to 100.0 to disable SNR gap constraint
  - **Lines 366-370**: `muGrpSrsSnrSplitThr` = -100.0 dB
    - Threshold to split SRS SNR range for grouping
    - Default: 0 dB
    - -100.0 = no SNR range splitting

- **Lines 372-384**: UE grouping mode and trigger
  - **Lines 372-377**: `ueGrpMode` = 0
    - 0 = dynamic UE grouping per TTI
    - 1 = flag-triggered grouping (controlled by muGrpUpdate)
  - **Lines 379-384**: `muGrpUpdate` = 0
    - Trigger for MU-MIMO UE grouping in current TTI
    - 0 = not triggering, 1 = triggering

- **Lines 386-391**: `semiStatFreqAlloc` - Semi-static frequency allocation
  - **Line 386**: `uint8_t` field, default = 0
  - **Line 387**: For 64TR MU-MIMO
  - **Line 388**: Enable semi-static subband allocation
  - **Line 390**: 0 = disabled, 1 = enabled

- **Lines 393-400**: `bfPowAllocScheme` - Beamforming power allocation
  - **Line 393**: `uint8_t` field, default = 1
  - **Line 394**: Power allocation scheme for BF weights
  - **Line 395**: Currently only schemes 0 and 1 supported
  - **Line 396**: 0 = equal power for RX side per-layer BF gain
  - **Line 397**: 1 = equal power for TX side per-layer BF gain
  - **Line 398**: 2 = water-filling for per-layer BF gain
  - **Line 399**: 3 = water-filling for per-UE BF gain

- **Lines 402-408**: `mcsSelLutType` - MCS selection lookup table type
  - **Line 402**: `uint8_t` field, default = 0
  - **Line 403**: For both 4TR and 64TR
  - **Line 405**: 0 = LUT L1T1B024
  - **Line 406**: 1 = LUT L1T1B050PRGS01_GTC25
  - **Line 408**: Only supports MCS table 2 (TS 38.214 Table 5.1.3.1-2)

- **Lines 410-413**: `mcsSelSinrCapThr` - SINR capping threshold for MCS
  - **Line 410**: `float` field, default = 25.99 dB
  - **Line 411**: For both 4TR and 64TR
  - **Line 412**: SINR capping threshold for MCS selection
  - **Line 413**: Default = minimum SINR for MCS 27 (25.99 dB)

- **Lines 415-420**: `mcsSelCqi` - CQI vs SINR for MCS selection
  - **Line 415**: `uint8_t` field, default = 0
  - **Line 416**: For both 4TR and 64TR
  - **Line 418**: 0 = use wideband SINR
  - **Line 419**: 1 = use wideband CQI

- **Lines 422-440**: Core physical layer parameters
  - **Line 422**: `nMaxActUePerCell` = maxNumActUePerCell_ (max active UEs per cell)
  - **Line 423**: `nPrbGrp` - total number of PRGs
  - **Line 424**: `nBsAnt` - BS TX & RX antenna ports (4 or 64)
  - **Line 425**: `nUeAnt` - UE TX & RX antenna ports (2 or 4), must be <= nBsAnt
  - **Line 426**: `W` - frequency bandwidth (Hz) of a PRG: 12 * SCS * PRBs_per_PRG
  - **Line 427**: `sigmaSqrd` - noise variance (or 1/SNR if normalized)
  - **Line 428**: `Pt_Rbg` - Not used (NA)
  - **Line 429**: `Pt_rbgAnt` - Not used (NA)
  - **Line 430**: `precodingScheme` - 0: no precoding, 1: SVD precoding
  - **Line 431**: `receiverScheme` - only supports 1 (MMSE-IRC)
  - **Line 432**: `allocType` - 0: non-consecutive type-0, 1: consecutive type-1
  - **Line 433**: `betaCoeff` = 1.0 - coefficient for balancing cell-center/cell-edge UE performance
  - **Line 434**: `sinValThr` = 0.1 - singular value threshold for layer selection (0, 1)
  - **Line 435**: `corrThr` = 0.5 - channel correlation threshold for layer selection (0, 1)
  - **Line 436**: `prioWeightStep` = 100 - priority weight increment per TTI if not scheduled
  - **Line 437**: `muCoeff` = 1.5 - coefficient for prioritizing MU-MIMO UEs
  - **Line 438**: `zfCoeff` = 1e-16 - regularization coefficient for zero-forcing beamformer
  - **Line 439**: `srsSnrThr` = -3.0 dB - SRS SNR threshold for MU-MIMO feasibility
  - **Line 440**: `chanCorrThr` = 0.7 - squared channel correlation threshold for UE grouping (default 0.1)

- **Lines 443-450**: `currSlotIdxPerCell` - Current slot indices
  - **Line 443**: `uint32_t*` pointer
  - **Line 444**: For both 4TR and 64TR
  - **Line 445**: Current slot index for each cell
  - **Line 446**: 1D array of size `nCell`
  - **Line 448**: `currSlotIdxPerCell[cIdx]` = slot index for cell cIdx
  - **Line 449**: Range: [0, 0xFFFFFFFE]
  - **Line 450**: `0xFFFFFFFF` = invalid

- **Lines 452-456**: `cellId` - Cell identifiers
  - **Line 452**: `uint16_t*` pointer
  - **Line 453**: For 4TR SU-MIMO
  - **Line 454**: Coordinated cell indexes
  - **Line 455**: 1D array of indexes (0, 1, ..., nCell-1)
  - **Line 456**: Currently only supports starting from 0

- **Lines 458-466**: `cellAssoc` - Cell-UE association for selected UEs
  - **Line 458**: `uint8_t*` pointer
  - **Line 459**: For 4TR SU-MIMO
  - **Line 460**: Cell-UE association profile for selected UEs per TTI
  - **Line 461**: 1D array, size: `nCell*nUe`
  - **Line 464**: `cellAssoc[cIdx*nUe + uIdx]` = 1 if UE associated to cell, 0 otherwise
  - **Line 465**: Set to 0 for all cells if setSchdUePerCellTTI[uIdx] is 0xFFFF
  - **Line 466**: Uses global UE ID mapping from setSchdUePerCellTTI

- **Lines 468-474**: `numUeSchdPerCellTTIArr` - Per-cell scheduled UE counts
  - **Line 468**: `uint8_t*` pointer
  - **Line 469**: For 4TR SU-MIMO
  - **Line 470**: Array of UEs scheduled per TTI for each cell
  - **Line 471**: 1D array, size: `nCell`
  - **Line 473**: `numUeSchdPerCellTTIArr[cIdx]` = number of scheduled UEs
  - **Line 474**: Assumption: `<= numUeSchdPerCellTTI` for all cells

- **Lines 476-481**: `cellAssocActUe` - Cell-UE association for all active UEs
  - **Line 476**: `uint8_t*` pointer
  - **Line 477**: Cell-UE association for all active UEs
  - **Line 478**: Array size: `nCell*nActiveUe`
  - **Line 481**: `cellAssocActUe[cIdx*nActiveUe + uIdx]` = 1 if associated, 0 otherwise

- **Lines 483-489**: `blerTargetActUe` - BLER targets
  - **Line 483**: `float*` pointer
  - **Line 484**: For both 4TR and 64TR
  - **Line 485**: BLER targets for all active UEs
  - **Line 486**: Array size: `nActiveUe`
  - **Line 488**: `blerTargetActUe[uIdx]` = BLER target
  - **Line 489**: Default value: 0.1 (10% BLER)

- **Lines 491-505**: Channel estimation buffers (FP32)
  - **Line 493**: `estH_fr` - (FP32) CFR channel coefficients for selected UEs
  - **Line 494**: `estH_fr_actUe` - CFR channel for all active UEs
  - **Line 495**: `estH_fr_actUe_prd` - Channel prediction buffer
  - **Lines 496-505**: `prdMat` - DL precoding weights
    - Array size: `nCell*nPrbGrp*nBsAnt*MaxNumLayerPerGrpDL_`
    - Index: `cIdx*nPrbGrp*nBsAnt*MaxNumLayerPerGrpDL_ + prgIdx*nBsAnt*MaxNumLayerPerGrpDL_ + antIdx*MaxNumLayerPerGrpDL_ + layerIdx`
    - Precoder weight from layer to TX antenna on PRG for cell
    - Unused entries and unallocated PRGs set to 0

- **Lines 507-509**: Additional matrices
  - **Line 507**: `prdMat_actUe` - Precoder for all active UEs
  - **Line 508**: `detMat` - Detector matrix for selected/scheduled UEs
  - **Line 509**: `detMat_actUe` - Detector for all active UEs

- **Lines 511-521**: `sinVal` - Singular values
  - **Line 511**: `float*` pointer
  - **Line 512**: For 4TR SU-MIMO
  - **Line 513**: Singular values per cell-UE link, per PRG, per layer
  - **Line 514**: Array size: `nActiveUe*nPrbGrp*nUeAnt`
  - **Line 515**: Per-UE, per-PRG, per-layer singular values from SVD
  - **Line 516**: Stored in descending order per UE per PRG
  - **Line 520**: Index: `uIdx*nPrbGrp*nUeAnt + prgIdx*nUeAnt + layerIdx`
  - **Line 521**: `sinVal[index]` = layerIdx-th largest singular value

- **Lines 522-523**: Additional singular value buffers
  - **Line 522**: `sinVal_actUe` - Singular values for all active UEs
  - **Line 523**: `estH_fr_perUeBuffer` - Per-UE organized channel estimates

- **Lines 525-526**: Half-precision buffers
  - **Line 526**: `estH_fr_half` - (FP16) CFR channel coefficients, bfloat16 format

- **Lines 528-537**: `postEqSinr` - Post-equalization SINR
  - **Line 528**: `float*` pointer
  - **Line 529**: For 4TR SU-MIMO only
  - **Line 530**: Per-PRG per-layer post-equalization SINRs
  - **Line 531**: Must persist throughout session
  - **Line 532**: Array size: `nActiveUe*nPrbGrp*nUeAnt`
  - **Line 536**: Index: `uIdx*nPrbGrp*nUeAnt + prgIdx*nUeAnt + layerIdx`
  - **Line 537**: Note: Should be allocated at init, not per TTI

- **Lines 538-547**: `wbSinr` - Wideband SINR
  - **Line 538**: `float*` pointer
  - **Line 539**: For both 4TR and 64TR
  - **Line 540**: Per-layer wideband SINRs for all active UEs
  - **Line 541**: Stores most recent wideband SINR from SU or MU transmission
  - **Line 542**: Array size: `nActiveUe*nUeAnt`
  - **Line 545**: Index: `uIdx*nUeAnt + layerIdx`
  - **Line 546**: If single wideband SINR available, set layerIdx > 0 to 0
  - **Line 547**: Initialize to MCS 0 required SINR

- **Lines 549-560**: HARQ-related PRG mask
  - **Line 551**: `prgMsk` - `uint8_t**` pointer
  - **Line 552**: For 4TR SU-MIMO only
  - **Line 553**: Per-cell bitmap for PRG availability
  - **Line 554**: 2D array, size: `nCell X nPrbGrp`
  - **Line 559**: `prgMsk[cIdx][prgIdx]` = availability indicator
  - **Line 560**: 0 = unavailable, 1 = available

- **Lines 562-605**: AODT (Aerial ODT) specific buffers
  - **Lines 563-577**: `prdMat_asim` - Aerial Sim format precoder
    - SVD right matrix V from H = U*Sigma*V^H
    - Size: `nUe*nPrbGrp*nBsAnt*nBsAnt` (DL) or `nUe*nPrbGrp*nUeAnt*nUeAnt` (UL)
    - Per UE, per PRG, per symbol-TX antenna pair
  - **Lines 579-594**: `detMat_asim` - Aerial Sim format detector
    - SVD left matrix U from H = U*Sigma*V^H
    - Effective detector is U^H for DL, V^H for UL
    - Original U or V matrix passed
  - **Lines 596-605**: `sinVal_asim` - Aerial Sim format singular values
    - Size: `nUe*nPrbGrp*nUeAnt`
    - Per-UE, per-PRG, per-layer
    - Stored in descending order

- **Lines 607-648**: 64TR MU-MIMO specific buffers
  - **Lines 609-613**: `bsTxPow` - BS transmit power
    - Array of each RU's total DL TX power (Watts)
    - Array size: `nCell`
  - **Lines 615-628**: `srsEstChan` - SRS channel estimates
    - For 64TR MU-MIMO only
    - Per-cell array of PRG level SRS channels
    - For top numUeForGrpPerCell UEs after sorting
    - Stored as DL channels (RU to UE)
    - UE TX power excluded from magnitude
    - 2D array: `nCell X (nCell*numUeForGrpPerCell*nPrbGrp*nUeAnt*nBsAnt)`
    - Index: `srsEstChan[cIdx][uIdx*nPrbGrp*nUeAnt*nBsAnt + prgIdx*nUeAnt*nBsAnt + ueAntIdx*nBsAnt + bsAntIdx]`
  - **Lines 630-639**: `srsUeMap` - SRS UE index mapping
    - Per-cell UE index mapping for SRS channels
    - 2D array: `nCell X nActiveUe`
    - `srsUeMap[cIdx][uIdx]` = local index in srsEstChan
    - `-1` = SRS not available
    - Must update for top numUeForGrpPerCell UEs per cell
  - **Lines 641-647**: `srsWbSnr` - SRS wideband SNR
    - Reported wideband SNR in dB within SRS bandwidth
    - Array size: `nActiveUe`
    - Set to -100.0 dB when measurements unavailable

**Lines 650-773**: `cumacSchdSol` structure - Scheduling solutions
This structure contains the output scheduling decisions from cuMAC algorithms.

- **Lines 652-655**: `muGrpList` - MU-MIMO grouping list
  - For 64TR MU-MIMO only
  - Pointer to multiCellMuGrpList structure

- **Lines 657-664**: `ueOrderInGrp` - UE order within group
  - For 64TR MU-MIMO only
  - Order of each active UE in its MU-MIMO group
  - Array size: `nActiveUe`
  - Range: 0 to MaxNumLayerPerGrpDL_-1
  - Initialize to 0xFFFF

- **Lines 666-681**: `allocSol` - PRB group allocation solution
  - **Lines 668-674**: For 4TR SU-MIMO
    - Type-0: array size = `nCell*nPrbGrp`, each element is selected UE index
    - `-1` = PRG not allocated
    - Type-1: array size = `2*nUe`, [start PRG, end PRG+1) per UE
    - Uses UE ID mapping from setSchdUePerCellTTI
  - **Lines 675-681**: For 64TR MU-MIMO
    - Currently only type-1 supported
    - Array size: `2*nActiveUe`
    - `allocSol[2*uIdx]` = start PRG
    - `allocSol[2*uIdx+1]` = end PRG + 1
    - `-1` = no allocation

- **Lines 683-693**: `pfMetricArr` and `pfIdArr` - Proportional fair metrics
  - For 4TR SU-MIMO only
  - Only for type-1 PRB allocation
  - Array size = `nCell * min_pow2(nPrbGrp*numUeSchdPerCellTTI)`
  - Pre-allocated at initialization

- **Lines 695-711**: `mcsSelSol` - MCS selection solution
  - **Lines 697-704**: For 4TR SU-MIMO
    - Array size: `nUe`
    - MCS table 2 (TS 38.214), values 0-27
    - `-1` = invalid
  - **Lines 705-711**: For 64TR MU-MIMO
    - Array size: `nActiveUe`
    - Same MCS table support

- **Lines 713-726**: `setSchdUePerCellTTI` - Set of scheduled UE IDs
  - **Lines 715-720**: For 4TR SU-MIMO
    - Array size: `nCell*numUeSchdPerCellTTI`
    - `setSchdUePerCellTTI[cIdx*numUeSchdPerCellTTI + i]` = active UE ID
    - Range: 0 to nActiveUe-1
    - `0xFFFF` (65535) = invalid/no UE
  - **Lines 721-726**: For 64TR MU-MIMO
    - Array size: `nCell*numUeForGrpPerCell`
    - Same format

- **Lines 728-743**: `layerSelSol` - Layer selection solution
  - **Lines 730-735**: For 4TR SU-MIMO
    - Array size: `nUe`
    - Number of layers per UE
    - Layers with largest singular values
    - `0xFF` = invalid
  - **Lines 736-743**: For 64TR MU-MIMO
    - Array size: `nActiveUe`
    - Range: 0 to nUeAnt-1
    - `0xFF` (255) = invalid
    - Layers correspond to antenna ports starting from port 0

- **Lines 746-772**: 64TR MU-MIMO specific outputs
  - **Lines 747-754**: `muMimoInd` - MU-MIMO feasibility indicators
    - Array size: `nActiveUe`
    - 1 = feasible for MU-MIMO
    - 0 = only feasible for SU-MIMO
  - **Lines 756-763**: `sortedUeList` - Sorted UE list per cell
    - 2D array: `nCell X nMaxActUePerCell`
    - `sortedUeList[cIdx][uIdx]` = active UE index of rank uIdx
    - `0xFFFF` = invalid
  - **Lines 765-772**: `nSCID` - DMRS sequence initialization parameter
    - Array size: `nActiveUe`
    - Range: 0 to 1
    - `0xFF` (255) = invalid

**Lines 775-781**: `ollaParam` structure - Outer-loop link adaptation
- **Line 777**: `delta_ini` - Initial OLLA delta
- **Line 778**: `delta` - Current OLLA delta
- **Line 779**: `delta_up` - Delta increment for CRC failure
- **Line 780**: `delta_down` - Delta decrement for CRC pass

**Lines 783-806**: `MAC_SCH_CONFIG_REQUEST` structure - Aerial scheduler static config
Static scheduler configuration parameters passed from L2 stack to cuMAC-CP at initialization.

- **Line 785**: `harqEnabledInd` - HARQ enabled indicator
- **Line 786**: `mcsSelCqi` - MCS selection based on CQI or SINR
- **Line 787**: `nMaxCell` - Maximum number of cells in cell group
- **Line 788**: `nMaxActUePerCell` - Maximum active UEs per cell
- **Line 789**: `nMaxSchUePerCell` - Maximum scheduled UEs per TTI per cell
- **Line 790**: `nMaxPrg` - Maximum PRGs for allocation per cell
- **Line 791**: `nPrbPerPrg` - Number of PRBs per PRG
- **Line 792**: `nMaxBsAnt` - Maximum BS antenna ports
- **Line 793**: `nMaxUeAnt` - Maximum UE antenna ports
- **Line 794**: `scSpacing` - Subcarrier spacing (15000, 30000, 60000, 120000 Hz)
- **Line 795**: `allocType` - Type-0 or type-1 PRG allocation
- **Line 796**: `precoderType` - Precoder type indicator
- **Line 797**: `receiverType` - Receiver type indicator
- **Line 798**: `colMajChanAccess` - Column-major or row-major channel storage
- **Line 799**: `betaCoeff` - Cell-edge UE performance adjustment coefficient
- **Line 800**: `sinValThr` - Singular value threshold for layer selection
- **Line 801**: `corrThr` - Channel correlation threshold for layer selection
- **Line 802**: `mcsSelSinrCapThr` - SINR capping threshold for MCS
- **Line 803**: `mcsSelLutType` - MCS selection LUT type
- **Line 804**: `prioWeightStep` - Priority weight increment step
- **Line 805**: `blerTargetActUe` - BLER targets for all active UEs

**Lines 808-837**: `MAC_SCH_TTI_REQUEST` structure - Per-TTI request from L2
Parameters and data passed from L2 stack to cuMAC per TTI.

- **Line 809**: `cellID` - Cell identifier
- **Line 810**: `ULDLSch` - UL/DL scheduling indication (0: UL, 1: DL)
- **Line 811**: `nActiveUe` - Total active UEs in cell
- **Line 812**: `nSrsUe` - UEs with refreshed SRS channels
- **Line 813**: `nPrbGrp` - PRGs available for current TTI
- **Line 814**: `nBsAnt` - BS antenna ports
- **Line 815**: `nUeAnt` - UE antenna ports
- **Line 816**: `sigmaSqrd` - Noise variance (default 1.0)
- **Lines 819-836**: Data buffer pointers
  - **Line 819**: `CRNTI` - C-RNTIs of all active UEs
  - **Line 820**: `srsCRNTI` - C-RNTIs of UEs with SRS
  - **Line 821**: `prgMsk` - PRG availability bitmap
  - **Line 822**: `postEqSinr` - Per-PRG per-layer post-equalizer SINRs
  - **Line 823**: `wbSinr` - Wideband per-layer SINRs
  - **Line 824**: `estH_fr` - FP32 subband SRS channel estimates
  - **Line 825**: `estH_fr_half` - FP16 subband SRS channel estimates
  - **Line 826**: `prdMat` - Precoder/beamforming weights
  - **Line 827**: `detMat` - Detector/beamforming weights
  - **Line 828**: `sinVal` - Per-UE, per-PRG, per-layer singular values
  - **Line 829**: `avgRatesActUe` - Long-term average data rates
  - **Line 830**: `prioWeightActUe` - Priority weights
  - **Line 831**: `tbErrLastActUe` - TB decoding error indicators
  - **Line 832**: `newDataActUe` - Initial TX/retransmission indicators
  - **Line 833**: `allocSolLastTxActUe` - Last PRG allocation
  - **Line 834**: `mcsSelSolLastTxActUe` - Last MCS selection
  - **Line 835**: `layerSelSolLastTxActUe` - Last layer selection
  - **Line 836**: `cqiActUe` - CQI values

**Lines 839-844**: `MAC_SCH_TTI_RESPONSE` structure - Per-TTI response to L2
Scheduling decisions returned from cuMAC to L2 stack per TTI.

- **Line 840**: `setSchdUePerCellTTI` - Set of selected UE IDs
- **Line 841**: `allocSol` - PRB group allocation solution
- **Line 842**: `mcsSelSol` - MCS selection solution
- **Line 843**: `layerSelSol` - Layer selection solution

**Lines 846-892**: `cumacSchedulerParam` structure - H5 test vector parameters
Parameters for loading/saving cuMAC test vectors in HDF5 format.

- **Line 848**: `nUe` - Number of selected UEs
- **Line 849**: `nCell` - Number of coordinated cells
- **Line 850**: `totNumCell` - Total cells in network
- **Line 851**: `nPrbGrp` - Number of PRB groups
- **Line 852**: `nBsAnt` - BS antenna ports
- **Line 853**: `nUeAnt` - UE antenna ports (must be <= nBsAnt)
- **Line 854**: `W` - Frequency bandwidth
- **Line 855**: `sigmaSqrd` - Noise variance (SNR <= 111 dB if normalized)
- **Line 856**: `maxNumUePerCell` - Max selected UEs per cell per TTI
- **Line 857**: `nMaxSchdUePerRnd` - Max UEs per cell per scheduling round
- **Line 858**: `betaCoeff` - Cell edge performance coefficient
- **Line 859**: `nActiveUe` - Active UEs for all coordinated cells
- **Line 860**: `numUeSchdPerCellTTI` - UEs scheduled per TTI per cell
- **Line 861**: `precodingScheme` - Precoding scheme
- **Line 862**: `receiverScheme` - Receiver scheme
- **Line 863**: `allocType` - Allocation type
- **Line 864**: `columnMajor` - Column-major flag
- **Line 865**: `sinValThr` - Singular value threshold
- **Line 866**: `numUeForGrpPerCell` - UEs for grouping per cell
- **Line 867**: `chanCorrThr` - Channel correlation threshold
- **Line 868**: `muCoeff` - MU-MIMO coefficient
- **Line 869**: `srsSnrThr` - SRS SNR threshold
- **Line 870**: `nMaxActUePerCell` - Max active UEs per cell
- **Line 871**: `zfCoeff` - Zero-forcing coefficient
- **Lines 872-881**: Max UE/layer parameters for MU-MIMO
- **Line 882**: `mcsSelSinrCapThr` - MCS SINR cap threshold
- **Line 883**: `muGrpSrsSnrMaxGap` - MU group SRS SNR max gap
- **Line 884**: `muGrpSrsSnrSplitThr` - MU group SRS SNR split threshold
- **Line 885**: `bfPowAllocScheme` - Beamforming power allocation
- **Line 886**: `muGrpUpdate` - MU grouping update trigger
- **Line 887**: `mcsSelLutType` - MCS selection LUT type
- **Line 888**: `semiStatFreqAlloc` - Semi-static frequency allocation
- **Line 889**: `harqEnabledInd` - HARQ enabled indicator
- **Line 890**: `mcsSelCqi` - MCS selection CQI flag
- **Line 891**: `dlSchInd` - DL scheduling indicator

**Line 893**: End of cumac namespace

---

### `/home/user/aerial-cuda-accelerated-ran/cuMAC/src/cumac.h`
**Lines**: 219
**Purpose**: Main cuMAC header file that includes all necessary dependencies, defines MCS lookup tables, error handling macros, and includes all scheduler module headers. This is the comprehensive header for building cuMAC-based applications.

#### Line-by-Line Documentation:

**Lines 1-16**: Apache 2.0 license header
- Standard NVIDIA copyright and license information

**Line 18**: `#pragma once`
- Include guard preventing multiple inclusion

**Line 20**: `#define _USE_MATH_DEFINES`
- Enables mathematical constants like M_PI from <cmath>

**Lines 22-74**: Standard library and CUDA includes
- **Line 22**: `<deque>` - Double-ended queue container
- **Line 23**: `"NvInfer.h"` - NVIDIA TensorRT inference engine API
- **Line 24**: `"NvOnnxParser.h"` - ONNX model parser for TensorRT
- **Lines 25-27**: NV utility headers (nv_utils, nv_ipc, nv_ipc_utils)
- **Line 28**: `"nv_lockfree.hpp"` - Lock-free data structures
- **Lines 29-40**: Standard C headers (stdio, stdlib, stdint, pthread, errno, etc.)
- **Lines 41-64**: C++ standard library (iostream, fstream, random, memory, string, complex, cmath, filesystem, queue, array, thread, algorithm, cassert, vector, chrono)
- **Lines 53-54**: System headers (sys/queue.h, sys/epoll.h)
- **Line 55**: `<semaphore.h>` - POSIX semaphores
- **Line 66**: `<cusolverDn.h>` - CUDA dense linear algebra solver
- **Line 67**: `"H5Cpp.h"` - HDF5 C++ API for test vector I/O
- **Lines 68-74**: CUDA headers (cuda_fp16, cuda_bf16, cuda, cuda_runtime, curand_kernel, cuComplex, cooperative_groups)

**Lines 76-77**: Namespace declaration
- Opens cumac namespace

**Lines 78-82**: `cumacSimParam` structure - Simulation parameters
- **Line 79**: Internal performance simulation data structure
- **Line 81**: `totNumCell` - Total number of cells in network (including coordinated cells)

**Lines 84-87**: MCS lookup tables
- **Line 85**: `L1T1B024[28]` - MCS SINR thresholds for lookup table 1, BLER target 0.24
  - Values range from -4.57 dB (MCS 0) to 25.99 dB (MCS 27)
- **Line 86**: `L1T1B050PRGS01_GTC25[28]` - MCS SINR thresholds for lookup table 2
  - BLER target 0.50, PRG size 01, GTC25 configuration
  - Values range from -4.3 dB to 26.08 dB
- **Line 87**: `minSinrCqi[15]` - Minimum SINR thresholds for CQI levels 1-15
  - Range: -5.7456 dB (CQI 1) to 26.2837 dB (CQI 15)

**Line 89**: `mcsTableRowSizes[28]`
- Number of BLER curve points for each MCS level
- Used to index into the BLER vs SNR tables below

**Lines 91-118**: SNR thresholds for each MCS level
- **Lines 91-118**: Arrays `snrMcs0` through `snrMcs27`
- Each array contains SNR values in dB for BLER curve of that MCS
- Arrays are in descending order (best to worst SNR)
- Used for link adaptation and MCS selection
- Example: `snrMcs0[]` has 12 points from -3 dB to -5.75 dB

**Lines 120-147**: BLER values for each MCS level
- **Lines 120-147**: Arrays `blerMcs0` through `blerMcs27`
- Corresponding BLER values for each SNR in snrMcs arrays
- Values range from 0 (no errors) to 1 (100% error rate)
- Used with SNR arrays for link adaptation
- Example: `blerMcs0[]` BLER ranges from 0.00848 to 0.9898

**Lines 149-150**: MCS table parameters
- **Line 149**: `mcsTable_codeRate[]` - Code rate * 1024 for each MCS (0-27)
  - Example: MCS 0 = 120 (code rate ~0.117), MCS 27 = 948 (code rate ~0.926)
- **Line 150**: Values represent (code rate * 1024) for integer storage

**Line 152**: `mcsTable_qamOrder[]`
- Modulation order for each MCS level
- Values: 2 (QPSK), 4 (16-QAM), 6 (64-QAM), 8 (256-QAM)
- MCS 0-4: QPSK, MCS 5-10: 16-QAM, MCS 11-19: 64-QAM, MCS 20-27: 256-QAM

**Lines 154-156**: Transport Block Size (TBS) table
- **Line 154**: `TBS_table[]` - TBS values in bits per allocation
- **Line 156**: `TBS_table_size = 93` - Number of entries in TBS table
- Used to determine transport block size based on MCS and RB allocation

**Lines 158-161**: Status enumeration
- **Line 158**: `typedef enum` for API return status
- **Line 159**: `STATUS_SUCCESS = 0` - API call successful
- **Line 160**: `STATUS_ERROR = 1` - API call failed

**Lines 163-171**: `CUDA_CHECK_ERR` macro - CUDA error checking
- **Line 163**: Macro definition for checking cudaError_t return values
- **Line 165**: `cudaError_t err = call` - Execute CUDA API call
- **Line 166**: Check if err != cudaSuccess
- **Lines 167-168**: Print error message with file, line, and error string
- **Line 169**: Exit with failure if error occurred
- Essential for debugging CUDA API calls

**Lines 173-185**: `CUDA_CHECK_RES` macro - CUDA driver result checking
- **Line 173**: Macro for checking CUresult return values
- **Line 175**: `CUresult runStatus = call` - Execute CUDA driver call
- **Line 176**: Check if runStatus != CUDA_SUCCESS
- **Lines 177-180**: Get error name and message strings
- **Lines 181-182**: Print formatted error with file and line
- **Line 183**: Exit with failure
- Used for CUDA driver API calls vs runtime API

**Lines 187-191**: `launchCfg_t` structure - Kernel launch configuration
- **Line 188**: Type definition for launch configuration
- **Line 189**: `CUDA_KERNEL_NODE_PARAMS kernelNodeParamsDriver` - Driver-level kernel params
- **Line 190**: `void* kernelArgs[2]` - Array of kernel argument pointers
- Used for configuring CUDA kernel launches

**Line 192**: End of cumac namespace

**Lines 193-219**: Include all cuMAC module headers
- **Line 193**: `"cumac_pfm_sort.h"` - Proportional fair metric sorting
- **Line 194**: `"cpuMatAlg/cpuMatAlg.h"` - CPU matrix algorithms
- **Lines 195-211**: 4T4R module headers
  - **Lines 195-196**: Cell association (CUDA and CPU)
  - **Lines 197-198**: MCS selection LUT (CUDA and CPU)
  - **Lines 199-200**: Multi-cell scheduler (CUDA and CPU)
  - **Lines 201-202**: Round-robin scheduler (CUDA and CPU)
  - **Lines 203-204**: Single-cell scheduler (CUDA and CPU)
  - **Line 205**: SVD precoding
  - **Lines 206-211**: UE selection and layer selection modules
- **Lines 212-215**: 64T64R module headers
  - **Line 212**: MU-MIMO UE sorting
  - **Line 213**: MU-MIMO UE grouping
  - **Line 214**: Multi-cell beamforming
  - **Line 215**: MU-MIMO scheduler base (CPU)
- **Lines 216-218**: Utility module headers
  - **Line 216**: PFM sorting
  - **Line 217**: Multi-cell SRS scheduler
  - **Line 218**: Multi-cell SINR calculation
- **Line 219**: `"cumacSubcontext.h"` - Subcontext management

---

### `/home/user/aerial-cuda-accelerated-ran/cuMAC/src/cumacSubcontext.h`
**Lines**: 170
**Purpose**: Header file defining the cumacSubcontext class, which manages a cuMAC scheduler instance including initialization, setup, and execution of scheduler modules (UE selection, PRG allocation, layer selection, MCS selection) for both CPU and GPU implementations.

#### Line-by-Line Documentation:

**Lines 1-16**: Apache 2.0 license header
- Standard NVIDIA copyright and licensing information

**Line 18**: `#pragma once`
- Include guard to prevent multiple inclusion

**Lines 20-23**: Header includes
- **Line 20**: `"api.h"` - Core cuMAC API structures and constants
- **Line 21**: `"cumac.h"` - Main cuMAC header with all dependencies
- **Line 22**: `"h5TvCreate.h"` - HDF5 test vector creation utilities
- **Line 23**: `"h5TvLoad.h"` - HDF5 test vector loading utilities

**Lines 25-26**: Namespace declaration
- Opens cumac namespace

**Lines 28-170**: `cumacSubcontext` class definition

**Lines 30-54**: Constructor documentation
- **Lines 31-39**: Constructor parameters
  - `tvFilename` - HDF5 test vector filename
  - `in_GPU` - 0: CPU scheduler, 1: GPU scheduler
  - `in_halfPrecision` - 0: FP32, 1: FP16 (half-precision)
  - `in_layerRi` - 0: SRS-based layer selection, 1: RI-based
  - `in_aodtInd` - 0: normal mode, 1: AODT (Aerial ODT) testing mode
  - `in_heteroUeSel` - 0: homogeneous, 1: heterogeneous UE selection across cells
  - `in_schAlg` - Scheduling algorithm: 0=round-robin, 1=multi-cell PF, 2=single-cell PF
  - `in_modulesCalled` - Array indicating which modules to call
  - `strm` - CUDA stream for GPU operations
- **Lines 47-53**: Module indication array format
  - Array size fixed to 4
  - Entry 0: UE selection (0=not called, 1=called)
  - Entry 1: PRG allocation
  - Entry 2: Layer selection
  - Entry 3: MCS selection
  - Example: "1111" calls all modules
- **Line 54**: Requires external synchronization

**Lines 56-57**: Destructor
- **Line 57**: ~cumacSubcontext() - Cleans up all allocated resources

**Lines 59-64**: setup() method
- **Lines 60-64**: Method parameters
  - `tvFilename` - HDF5 test vector filename
  - `lightWeight` - 0: heavy (SRS-based), 1: light (SINR compute), 2: light (SINR load)
  - `percSmNumThrdBlk` - Percentage of SMs for thread blocks in lightweight kernels
  - `strm` - CUDA stream
- **Line 64**: Requires external synchronization

**Lines 66**: run() method
- Executes scheduler modules
- Requires external synchronization

**Line 68**: debugLog() method
- Prints debug information

**Lines 70-85**: Public member variables - Scheduler module handlers
**GPU handlers (Lines 71-78)**:
- **Line 71**: `mcUeSelGpu` - Multi-cell UE selection (GPU)
- **Line 72**: `mcRRUeSelGpu` - Multi-cell round-robin UE selection (GPU)
- **Line 73**: `mcSchGpu` - Multi-cell scheduler (GPU)
- **Line 74**: `mcRRSchGpu` - Multi-cell round-robin scheduler (GPU)
- **Line 75**: `mcMcsSelGpu` - MCS selection LUT (GPU)
- **Line 76**: `mcLayerSelGpu` - Multi-cell layer selection (GPU)
- **Line 77**: `mcMuUeSortGpu` - MU-MIMO UE sorting (GPU)
- **Line 78**: `mcMuUeGrpGpu` - MU-MIMO UE grouping (GPU)

**CPU handlers (Lines 80-85)**:
- **Line 80**: `mcUeSelCpu` - Multi-cell UE selection (CPU)
- **Line 81**: `rrUeSelCpu` - Round-robin UE selection (CPU)
- **Line 82**: `mcSchCpu` - Multi-cell scheduler (CPU)
- **Line 83**: `rrSchCpu` - Round-robin scheduler (CPU)
- **Line 84**: `mcMcsSelCpu` - MCS selection LUT (CPU)
- **Line 85**: `mcLayerSelCpu` - Multi-cell layer selection (CPU)

**Lines 87-97**: API structure pointers
**GPU API structures (Lines 88-90)**:
- **Line 88**: `cellGrpUeStatusGpu` - UE status for GPU
- **Line 89**: `schdSolGpu` - Scheduling solution for GPU
- **Line 90**: `cellGrpPrmsGpu` - Cell group parameters for GPU

**CPU API structures (Lines 92-94)**:
- **Line 92**: `cellGrpUeStatusCpu` - UE status for CPU
- **Line 93**: `schdSolCpu` - Scheduling solution for CPU
- **Line 94**: `cellGrpPrmsCpu` - Cell group parameters for CPU

**Simulation parameters (Lines 96-97)**:
- **Line 97**: `simParam` - cuMAC simulation parameter structure

**Lines 99-169**: Private members

**Lines 100-101**: Test vector data
- **Line 101**: `data` - cumacSchedulerParam structure loaded from HDF5

**Lines 103-122**: Configuration flags
- **Line 104**: `GPU` - 0: CPU scheduler, 1: GPU scheduler
- **Line 107**: `halfPrecision` - 0: FP32, 1: FP16
- **Line 109**: `schAlg` - Scheduling algorithm selection
- **Line 113**: `columnMajor` - 0: row major, 1: column major channel access
- **Line 116**: `layerRi` - RI-based layer selection flag
- **Line 119**: `heteroUeSelCells` - Heterogeneous UE selection flag
- **Line 122**: `aodtInd` - Aerial Sim indicator

**Lines 124-126**: Module indication
- **Line 125**: `modulesCalled` - Vector indicating which modules to call
- **Line 126**: `numSchedulerModules = 4` - Fixed number of scheduler modules

**Lines 128-130**: Buffer pointers
- **Line 129**: `prgMsk` - PRG mask (2D array pointer)
- **Line 130**: `srsEstChan` - SRS channel estimates (2D array pointer)

**Lines 132-168**: Buffer size variables
All uint32_t members storing sizes in bytes for various buffers:
- **Line 133**: `perCellPrgMskSize` - Per-cell PRG mask size
- **Line 134**: `ndActSize` - New data active UE size
- **Line 135**: `allocLTSize` - Allocation last TX size
- **Line 136**: `mcsSelLTSize` - MCS selection last TX size
- **Line 137**: `layerSelLTSize` - Layer selection last TX size
- **Line 138**: `tbeSize` - TB error size (selected UEs)
- **Line 139**: `tbeActUeSize` - TB error active UE size
- **Line 140**: `setSchdUeSize` - Set of scheduled UEs size
- **Line 141**: `sinrSize` - SINR array size
- **Line 142**: `wbSinrSize` - Wideband SINR size
- **Line 143**: `cidSize` - Cell ID array size
- **Line 144**: `assocSize` - Cell association size (selected UEs)
- **Line 145**: `assocActUeSize` - Cell association active UE size
- **Line 146**: `mcsSelSolSize` - MCS selection solution size
- **Line 147**: `layerSize` - Layer selection solution size
- **Line 148**: `arSize` - Average rates size (selected UEs)
- **Line 149**: `arActUeSize` - Average rates active UE size
- **Line 150**: `sinValSize` - Singular values size
- **Line 151**: `prgMskSize` - PRG mask pointer array size
- **Line 152**: `ueMapSize` - UE mapping size
- **Line 153**: `hfrSize` - Channel estimates pointer array size
- **Line 154**: `perCellHfrLen` - Per-cell channel array length (elements)
- **Line 155**: `perCellHfrSize` - Per-cell channel array size (bytes)
- **Line 156**: `prdSize` - Precoder matrix size
- **Line 157**: `detSize` - Detector matrix size
- **Line 158**: `prdLen` - Precoder matrix length (elements)
- **Line 159**: `detLen` - Detector matrix length (elements)
- **Line 160**: `hSize` - Channel buffer size (bytes)
- **Line 161**: `hLen` - Channel buffer length (elements)
- **Line 162**: `hHalfSize` - Half-precision channel buffer size
- **Line 163**: `gpuAllocSolSize` - GPU allocation solution size
- **Line 164**: `pfMetricSize` - Proportional fair metric array size
- **Line 165**: `pfIdSize` - Proportional fair ID array size
- **Line 166**: `prioWeightActUeSize` - Priority weight active UE size
- **Line 167**: `numUeSchdArrSize` - Number of UEs scheduled array size
- **Line 168**: `blerTargetActUeSize` - BLER target active UE size

**Line 170**: End of cumacSubcontext class and cumac namespace

---

### `/home/user/aerial-cuda-accelerated-ran/cuMAC/src/cumacSubcontext.cpp`
**Lines**: 710
**Purpose**: Implementation file for cumacSubcontext class. Manages initialization, memory allocation, module instantiation, and execution flow for cuMAC scheduler. Handles both CPU and GPU scheduler variants, loads test vectors from HDF5 files, and orchestrates the scheduling pipeline.

#### Line-by-Line Documentation:

**Lines 1-16**: Apache 2.0 license header
- Standard NVIDIA copyright and licensing

**Lines 18-20**: Header includes
- **Line 18**: `"cumacSubcontext.h"` - Class declaration
- **Line 19**: `"api.h"` - API structures
- **Line 20**: `"cumac.h"` - Main cuMAC header

**Lines 22-23**: Namespace
- Opens cumac namespace

**Lines 25-430**: cumacSubcontext constructor

**Lines 25-33**: Constructor signature
- **Line 25**: `cumacSubcontext::cumacSubcontext()`
- **Lines 25-33**: Parameters documented in header (tvFilename, in_GPU, in_halfPrecision, in_layerRi, in_aodtInd, in_heteroUeSel, in_schAlg, in_modulesCalled, strm)

**Lines 34-61**: Initial configuration and validation
- **Line 36**: `GPU = in_GPU` - Store GPU/CPU indicator
- **Line 39**: `aodtInd = in_aodtInd` - Store AODT mode
- **Line 42**: `heteroUeSelCells = in_heteroUeSel` - Store hetero UE selection flag
- **Line 45**: `layerRi = in_layerRi` - Store RI-based layer selection flag
- **Line 48**: `halfPrecision = in_halfPrecision` - Store precision mode
- **Line 51**: `schAlg = in_schAlg` - Store scheduling algorithm
- **Lines 53-54**: Copy modulesCalled array into vector
- **Lines 56-60**: Error check for CPU AODT mode (not implemented)

**Lines 63-109**: Module validation and reporting
- **Line 63**: `numberModulesCalled = 0` - Counter for active modules
- **Lines 64-104**: Loop through 4 scheduler modules
  - **Lines 66-89**: Print module names based on algorithm:
    - Module 0: UE selection (round-robin or proportional fair)
    - Module 1: PRG allocation (round-robin or proportional fair)
    - Module 2: Layer selection
    - Module 3: MCS selection
  - **Line 91**: Increment counter if module called
  - **Lines 92-102**: Error handling for invalid module indicators
- **Lines 106-109**: Error if no modules called

**Lines 111-129**: HDF5 test vector loading
- **Line 113**: `H5::H5File file(tvFilename, H5F_ACC_RDONLY)` - Open H5 file read-only
- **Line 116**: `H5::DataSet dataset = file.openDataSet("cumacSchedulerParam")` - Open dataset
- **Line 119**: `H5::CompType compoundType = dataset.getCompType()` - Get compound type
- **Line 122**: `dataset.read(&data, compoundType)` - Read data into structure
- **Lines 125-129**: Create simulation parameter structure and initialize

**Lines 131-164**: Calculate buffer sizes
- **Line 133**: `tbeSize = sizeof(int8_t)*data.nUe` - TB error buffer
- **Line 134**: `tbeActUeSize = sizeof(int8_t)*data.nActiveUe` - TB error active UE
- **Line 135**: `setSchdUeSize = sizeof(uint16_t)*data.nCell*data.numUeSchdPerCellTTI` - Scheduled UE set
- **Line 136**: `sinrSize = sizeof(float)*data.nActiveUe*data.nPrbGrp*data.nUeAnt` - SINR array
- **Line 137**: `wbSinrSize = sizeof(float)*data.nActiveUe*data.nUeAnt` - Wideband SINR
- **Line 138**: `cidSize = sizeof(uint16_t)*data.nCell` - Cell IDs
- **Line 139**: `assocSize = sizeof(uint8_t)*data.nCell*data.nUe` - Cell association (selected)
- **Line 140**: `assocActUeSize = sizeof(uint8_t)*data.nCell*data.nActiveUe` - Cell assoc (active)
- **Line 141**: `mcsSelSolSize = sizeof(int16_t)*data.nUe` - MCS solution
- **Line 142**: `blerTargetActUeSize = sizeof(float)*data.nActiveUe` - BLER targets
- **Line 143**: `layerSize = sizeof(uint8_t)*data.nUe` - Layer solution
- **Line 144**: `arSize = sizeof(float)*data.nUe` - Average rates (selected)
- **Line 145**: `arActUeSize = sizeof(float)*data.nActiveUe` - Average rates (active)
- **Line 146**: `sinValSize = sizeof(float)*data.nUe*data.nPrbGrp*data.nUeAnt` - Singular values
- **Line 147**: `ndActSize = sizeof(int8_t)*data.nActiveUe` - New data indicators
- **Line 148**: `allocLTSize = sizeof(int16_t)*2*data.nUe` - Allocation last TX
- **Line 149**: `mcsSelLTSize = sizeof(int16_t)*data.nUe` - MCS last TX
- **Line 150**: `layerSelLTSize = sizeof(uint8_t)*data.nUe` - Layer last TX
- **Line 151**: `prgMskSize = sizeof(uint8_t*)*data.nCell` - PRG mask pointers
- **Line 152**: `perCellPrgMskSize = sizeof(uint8_t)*data.nPrbGrp` - Per-cell PRG mask
- **Line 153**: `ueMapSize = sizeof(int32_t)*data.nUe` - UE mapping
- **Line 154**: `hfrSize = sizeof(cuComplex*)*data.nCell` - Channel estimate pointers
- **Lines 155-156**: Per-cell channel buffer size calculation
- **Lines 157-162**: Precoder, detector, and channel buffer sizes
- **Line 163**: `prioWeightActUeSize = sizeof(uint16_t)*data.nActiveUe` - Priority weights
- **Line 164**: `numUeSchdArrSize = sizeof(uint8_t)*data.nCell` - Num UEs scheduled array

**Lines 166-182**: Allocation solution size calculation (type-dependent)
- **Lines 166-177**: Type-1 (consecutive) allocation
  - **Line 167**: `gpuAllocSolSize = sizeof(int16_t)*2*data.nUe` - Two indices per UE
  - **Lines 169-174**: Calculate power-of-2 size for PF metric arrays
  - **Lines 176-177**: PF metric and ID array sizes
- **Lines 178-182**: Type-0 (non-consecutive) allocation
  - **Line 179**: `gpuAllocSolSize = sizeof(int16_t)*data.nCell*data.nPrbGrp` - Per-PRG allocation
  - **Lines 180-181**: No PF arrays needed

**Line 184**: Initialize BLER targets to 0.1 (10%)

**Lines 186-267**: GPU scheduler initialization
- **Lines 187-194**: Create API structure unique pointers for GPU
- **Lines 196-211**: Copy parameters from test vector to cellGrpPrmsGpu
- **Lines 213-267**: Allocate GPU device memory using cudaMalloc
  - All allocations checked with CUDA_CHECK_ERR macro
  - Covers all major buffers: cellId, associations, rates, SINR, solutions, HARQ data, channel estimates, precoders, detectors

**Lines 268-340**: CPU scheduler initialization
- **Lines 268-278**: Create API structure unique pointers for CPU (NULL GPU pointers)
- **Lines 280-295**: Copy parameters from test vector to cellGrpPrmsCpu
- **Lines 297-339**: Allocate CPU pinned memory using cudaMallocHost
  - Similar buffer set to GPU but in host memory
  - Uses std::memcpy instead of cudaMemcpy for BLER targets

**Lines 342-429**: Scheduler module instantiation
**UE selection modules (Lines 343-370)**:
- **Lines 344-364**: GPU variant
  - Round-robin: create multiCellRRUeSel object
  - Proportional fair: create multiCellUeSelection object
- **Lines 355-364**: CPU variant
  - Round-robin: create roundRobinUeSelCpu object
  - Proportional fair: create multiCellUeSelectionCpu object

**PRG allocation modules (Lines 372-403)**:
- **Lines 373-397**: GPU variant
  - Round-robin: create multiCellRRScheduler object
  - Proportional fair: create multiCellScheduler object (with AODT support)
- **Lines 387-397**: CPU variant
  - Similar structure for CPU modules

**Layer selection modules (Lines 405-416)**:
- **Lines 406-412**: GPU: create multiCellLayerSel with AODT support
- **Lines 409-412**: CPU: create multiCellLayerSelCpu

**MCS selection modules (Lines 418-429)**:
- **Lines 419-425**: GPU: create mcsSelectionLUT with stream
- **Lines 422-425**: CPU: create mcsSelectionLUTCpu

**Line 430**: End of constructor

**Lines 432-541**: cumacSubcontext destructor

**Lines 434-445**: Delete scheduler module objects
- Deletes all GPU and CPU module pointers if non-null
- Covers UE selection, scheduling, layer selection, MCS selection

**Lines 447-486**: Free GPU memory
- **Lines 447-465**: Free cellGrpPrmsGpu buffers
- **Lines 467-477**: Free cellGrpUeStatusGpu buffers
- **Lines 479-486**: Free schdSolGpu buffers

**Lines 488-500**: Free GPU 2D array buffers
- **Lines 488-493**: Free prgMsk arrays (per-cell then pointer array)
- **Lines 495-500**: Free srsEstChan arrays

**Lines 502-540**: Free CPU memory
- **Lines 502-519**: Free cellGrpPrmsCpu buffers (including nested prgMsk)
- **Lines 521-531**: Free cellGrpUeStatusCpu buffers
- **Lines 533-540**: Free schdSolCpu buffers

**Lines 543-579**: setup() method - Initialize scheduler modules

**Lines 545-563**: GPU scheduler setup
- **Line 546**: Load test vectors with loadFromH5()
- **Lines 549-555**: AODT mode setup
  - Simpler setup without simParam for Aerial Sim format
- **Lines 556-563**: Normal mode setup
  - Pass simParam, columnMajor, halfPrecision, lightWeight, percSmNumThrdBlk

**Lines 564-578**: CPU scheduler setup
- **Line 565**: Load test vectors with loadFromH5_CPU()
- **Lines 567-569**: Error for AODT CPU mode (not implemented)
- **Lines 570-577**: Normal mode setup for all CPU modules

**Lines 581-630**: run() method - Execute scheduler pipeline

**Lines 583-605**: GPU module execution
- **Lines 583-585**: Run mcUeSelGpu (multi-cell UE selection)
- **Lines 587-589**: Run mcRRUeSelGpu (round-robin UE selection)
- **Lines 591-593**: Run mcSchGpu (multi-cell scheduler)
- **Lines 595-597**: Run mcRRSchGpu (round-robin scheduler)
- **Lines 599-601**: Run mcLayerSelGpu (layer selection)
- **Lines 603-605**: Run mcMcsSelGpu (MCS selection)

**Lines 607-629**: CPU module execution
- Parallel structure to GPU execution
- All run() calls without stream parameter (CPU synchronous)

**Lines 632-709**: debugLog() method - Print debug information

**Lines 634-636**: Early return for CPU mode

**Lines 638-654**: Print basic parameters
- nUe, nActiveUe, numUeSchdPerCellTTI, nCell, totNumCell
- nPrbGrp, nBsAnt, nUeAnt, W, sigmaSqrd
- allocType, precodingScheme, receiverScheme, betaCoeff, columnMajor

**Lines 656-666**: Allocate and copy data from GPU to host
- Allocate host buffers for cellId, allocSol, cellAssoc
- Copy from device to host using cudaMemcpy

**Lines 668-704**: Print per-cell scheduling information
- **Lines 668-686**: Type-1 allocation
  - Print associated UEs per cell
  - Print allocation solution (start, end) per UE
- **Lines 687-703**: Type-0 allocation
  - Print associated UEs per cell
  - Print allocation solution per PRG

**Lines 706-708**: Free temporary host buffers

**Line 710**: End of cumacSubcontext implementation and namespace

---

## 4T4R Algorithm Files

