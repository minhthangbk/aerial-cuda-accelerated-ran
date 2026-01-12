/* // line 1
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved. // line 2
 * SPDX-License-Identifier: Apache-2.0 // line 3
 * // line 4
 * Licensed under the Apache License, Version 2.0 (the "License"); // line 5
 * you may not use this file except in compliance with the License. // line 6
 * You may obtain a copy of the License at // line 7
 * // line 8
 * http://www.apache.org/licenses/LICENSE-2.0 // line 9
 * // line 10
 * Unless required by applicable law or agreed to in writing, software // line 11
 * distributed under the License is distributed on an "AS IS" BASIS, // line 12
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. // line 13
 * See the License for the specific language governing permissions and // line 14
 * limitations under the License. // line 15
 */ // line 16
// line 17
#include "cuphy_kernel_util.cuh" // line 18
// line 19
//#define FAST_COMPILE // line 20
//#define DO_NOT_USE_HASH_TABLE // line 21
#define DO_NOT_USE_HASH_TABLE_FOR_IDFT // line 22
// line 23
#include <algorithm> // line 24
#include "cuComplex.h" // line 25
#include "cuda_fp16.h" // line 26
#include <cooperative_groups.h> // line 27
#include "channel_eq.hpp" // line 28
#include "type_convert.hpp" // line 29
#include <cstddef> // line 30
#include <vector> // line 31
#include <type_traits> // line 32
#include "cuphy_context.hpp" // line 33
#include "soft_demapper.cuh" // line 34
#include "nvlog.hpp" // line 35
#include "cuphy.hpp" // line 36
#include "math_utils.cuh" // line 37
#include "channel_eq_types.cuh" // line 38
// line 39
#include <cufftdx.hpp> // line 40
using namespace cooperative_groups; // line 41
// line 42
namespace channel_eq // line 43
{ // line 44
// #define ENABLE_PROFILING // line 45
// #define ENABLE_DEBUG // line 46
// #define ENABLE_DEBUG_SOFT_DEMAP // line 47
// line 48
#define ENABLE_MULTI_SYMBS_PER_THRD_BLK  (2)  // (0) single symbol per slot // line 49
                                              // (1) NUM_SYMBOLS_PER_SLOT per slot // line 50
                                              // (2) automatically select the smallest number of symbols per slot such that cta size is multiple of 32 // line 51
#if(ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1) // line 52
//NUM_SYMBOLS_PER_SLOT can be set to minimum 1 and maximum OFDM_SYMBOLS_PER_SLOT // line 53
#define NUM_SYMBOLS_PER_SLOT (OFDM_SYMBOLS_PER_SLOT) // line 54
#endif // line 55
// line 56
#define LEGACY_LLR_SCALE // line 57
#define EQ_COEF_COMP_H_MIMO_VER (2) // line 58
// Set 0 to use the explicit demapper, 1 to use the texture based demapper, 2 to use the simplified soft demapper // line 59
// note: if EQ_SOFT_DEMAP_USE_TEX is set to 0, i.e. using legacy demapper, it works only for single symbol per slot (ENABLE_MULTI_SYMBS_PER_THRD_BLK = 0) // line 60
#define EQ_SOFT_DEMAP_USE_TEX 2 // line 61
#define MAX_ERROR_PRECISION 10000 // line 62
#define MAX_BIAS_LIMIT 10 // line 63
#undef LOOP_DRMS_EQ // line 64
// line 65
template <typename TStorageIn, // line 66
          typename TCompute, // line 67
          uint32_t N_ROWS_MAT, // line 68
          uint32_t N_COLS_MAT> // line 69
__device__ __forceinline__ void cmplxMatLoad(thread_block const& thisThrdBlk, // line 70
                                             block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_MAT, N_COLS_MAT>& srcMat, // line 71
                                             block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>&     dstMat) // line 72
{ // line 73
    typedef typename complex_from_scalar<TCompute>::type   TComplexCompute; // line 74
// line 75
    for (uint32_t e = thisThrdBlk.thread_rank(); e < N_ROWS_MAT * N_COLS_MAT; e += thisThrdBlk.size()) { // line 76
        const uint32_t iRow = e % N_ROWS_MAT; // line 77
        const uint32_t iCol = e / N_ROWS_MAT; // line 78
        dstMat(iRow, iCol) = type_convert<TComplexCompute>(srcMat(iRow, iCol)); // line 79
    } // line 80
} // line 81
// line 82
// Inplace LU factorization of Matrix A - Iterative version (submatrix updates done one row at a time) // line 83
// Iterative version maybe used if the thread block size is around the length of a row (i.e. N_COLS_MAT) of // line 84
// the augmented matrix // line 85
template <typename TCompute, // line 86
          uint32_t N_ROWS_MAT, // line 87
          uint32_t N_COLS_MAT> // line 88
__device__ __forceinline__ void luFactorizeIter(thread_block const&                                                                  thisThrdBlk, // line 89
                                                block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA) // line 90
{ // line 91
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute; // line 92
// line 93
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 94
// line 95
    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination // line 96
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements // line 97
    // G(k+1:n, k ). At the end of all iterations G is transformed to U // line 98
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M // line 99
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back // line 100
    // substitution // line 101
#pragma unroll // line 102
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k) // line 103
    { // line 104
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly // line 105
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n) // line 106
// line 107
        // Complex multiplication by inverse of real number is cheaper instead of complex division // line 108
        // @todo: add a safety check on Akk to avoid divide by zero // line 109
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k)); // line 110
// line 111
#ifdef ENABLE_DEBUG // line 112
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk); // line 113
#endif // line 114
// line 115
#pragma unroll // line 116
        for(uint32_t i = k + 1; i < N_ROWS_MAT; ++i) // line 117
        { // line 118
            // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers // line 119
            // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of // line 120
            // columns of U // line 121
#ifdef ENABLE_DEBUG // line 122
            printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", i, k, matA(i, k).x, matA(i, k).y); // line 123
#endif // line 124
            // All threads compute multiplier Aik into a register and use it but only one thread stores it back // line 125
            TComplexCompute Aik = matA(i, k) * minus_one_over_Akk; // line 126
// line 127
#ifdef ENABLE_DEBUG // line 128
            printf("After storing multiplier: A[%d][%d] = %f+j%f\n", i, k, Aik.x, Aik.y); // line 129
#endif // line 130
            // Perform Gaussian elimination: // line 131
            // linear combination of row k and row i starting from column element k+1:N_COLS_A // line 132
            if((THREAD_X_IDX > k) && (THREAD_X_IDX < N_COLS_MAT)) // line 133
            { // line 134
                matA(i, THREAD_X_IDX) = cuCma(Aik, matA(k, THREAD_X_IDX), matA(i, THREAD_X_IDX)); // line 135
// line 136
#ifdef ENABLE_DEBUG // line 137
                printf("A[%d][%d] = %f+j%f\n", i, THREAD_X_IDX, matA(i, THREAD_X_IDX).x, matA(i, THREAD_X_IDX).y); // line 138
#endif // line 139
            } // line 140
// line 141
            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it // line 142
            thisThrdBlk.sync(); // line 143
            if(0 == (THREAD_X_IDX)) // line 144
            { // line 145
                matA(i, k) = Aik; // line 146
            } // line 147
        } // line 148
// line 149
        // Wait for the entire submatrix update // line 150
        thisThrdBlk.sync(); // line 151
    } // line 152
} // line 153
// line 154
// Inplace LU factorization of Matrix A - Parallel version (entire sub-matrix update done one in parallel) // line 155
// - Parallel version maybe used (over iterative version) if the thread block size is much larger than the // line 156
// length of a row (i.e. N_COLS_MAT) of the augmented matrix resulting in fewer inactive threads during LU factorization. // line 157
// - This parallel version (luFactorizeParallel_v1) maximizes the number of active threads during the // line 158
// sub-matrix update by recomputing indices for each outerloop iteration and also reduces the number of inner // line 159
// loop iterations needed to update the submatrix. The index recomputation cost is paid once per outer loop // line 160
// iteration. // line 161
template <typename TCompute, // line 162
          uint32_t N_ROWS_MAT, // line 163
          uint32_t N_COLS_MAT> // line 164
__device__ __forceinline__ void luFactorizeParallel_v1(thread_block const&                                                                  thisThrdBlk, // line 165
                                                       block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA) // line 166
{ // line 167
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute; // line 168
// line 169
    const uint32_t N_THREADS_X  = blockDim.x; // line 170
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 171
// line 172
    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination // line 173
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements // line 174
    // G(k+1:n, k ). At the end of all iterations G is transformed to U // line 175
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M // line 176
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back // line 177
    // substitution // line 178
#pragma unroll // line 179
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k) // line 180
    { // line 181
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly // line 182
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n) // line 183
// line 184
        // Complex multiplication by inverse of real number is cheaper instead of complex division // line 185
        // @todo: add a safety check on Akk to avoid divide by zero // line 186
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k)); // line 187
// line 188
#ifdef ENABLE_DEBUG // line 189
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk); // line 190
#endif // line 191
// line 192
        // The entire sub-matrix can be updated in parallel (i.e. in addition to columns, the rows are also updated in parallel) // line 193
        // to extent permitted by parallelism (i.e. thread count) available in the thread block // line 194
        uint32_t subMatStartRowOffset = (k + 1); // line 195
        uint32_t subMatStartColOffset = (k + 1); // line 196
        uint32_t nRowsSubMat          = N_ROWS_MAT - subMatStartRowOffset; // line 197
        uint32_t nColsSubMat          = N_COLS_MAT - subMatStartColOffset; // line 198
        uint32_t subMatColIdx         = THREAD_X_IDX % nColsSubMat; // line 199
        uint32_t matColIdx            = subMatStartColOffset + subMatColIdx; // process columns > k, note: matrix is in column major layout // line 200
// line 201
        // Ensure whole rows are updated at a time // line 202
        // Assumes N_THREADS_X >= nColsSubMat // line 203
        uint32_t nRowsSubMatPerIter = N_THREADS_X / nColsSubMat; // line 204
        bool     thrdEnable         = (THREAD_X_IDX < (nRowsSubMatPerIter * nColsSubMat)); // Disable threads which don't update full rows // line 205
        uint32_t nIterToProcSubMat  = div_round_up(nRowsSubMat, nRowsSubMatPerIter); // line 206
        for(uint32_t i = 0; i < nIterToProcSubMat; ++i) // line 207
        { // line 208
            uint32_t subMatRowIdx = (i * nRowsSubMatPerIter) + (THREAD_X_IDX / nColsSubMat); // line 209
            uint32_t matRowIdx    = subMatStartRowOffset + subMatRowIdx; // process rows > k // line 210
// line 211
            TComplexCompute Aik = cuGet<TComplexCompute>(0); // line 212
            if(thrdEnable && (matRowIdx < N_ROWS_MAT)) // line 213
            { // line 214
                // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers // line 215
                // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of // line 216
                // columns of U // line 217
// line 218
#ifdef ENABLE_DEBUG // line 219
                printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, matA(matRowIdx, k).x, matA(matRowIdx, k).y); // line 220
#endif // line 221
                // All threads compute multiplier Aik into a register and use it but only one thread stores it back // line 222
                Aik = matA(matRowIdx, k) * minus_one_over_Akk; // line 223
// line 224
#ifdef ENABLE_DEBUG // line 225
                printf("After storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, Aik.x, Aik.y); // line 226
#endif // line 227
                // Perform Gaussian elimination: // line 228
                // linear combination of row k and row i starting from column element k+1:N_COLS_A // line 229
                // if((THREAD_X_IDX > k) && (THREAD_X_IDX < N_COLS_MAT)) // line 230
                if(matColIdx < N_COLS_MAT) // line 231
                { // line 232
                    matA(matRowIdx, matColIdx) = cuCma(Aik, matA(k, matColIdx), matA(matRowIdx, matColIdx)); // line 233
// line 234
#ifdef ENABLE_DEBUG // line 235
                    printf("A[%d][%d] = %f+j%f\n", matRowIdx, matColIdx, matA(matRowIdx, matColIdx).x, matA(matRowIdx, matColIdx).y); // line 236
#endif // line 237
                } // line 238
            } // line 239
// line 240
            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it // line 241
            thisThrdBlk.sync(); // line 242
            if(thrdEnable && (matRowIdx < N_ROWS_MAT) && (subMatStartColOffset == matColIdx)) // line 243
            { // line 244
                matA(matRowIdx, k) = Aik; // line 245
            } // line 246
        } // line 247
// line 248
        // Wait for the entire submatrix update // line 249
        thisThrdBlk.sync(); // line 250
    } // line 251
} // line 252
// line 253
// Inplace LU factorization of Matrix - Parallel version (entire sub-matrix update done one in parallel) // line 254
// - Parallel version maybe used (over iterative version) if the thread block size is much larger than the // line 255
// length of a row (i.e. N_COLS_MAT) of the augmented matrix resulting in fewer inactive threads during LU factorization. // line 256
// - This parallel version computes indices used in sub-matrix update once before the outerloop eliminating // line 257
// per outer loop index recomputation cost. Consequently (unlike luFactorizeParallel_v1) the smaller sub-matrix // line 258
// updates do not utilize all the availalbe threads (inactive thread count increases with smaller sub-matrices) // line 259
// while the number of inner loop iterations does not decrease with decrease in sub-matrix dimension. // line 260
template <typename TCompute, // line 261
          uint32_t N_ROWS_MAT, // line 262
          uint32_t N_COLS_MAT> // line 263
__device__ __forceinline__ void luFactorizeParallel_v2(thread_block const&                                                                  thisThrdBlk, // line 264
                                                       block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA) // line 265
{ // line 266
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute; // line 267
// line 268
    const uint32_t N_THREADS_X  = blockDim.x; // line 269
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 270
// line 271
    // Ensure whole rows are updated at a time // line 272
    // Assumes N_THREADS_X >= nColsSubMat // line 273
    uint32_t nRowsMatPerIter = N_THREADS_X / N_COLS_MAT; // line 274
    bool     thrdEnableMain  = (THREAD_X_IDX < (nRowsMatPerIter * N_COLS_MAT)); // Disable threads which don't update full rows // line 275
    uint32_t nIterToProcMat  = div_round_up(N_ROWS_MAT, nRowsMatPerIter); // line 276
    uint32_t matColIdx       = THREAD_X_IDX % N_COLS_MAT; // line 277
    uint32_t matRowOffset    = THREAD_X_IDX / N_COLS_MAT; // line 278
// line 279
    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination // line 280
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements // line 281
    // G(k+1:n, k ). At the end of all iterations G is transformed to U // line 282
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M // line 283
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back // line 284
    // substitution // line 285
#pragma unroll // line 286
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k) // line 287
    { // line 288
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly // line 289
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n) // line 290
// line 291
        // Complex multiplication by inverse of real number is cheaper instead of complex division // line 292
        // @todo: add a safety check on Akk to avoid divide by zero // line 293
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k)); // line 294
// line 295
#ifdef ENABLE_DEBUG // line 296
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk); // line 297
#endif // line 298
// line 299
        // The entire sub-matrix can be updated in parallel (i.e. in addition to columns, the rows are also updated in parallel) // line 300
        // to extent permitted by parallelism (i.e. thread count) available in the thread block // line 301
        for(uint32_t i = 0; i < nIterToProcMat; ++i) // line 302
        { // line 303
            uint32_t matRowIdx = (i * nRowsMatPerIter) + matRowOffset; // line 304
            // process rows > k and process columns > k // line 305
            bool thrdEnable = thrdEnableMain && ((matRowIdx > k) && (matRowIdx < N_ROWS_MAT) && // line 306
                                                 (matColIdx > k)); // line 307
// line 308
            TComplexCompute Aik = cuGet<TComplexCompute>(0); // line 309
            if(thrdEnable) // line 310
            { // line 311
                // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers // line 312
                // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of // line 313
                // columns of U // line 314
// line 315
#ifdef ENABLE_DEBUG // line 316
                printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, matA(matRowIdx, k).x, matA(matRowIdx, k).y); // line 317
#endif // line 318
                // All threads compute multiplier Aik into a register and use it but only one thread stores it back // line 319
                Aik = matA(matRowIdx, k) * minus_one_over_Akk; // line 320
// line 321
#ifdef ENABLE_DEBUG // line 322
                printf("After storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, Aik.x, Aik.y); // line 323
#endif // line 324
                // Perform Gaussian elimination: // line 325
                // linear combination of row k and row i starting from column element k+1:N_COLS_A // line 326
                matA(matRowIdx, matColIdx) = cuCma(Aik, matA(k, matColIdx), matA(matRowIdx, matColIdx)); // line 327
// line 328
#ifdef ENABLE_DEBUG // line 329
                printf("A[%d][%d] = %f+j%f\n", matRowIdx, matColIdx, matA(matRowIdx, matColIdx).x, matA(matRowIdx, matColIdx).y); // line 330
#endif // line 331
            } // line 332
// line 333
            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it // line 334
            thisThrdBlk.sync(); // line 335
            if(thrdEnable && ((k + 1) == matColIdx)) // line 336
            { // line 337
                matA(matRowIdx, k) = Aik; // line 338
            } // line 339
        } // line 340
// line 341
        // Wait for the entire submatrix update // line 342
        thisThrdBlk.sync(); // line 343
    } // line 344
} // line 345
// line 346
template <typename TCompute, // line 347
          int32_t N_ROWS_U, // line 348
          int32_t N_COLS_U, // line 349
          int32_t N_ROWS_A, // line 350
          int32_t N_COLS_A> // line 351
__device__ __forceinline__ void backSub(thread_block const&                                                              thisThrdBlk, // line 352
                                        uint32_t                                                                         startCol, // line 353
                                        block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_U + 1, N_COLS_U>& matU, // line 354
                                        block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_A + 1, N_COLS_A>& matA) // line 355
{ // line 356
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute; // line 357
// line 358
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 359
// line 360
    // Perform back substitution on last row first // line 361
    TCompute one_over_Uii = cuGet<TCompute>(1) / cuReal(matU(N_ROWS_U - 1, N_ROWS_U - 1)); // line 362
    if((THREAD_X_IDX >= startCol) && (THREAD_X_IDX < N_COLS_A)) // line 363
    { // line 364
        matA(N_ROWS_U - 1, THREAD_X_IDX) *= one_over_Uii; // line 365
    } // line 366
// line 367
    // Now perform back substitution beginning from the row above last row and working upwards upto the first // line 368
    // row. Each thread solves for one column of the result (which are the columns of Ree and C) // line 369
#pragma unroll // line 370
    for(int32_t i = N_ROWS_U - 2; i >= 0; --i) // line 371
    { // line 372
        one_over_Uii = cuGet<TCompute>(1) / cuReal(matU(i, i)); // line 373
// line 374
        if((THREAD_X_IDX >= startCol) && (THREAD_X_IDX < N_COLS_A)) // line 375
        { // line 376
            TComplexCompute sum = cuGet<TComplexCompute>(0); // line 377
// line 378
#pragma unroll // line 379
            for(int32_t j = i + 1; j < N_ROWS_A; ++j) // line 380
            { // line 381
                sum = cuCma(matA(j, THREAD_X_IDX), matU(i, j), sum); // line 382
            } // line 383
            matA(i, THREAD_X_IDX) = (matA(i, THREAD_X_IDX) - sum) * one_over_Uii; // line 384
        } // line 385
    } // line 386
// line 387
    thisThrdBlk.sync(); // line 388
} // line 389
// line 390
static constexpr uint32_t MAX_BITS_QAM = CUPHY_QAM_256; // line 391
// static constexpr uint32_t N_MAX_QAM_LLR   = MAX_BITS_QAM; // line 392
static constexpr uint32_t MAX_BITS_PAM = (MAX_BITS_QAM / 2); // line 393
// static constexpr uint32_t N_MAX_PAM_LLR   = (MAX_BITS_PAM/2); // line 394
// line 395
#if !EQ_SOFT_DEMAP_USE_TEX // line 396
static constexpr uint32_t N_PAM_PER_QAM = (MAX_BITS_QAM / MAX_BITS_PAM); // line 397
// line 398
__constant__ uint8_t LUT_PAM_OFFSET[] = {0, 1, 3, 6}; // line 399
__constant__ float   LUT_SYMB_DIST_KPAM[] = // line 400
    { // line 401
        // PAM  OFFSET // line 402
        0.707106781186548f, //  1     0 // line 403
// line 404
        0.632455532033676f, //  2     1 // line 405
        0.316227766016838f, // line 406
// line 407
        0.617213399848368f, //  3     3 // line 408
        0.308606699924184f, // line 409
        0.154303349962092f, // line 410
// line 411
        0.613571991077897f, //  4     6 // line 412
        0.306785995538948f, // line 413
        0.153392997769474f, // line 414
        0.076696498884737f}; // line 415
// line 416
template <typename TCompute, // line 417
          typename TStorageOut, // line 418
          typename TLlr> // line 419
__device__ __forceinline__ void computePamLlr(int32_t                                      nPamBits, // line 420
                                              uint32_t                                     iqIdx, // line 421
                                              TCompute                                     noiseInv, // line 422
                                              typename complex_from_scalar<TCompute>::type softEst, // line 423
                                              TCompute* __restrict__ pShWrkBuf, // line 424
                                              TLlr* __restrict__ pShLlr) // line 425
{ // line 426
    constexpr uint32_t N_IQ = 2; // 2 samples: 1 I + 1 Q // line 427
// line 428
    int32_t  pamIdx        = nPamBits - 1; // line 429
    int32_t  lastPamBitIdx = pamIdx; // line 430
    uint8_t  lutOffset     = LUT_PAM_OFFSET[pamIdx]; // line 431
    TCompute dist          = LUT_SYMB_DIST_KPAM[lutOffset + lastPamBitIdx]; // line 432
// line 433
    // Inphase vs Quadrature branch // line 434
    TCompute pamSymb = (0 == iqIdx) ? cuReal(softEst) : cuImag(softEst); // line 435
// line 436
    // Compute soft bits by soft slicing the received symbol and squared minimum distances of 2nd kind // line 437
    TCompute* pSoftBits = &pShWrkBuf[0]; // line 438
    TCompute* pMinDist2 = &pShWrkBuf[MAX_BITS_PAM]; // line 439
// line 440
    pSoftBits[0] = pamSymb; // line 441
// line 442
    uint8_t softBitSignBmsk = 0; // line 443
    for(int32_t i = 0; i < nPamBits - 1; ++i) // line 444
    { // line 445
        pSoftBits[i + 1] = LUT_SYMB_DIST_KPAM[lutOffset + i] - cuAbs(pSoftBits[i]); // line 446
        pMinDist2[i]     = dist + cuAbs(pSoftBits[i]); // line 447
        pMinDist2[i] *= pMinDist2[i]; // line 448
// line 449
        if(pSoftBits[i] < cuGet<TCompute>(0)) softBitSignBmsk |= (0x01 << i); // line 450
// line 451
#ifdef ENABLE_DEBUG // line 452
        printf("computePamLLr: pamSymb = %f, pSoftBits[%d] = %f, pMinDist2[%d] = %f, dist = %f\n", pamSymb, i, pSoftBits[i], i, pMinDist2[i], dist); // line 453
#endif // line 454
    } // line 455
    pMinDist2[lastPamBitIdx] = dist + cuAbs(pSoftBits[lastPamBitIdx]); // line 456
    pMinDist2[lastPamBitIdx] *= pMinDist2[lastPamBitIdx]; // line 457
// line 458
    if(pSoftBits[lastPamBitIdx] < cuGet<TCompute>(0)) softBitSignBmsk |= (0x01 << lastPamBitIdx); // line 459
// line 460
    // Minimum distance between received symbol and its closest constellation point (min distance of 1st kind) // line 461
    TCompute minDist1 = cuAbs(pSoftBits[lastPamBitIdx]) - dist; // line 462
    minDist1 *= minDist1; // line 463
// line 464
    // Compute LLRs // line 465
    TStorageOut* pLlr = reinterpret_cast<TStorageOut*>(pShLlr); // line 466
    for(int32_t i = 0; i < nPamBits; ++i) // line 467
    { // line 468
        // noiseInv (i.e. ReeInv) is the inverse of QAM noise variance: noiseInv = 1/qamNoiseVariance // line 469
        // Since qamNoiseVariance = 2*pamNoiseVariance         // line 470
        // (minDist2 - minDist1)/(2*pamNoiseVariance) = (minDist2 - minDist1)/(qamNoiseVariance) = (minDist2 - minDist1)*noiseInv // line 471
        TCompute llr = ((pMinDist2[i] - minDist1) * noiseInv); // line 472
        // if(pSoftBits[i] < cuGet<TCompute>(0)) llr = -llr; // line 473
        if(softBitSignBmsk & (0x01 << i)) llr = -llr; // line 474
// line 475
        uint32_t llrIdx = (i * N_IQ) + iqIdx; // line 476
// line 477
        // Clamp LLR to max/min FP16 limits // line 478
        if(llr < LLR_LOW_LIM)  llr = __float2half_rz(LLR_LOW_LIM); // line 479
        if(llr > LLR_HIGH_LIM) llr = __float2half_rz(LLR_HIGH_LIM); // line 480
        pLlr[llrIdx] = llr; // line 481
// line 482
#ifdef ENABLE_DEBUG // line 483
        printf("computePamLLr: llr = %f, pamSymb = %f, pSoftBits[%d] = %f, pMinDist2[%d] = %f, minDist1 = %f, N0Inv = %f\n", llr, pamSymb, i, pSoftBits[i], i, pMinDist2[i], minDist1, noiseInv); // line 484
#endif // line 485
    } // line 486
} // line 487
#endif // line 488
// line 489
template <typename TComplexCompute, // line 490
          uint32_t THRD_GRP_SIZE> // line 491
__device__ __forceinline__ // line 492
    TComplexCompute // line 493
    thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, TComplexCompute const& val) // line 494
{ // line 495
    uint32_t        thrdGrpSize = thisThrdGrp.size(); // line 496
    TComplexCompute sum         = val; // line 497
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2) // line 498
    { // line 499
        sum.x += thisThrdGrp.shfl_xor(cuReal(sum), i); // line 500
        sum.y += thisThrdGrp.shfl_xor(cuImag(sum), i); // line 501
    } // line 502
    thisThrdGrp.sync(); // line 503
    return sum; // line 504
} // line 505
// line 506
// Equalization kernel for high order MIMO and per PRB // line 507
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16} // line 508
// Inputs and outputs assumed to be column major // line 509
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER) // line 510
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb) // line 511
template <typename TStorageIn, // line 512
          typename TStorageOut, // line 513
          typename TCompute, // line 514
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix) // line 515
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)  // used for static shared memory allocation // line 516
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block // line 517
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 518
__device__ void // line 519
eqMmseCoefCompHighMimoKernel_v1(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr) // line 520
{ // line 521
    //-------------------------------------------------------------------------------------------------------- // line 522
    // Setup local parameters based on descriptor // line 523
    puschRxChEqStatDescr_t&        statDescr = *(pStatDescr); // line 524
// line 525
    // Early exit check // line 526
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 527
    // processed by this thread block does not exist in the UE group // line 528
    const uint32_t PRB_IDX = blockIdx.y; // line 529
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z]; // line 530
// line 531
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 532
// line 533
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 534
    if(PRB_IDX >= nPrb) return; // line 535
// line 536
    //-------------------------------------------------------------------------------------------------------- // line 537
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 538
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 539
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 540
// line 541
    // clang-format off // line 542
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 543
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 544
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 545
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    ); // line 546
    // clang-format on // line 547
// line 548
    // set diagonal regularizer: // line 549
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false; // line 550
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER; // line 551
// line 552
    //-------------------------------------------------------------------------------------------------------- // line 553
    // Dimensions // line 554
// line 555
    // H is channel matrix // line 556
    // G is the enhanced Gram matrix // line 557
    // A is the augmented matrix, A = [ G | I | M ] // line 558
// line 559
    // H  : Channel matrix // line 560
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 561
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 562
// line 563
    // M  : Intermediate matrix, M = H'*RwwInv // line 564
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS // line 565
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS // line 566
// line 567
    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx) // line 568
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 569
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 570
// line 571
    // U  : Upper triangular matrix // line 572
    constexpr uint32_t N_ROWS_U = N_ROWS_G; // line 573
    constexpr uint32_t N_COLS_U = N_COLS_G; // line 574
// line 575
    // I  : Identity matrix, I = G*Ginv // line 576
    constexpr uint32_t N_ROWS_I = N_ROWS_G; // line 577
    constexpr uint32_t N_COLS_I = N_COLS_G; // line 578
// line 579
    // Ree: Residual error covariance matrix, Ree = Ginv // line 580
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 581
    // constexpr uint32_t N_COLS_REE = N_COLS_G; // line 582
// line 583
    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M // line 584
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 585
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 586
// line 587
    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ] // line 588
    constexpr uint32_t N_ROWS_A = N_ROWS_G; // line 589
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M; // line 590
// line 591
    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix // line 592
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the // line 593
    // unknowns being solved for) // line 594
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U; // line 595
// line 596
    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER; // line 597
// line 598
    constexpr uint32_t N_INST = (1 == N_ITER) ? 1 : 2; // double buffering for pipelining // line 599
// line 600
    // const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin // line 601
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y // line 602
// line 603
    // Reciprocal of symbol energy // line 604
    const TCompute ES_INV = cuGet<TCompute>(1); // line 605
// line 606
    //-------------------------------------------------------------------------------------------------------- // line 607
    // Compute indices used for element access // line 608
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 609
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x; // line 610
// line 611
    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 612
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 613
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES); // line 614
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET; // line 615
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 616
// line 617
    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW; // line 618
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements) // line 619
// line 620
    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H; // line 621
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H; // line 622
// line 623
    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I; // line 624
    const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I; // line 625
// line 626
    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M; // line 627
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M; // line 628
// line 629
    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G; // line 630
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements) // line 631
// line 632
    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE; // line 633
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements) // line 634
// line 635
    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C; // line 636
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C; // line 637
// line 638
    //-------------------------------------------------------------------------------------------------------- // line 639
    // Shared memory allocation // line 640
    // H[N_TONES_PER_ITER*N_INST] // line 641
// line 642
    // Shared memory contents as processing progresses: // line 643
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ] // line 644
// line 645
    constexpr uint32_t N_SMEM_ELEMS = // line 646
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts // line 647
         (N_ROWS_A + 1) * N_COLS_A) * // line 648
            N_TONES_PER_ITER; // line 649
// line 650
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 651
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 652
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 653
// line 654
    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS]; // line 655
// line 656
    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0; // line 657
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST; // line 658
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 659
// line 660
    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem(); // line 661
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 662
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]); // line 663
// line 664
    // SMEM overlay: A with [ G | I | M ] // line 665
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A; // line 666
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]); // line 667
// line 668
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem(); // line 669
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]); // line 670
// line 671
    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 672
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]); // line 673
// line 674
    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M // line 675
    auto& shU    = shG; // line 676
    auto& shLinv = shI; // line 677
    auto& shF    = shM; // line 678
// line 679
    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F // line 680
    // (i.e. results are stored inplace) // line 681
    auto& shRee = shLinv; // line 682
    auto& shC   = shF; // line 683
// line 684
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 685
// line 686
    //-------------------------------------------------------------------------------------------------------- // line 687
    // Stage1: Load inputs // line 688
    thread_block const& thisThrdBlk = this_thread_block(); // line 689
// line 690
#ifdef ENABLE_DEBUG // line 691
    if(0 != blockIdx.x) return; // line 692
#endif // line 693
// line 694
    // Prologue // line 695
    // Prefetch H for first iteration // line 696
    uint32_t f       = 0; // line 697
    uint32_t currIdx = 0; // line 698
    if(COL_IDX_H < N_COLS_H) // line 699
    { // line 700
        const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 701
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 702
// line 703
        shH(ROW_IDX_H, COL_IDX_H, currIdx) = // line 704
            type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx)); // line 705
// line 706
        // tDbg(ROW_IDX_H,COL_IDX_H,ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H); // line 707
#ifdef ENABLE_DEBUG // line 708
        printf("H[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H, FREQ_IDX).x, shH(ROW_IDX_H, COL_IDX_H, FREQ_IDX).y); // line 709
#endif // line 710
    } // line 711
// line 712
    for(int32_t f = 0; f < N_ITER; ++f) // line 713
    { // line 714
        const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 715
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 716
// line 717
        // A thread can process elements different from what it loaded, so wait for all threads in the thread block // line 718
        // to complete // line 719
        thisThrdBlk.sync(); // line 720
// line 721
        // Prefetch H for next iteration // line 722
        if((COL_IDX_H < N_COLS_H) && (f < (N_ITER - 1))) // line 723
        { // line 724
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER); // line 725
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX; // line 726
            shH(ROW_IDX_H, COL_IDX_H, currIdx ^ 1) = // line 727
                type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, NXT_ABS_FREQ_IDX, chEqTimeInstIdx)); // line 728
// line 729
            // tDbg(ROW_IDX_H,COL_IDX_H,NXT_ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H); // line 730
#ifdef ENABLE_DEBUG // line 731
            printf("H[%d][%d][%d] = %f+j%f\n", NXT_ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H, NXT_FREQ_IDX).x, shH(ROW_IDX_H, COL_IDX_H, NXT_FREQ_IDX).y); // line 732
#endif // line 733
        } // line 734
// line 735
        //--------------------------------------------------------------------------------------------------- // line 736
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx)) // line 737
// line 738
        // Compute M = H'*inv(Rww): N_COLS_H x N_COLS_RWW = N_LAYERS x N_BS_ANTS // line 739
        shM(ROW_IDX_M, COL_IDX_M) = cuConj(shH(COL_IDX_M, ROW_IDX_M)) * invDiagReg; // line 740
// line 741
        // Wait for matrix M computation to finish, before using it in computation of G // line 742
        thisThrdBlk.sync(); // line 743
// line 744
        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW); // line 745
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx); // line 746
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M); // line 747
// line 748
        // Compute G = (M*H + RxxInv) // line 749
        if(COL_IDX_G < N_COLS_G) // line 750
        { // line 751
            TComplexCompute G = cuGet<TComplexCompute>(0); // line 752
// line 753
#pragma unroll // line 754
            for(uint32_t i = 0; i < N_ROWS_H; ++i) // line 755
            { // line 756
                G = cuCma(shM(ROW_IDX_G, i), shH(i, COL_IDX_G, currIdx), G); // line 757
            } // line 758
// line 759
            if(ROW_IDX_G == COL_IDX_G) // line 760
            { // line 761
                G += ES_INV; // line 762
            } // line 763
            shG(ROW_IDX_G, COL_IDX_G) = G; // line 764
// line 765
#ifdef ENABLE_DEBUG // line 766
            printf("After: M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y); // line 767
            printf("G[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_G, COL_IDX_G, shG(ROW_IDX_G, COL_IDX_G).x, shG(ROW_IDX_G, COL_IDX_G).y); // line 768
#endif // line 769
// line 770
            // tDbg(ROW_IDX_G,COL_IDX_G,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shG(ROW_IDX_G,COL_IDX_G)); // line 771
        } // line 772
// line 773
        // Initialize matrix I // line 774
        if(COL_IDX_I < N_COLS_I) // line 775
        { // line 776
            shI(ROW_IDX_I, COL_IDX_I) = // line 777
                (ROW_IDX_I != COL_IDX_I) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1); // line 778
        } // line 779
// line 780
        // Wait for matrix G computation to finish, before using it in computation of Ginv // line 781
        thisThrdBlk.sync(); // line 782
// line 783
#ifdef ENABLE_DEBUG // line 784
        // A0 // line 785
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 786
        { // line 787
            if(THREAD_X_IDX < N_COLS_A) // line 788
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 789
        } // line 790
#endif // line 791
// line 792
        //--------------------------------------------------------------------------------------------------- // line 793
        // Stage3: Perform joint LU factorization // line 794
        // A = [ G | I | M ] -> [ U | Linv | F ] // line 795
        // where U = L\G, Linv = L\I, F = L\M // line 796
// line 797
        // eq_mmse_coef_comp_high_mimo_kernel_v1: thread block size >> # of columns of augmented matrix // line 798
        // (i.e. (N_LAYERS * N_LAYERS) >> (2*N_LAYERS + N_BS_ANTS)). Thus use parallel version of the // line 799
        // factorization algorithm to cut down iteration count and increase active threads during sub-matrix // line 800
        // updates // line 801
        // luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 802
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 803
        luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 804
// line 805
#ifdef ENABLE_DEBUG // line 806
        // A1 // line 807
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 808
        { // line 809
            if(THREAD_X_IDX < N_COLS_A) // line 810
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 811
        } // line 812
#endif // line 813
        //--------------------------------------------------------------------------------------------------- // line 814
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse // line 815
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C // line 816
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F // line 817
// line 818
        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA); // line 819
// line 820
#ifdef ENABLE_DEBUG // line 821
        // A2 // line 822
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 823
        { // line 824
            if(THREAD_X_IDX < N_COLS_A) // line 825
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 826
        } // line 827
#endif // line 828
        //-------------------------------------------------------------------------------------------------------- // line 829
        // Stage5: Write the results (Ree and C) into device memory // line 830
        if(COL_IDX_C < N_COLS_C) // line 831
        { // line 832
            // Compute bias correction factor lambda and apply to coefficients // line 833
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C))); // line 834
            TCompute one = cuGet<TCompute>(1); // line 835
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 836
            TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C)); // line 837
            if(realRee < one) // line 838
            { // line 839
                lambda = one / (one - realRee); // line 840
            } // line 841
// line 842
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 843
            { // line 844
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 845
            } // line 846
// line 847
            tCoef(COL_IDX_C, FREQ_IDX, ROW_IDX_C, PRB_IDX) = // line 848
                type_convert<TComplexStorageOut>(shC(ROW_IDX_C, COL_IDX_C) * lambda); // line 849
        } // line 850
// line 851
        if(THREAD_X_IDX < N_ROWS_REE) // line 852
        { // line 853
            // Compute ReeInv while applying bias correction // line 854
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1); // line 855
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX)); // line 856
            TCompute one    = cuGet<TCompute>(1); // line 857
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 858
// line 859
            if( ree < one) // line 860
            { // line 861
                lambda = one / (one - ree); // line 862
            } // line 863
// line 864
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 865
            { // line 866
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 867
            } // line 868
// line 869
            TCompute reeInv = one / (lambda * ree); // line 870
// line 871
            // saturate error precision // line 872
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION)) // line 873
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION); // line 874
// line 875
            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 876
        } // line 877
// line 878
#ifdef ENABLE_DEBUG // line 879
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y); // line 880
#endif // line 881
        // thisThrdBlk.sync(); // line 882
        currIdx ^= 1; // line 883
    } // line 884
} // line 885
// line 886
// Equalization kernel for high order MIMO and per PRB // line 887
// This flavor uses fewer threads (as many needed as solve the joint LU/back substitution processing) // line 888
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16} // line 889
// Inputs and outputs assumed to be column major // line 890
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER) // line 891
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb) // line 892
template <typename TStorageIn, // line 893
          typename TStorageOut, // line 894
          typename TCompute, // line 895
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)  // used for static shared memory allocation // line 896
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix) // line 897
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block // line 898
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 899
__device__ void // line 900
eqMmseCoefCompHighMimoKernel_v2(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr) // line 901
{ // line 902
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n", // line 903
                           __PRETTY_FUNCTION__, // line 904
                           gridDim.x, gridDim.y, gridDim.z, // line 905
                           blockDim.x, blockDim.y, blockDim.z, // line 906
                           N_BS_ANTS, // line 907
                           N_LAYERS, // line 908
                           CUPHY_N_TONES_PER_PRB); // line 909
// line 910
    // Early exit check // line 911
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 912
    // processed by this thread block does not exist in the UE group // line 913
    const uint32_t PRB_IDX = blockIdx.y; // line 914
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];     // line 915
// line 916
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 917
// line 918
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 919
    if(PRB_IDX >= nPrb) return; // line 920
// line 921
    //-------------------------------------------------------------------------------------------------------- // line 922
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 923
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 924
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 925
// line 926
    // clang-format off // line 927
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 928
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 929
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 930
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    ); // line 931
    // clang-format on // line 932
// line 933
    // set diagonal regularizer: // line 934
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false; // line 935
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER; // line 936
// line 937
    //-------------------------------------------------------------------------------------------------------- // line 938
    // Dimensions // line 939
// line 940
    // H is channel matrix // line 941
    // G is the enhanced Gram matrix // line 942
    // A is the augmented matrix, A = [ G | I | M ] // line 943
// line 944
    // H  : Channel matrix // line 945
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 946
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 947
// line 948
    // M  : Intermediate matrix, M = H'*RwwInv // line 949
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS // line 950
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS // line 951
// line 952
    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx) // line 953
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 954
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 955
// line 956
    // U  : Upper triangular matrix // line 957
    constexpr uint32_t N_ROWS_U = N_ROWS_G; // line 958
    constexpr uint32_t N_COLS_U = N_COLS_G; // line 959
// line 960
    // I  : Identity matrix, I = G*Ginv // line 961
    constexpr uint32_t N_ROWS_I = N_ROWS_G; // line 962
    constexpr uint32_t N_COLS_I = N_COLS_G; // line 963
// line 964
    // Ree: Residual error covariance matrix, Ree = Ginv // line 965
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 966
    // constexpr uint32_t N_COLS_REE = N_COLS_G; // line 967
// line 968
    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M // line 969
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 970
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 971
// line 972
    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ] // line 973
    constexpr uint32_t N_ROWS_A = N_ROWS_G; // line 974
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M; // line 975
// line 976
    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix // line 977
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the // line 978
    // unknowns being solved for) // line 979
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U; // line 980
// line 981
    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER; // line 982
// line 983
    constexpr uint32_t N_INST = 2; // double buffering for pipelining // line 984
// line 985
    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin // line 986
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y // line 987
// line 988
    // Reciprocal of symbol energy // line 989
    const TCompute ES_INV = cuGet<TCompute>(1); // line 990
// line 991
    //-------------------------------------------------------------------------------------------------------- // line 992
    // Compute indices used for element access // line 993
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 994
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x; // line 995
// line 996
    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 997
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 998
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES); // line 999
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET; // line 1000
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 1001
// line 1002
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 1003
// line 1004
    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW; // line 1005
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements) // line 1006
// line 1007
    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H; // line 1008
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H; // line 1009
// line 1010
    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I; // line 1011
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I; // line 1012
// line 1013
    // const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M; // line 1014
    // const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M; // line 1015
// line 1016
    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G; // line 1017
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements) // line 1018
// line 1019
    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE; // line 1020
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements) // line 1021
// line 1022
    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C; // line 1023
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C; // line 1024
// line 1025
    const uint32_t N_COLS_H_RD_PER_ITER = N_THREADS_X / N_ROWS_H; // line 1026
    const uint32_t N_ITER_TO_RD_H       = div_round_up(N_COLS_H, N_COLS_H_RD_PER_ITER); // line 1027
// line 1028
    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G; // line 1029
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER); // line 1030
// line 1031
    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C; // line 1032
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER); // line 1033
// line 1034
#ifdef ENABLE_DEBUG // line 1035
// line 1036
    if((0 == blockIdx.x) && (0 == blockIdx.y) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z)) // line 1037
    { // line 1038
        printf("Addr: tH %lp  tReeDiagInv %lp tCoef %lp\n", tH.addr, tReeDiagInv.addr, tCoef.addr); // line 1039
// line 1040
        printf("nPrb     : %d \n", nPrb); // line 1041
        printf("tH          : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<const TComplexStorageIn*>(tH.addr)     , tH.strides[0]         , tH.strides[1]         , tH.strides[2]         , tH.strides[3]         ); // line 1042
        printf("tReeDiagInv : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TStorageOut*>(tReeDiagInv.addr)        , tReeDiagInv.strides[0], tReeDiagInv.strides[1], tReeDiagInv.strides[2], tReeDiagInv.strides[3]); // line 1043
        printf("tCoef       : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TComplexStorageOut*>(tCoef.addr)       , tCoef.strides[0]      , tCoef.strides[1]      , tCoef.strides[2]      , tCoef.strides[3]      ); // line 1044
        // printf("tDbg    strides[0] %d strides[1] %d strides[2] %d\n", tDbg.strides[0], tDbg.strides[1], tDbg.strides[2]); // line 1045
    } // line 1046
#endif    // line 1047
// line 1048
    //-------------------------------------------------------------------------------------------------------- // line 1049
    // Shared memory allocation // line 1050
    // H[N_TONES_PER_ITER*N_INST] // line 1051
// line 1052
    // Shared memory contents as processing progresses: // line 1053
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ] // line 1054
// line 1055
    constexpr uint32_t N_SMEM_ELEMS = // line 1056
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts // line 1057
         (N_ROWS_A + 1) * N_COLS_A) * // line 1058
            N_TONES_PER_ITER; // line 1059
// line 1060
    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS]; // line 1061
// line 1062
    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0; // line 1063
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST; // line 1064
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 1065
// line 1066
    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem(); // line 1067
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 1068
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]); // line 1069
// line 1070
    // SMEM overlay: A with [ G | I | M ] // line 1071
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A; // line 1072
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]); // line 1073
// line 1074
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem(); // line 1075
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]); // line 1076
// line 1077
    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 1078
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]); // line 1079
// line 1080
    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M // line 1081
    auto& shU    = shG; // line 1082
    auto& shLinv = shI; // line 1083
    auto& shF    = shM; // line 1084
// line 1085
    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F // line 1086
    // (i.e. results are stored inplace) // line 1087
    auto& shRee = shLinv; // line 1088
    auto& shC   = shF; // line 1089
// line 1090
    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) ? true : false;     // line 1091
// line 1092
    //-------------------------------------------------------------------------------------------------------- // line 1093
    // Stage1: Load inputs // line 1094
    thread_block const& thisThrdBlk = this_thread_block(); // line 1095
// line 1096
    // Prologue // line 1097
    // Prefetch H into shared memory // line 1098
    uint32_t       f            = 0; // line 1099
    uint32_t       currIdx      = 0; // line 1100
    const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 1101
    const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 1102
// line 1103
#pragma unroll // line 1104
    for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i) // line 1105
    { // line 1106
        uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H; // line 1107
        // All threads may not participate in the last iteration // line 1108
        if(iCol < N_COLS_H) // line 1109
        { // line 1110
            shH(ROW_IDX_H, iCol, currIdx) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, ABS_FREQ_IDX, chEqTimeInstIdx)); // line 1111
// line 1112
#ifdef ENABLE_DEBUG // line 1113
            printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx).x, shH(ROW_IDX_H, iCol, currIdx).y); // line 1114
#endif // line 1115
        } // line 1116
    } // line 1117
// line 1118
    for(int32_t f = 0; f < N_ITER; ++f) // line 1119
    { // line 1120
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 1121
        //const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 1122
// line 1123
        // A thread can process elements different from what it loaded, so wait for all threads in the thread block // line 1124
        // to complete // line 1125
        thisThrdBlk.sync(); // line 1126
// line 1127
        // Prefetch H for next iteration // line 1128
        if(f < (N_ITER - 1)) // line 1129
        { // line 1130
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER); // line 1131
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX; // line 1132
#pragma unroll // line 1133
            for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i) // line 1134
            { // line 1135
                uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H; // line 1136
                // All threads may not participate in the last iteration // line 1137
                if(iCol < N_COLS_H) // line 1138
                { // line 1139
                    shH(ROW_IDX_H, iCol, currIdx ^ 1) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, NXT_ABS_FREQ_IDX, chEqTimeInstIdx)); // line 1140
// line 1141
#ifdef ENABLE_DEBUG // line 1142
                    printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx ^ 1).x, shH(ROW_IDX_H, iCol, currIdx ^ 1).y); // line 1143
#endif // line 1144
                } // line 1145
            } // line 1146
        } // line 1147
// line 1148
        //--------------------------------------------------------------------------------------------------- // line 1149
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx)) // line 1150
// line 1151
        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS // line 1152
        // Select a subset of the threads in the warp to access the columns of RwwInv and each thread computes one // line 1153
        // column of M // line 1154
        if(THREAD_X_IDX < N_BS_ANTS) // line 1155
        { // line 1156
            // Each thread computes one column of M // line 1157
#pragma unroll // line 1158
            for(uint32_t j = 0; j < N_COLS_H; ++j) // line 1159
            { // line 1160
               shM(j, THREAD_X_IDX) = cuConj(shH(THREAD_X_IDX, j, currIdx)) * invDiagReg; // line 1161
// line 1162
#ifdef ENABLE_DEBUG // line 1163
                printf("M[%d][%d] = %f+j%f\n", j, THREAD_X_IDX, shM(j, THREAD_X_IDX).x, shM(j, THREAD_X_IDX).y); // line 1164
#endif // line 1165
                // tDbg(j,THREAD_X_IDX,ABS_FREQ_IDX,chEqTimeInstIdx) = // line 1166
                //    type_convert<TComplexStorageOut>(shM(j,THREAD_X_IDX)); // line 1167
            } // line 1168
        } // line 1169
// line 1170
        // Wait for matrix M computation to finish, before using it in computation of G // line 1171
        thisThrdBlk.sync(); // line 1172
// line 1173
        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS // line 1174
#pragma unroll // line 1175
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i) // line 1176
        { // line 1177
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G; // line 1178
// line 1179
            // All threads may not participate in the last iteration // line 1180
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G)) // line 1181
            { // line 1182
                TComplexCompute G{}; // line 1183
// line 1184
#pragma unroll // line 1185
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem) // line 1186
                { // line 1187
                    G = cuCma(shM(ROW_IDX_G, elem), shH(elem, iCol, currIdx), G); // line 1188
                } // line 1189
// line 1190
                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity // line 1191
                if(ROW_IDX_G == iCol) // line 1192
                { // line 1193
                    G += ES_INV; // line 1194
                } // line 1195
                shG(ROW_IDX_G, iCol) = G; // line 1196
// line 1197
#ifdef ENABLE_DEBUG // line 1198
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y); // line 1199
#endif // line 1200
// line 1201
                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) = // line 1202
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol)); // line 1203
            } // line 1204
// line 1205
            // Initialize matrix I (which has the same dimenison as G) // line 1206
            if(iCol < N_COLS_I) // line 1207
            { // line 1208
                shI(ROW_IDX_I, iCol) = // line 1209
                    (ROW_IDX_I != iCol) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1); // line 1210
            } // line 1211
        } // line 1212
// line 1213
        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW); // line 1214
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx); // line 1215
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M); // line 1216
// line 1217
        // Wait for matrix G computation to finish, before using it in computation of Ginv // line 1218
        thisThrdBlk.sync(); // line 1219
// line 1220
        //--------------------------------------------------------------------------------------------------- // line 1221
        // Stage3: Perform joint LU factorization // line 1222
        // A = [ G | I | M ] -> [ U | Linv | F ] // line 1223
        // where U = L\G, Linv = L\I, F = L\M // line 1224
// line 1225
        // eq_mmse_coef_comp_high_mimo_kernel_v2: thread block has size == # of columns of augmented matrix // line 1226
        // (thread block size = row length of augmented matrix = (2*N_LAYERS + N_BS_ANTS)). // line 1227
        // Thus no benefit in using the parallel version of factorization algorithm (for sub-matrix updates) // line 1228
        luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1229
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1230
        // luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1231
// line 1232
        //--------------------------------------------------------------------------------------------------- // line 1233
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse // line 1234
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C // line 1235
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F // line 1236
// line 1237
        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA); // line 1238
// line 1239
        //-------------------------------------------------------------------------------------------------------- // line 1240
        // Stage5: Write the results (Ree and C) into device memory // line 1241
// line 1242
#pragma unroll // line 1243
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i) // line 1244
        { // line 1245
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C; // line 1246
// line 1247
            // All threads may not participate in the last iteration // line 1248
            if(iCol < N_COLS_C) // line 1249
            { // line 1250
                // Compute bias correction factor lambda and apply to coefficients // line 1251
                // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C))); // line 1252
                TCompute one = cuGet<TCompute>(1); // line 1253
                TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 1254
                TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C)); // line 1255
                if( realRee < one) // line 1256
                { // line 1257
                    lambda = one / (one - realRee); // line 1258
                } // line 1259
// line 1260
                if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 1261
                { // line 1262
                    lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 1263
                } // line 1264
// line 1265
                if (enableTdi) { // line 1266
                    tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) = // line 1267
                        type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda); // line 1268
                } // line 1269
                else { // line 1270
                    tCoef(iCol, FREQ_IDX, ROW_IDX_C, PRB_IDX) = // line 1271
                        type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda);               // line 1272
                } // line 1273
            } // line 1274
        } // line 1275
// line 1276
        if(THREAD_X_IDX < N_ROWS_REE) // line 1277
        { // line 1278
            // Compute ReeInv while applying bias correction // line 1279
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1); // line 1280
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX)); // line 1281
            TCompute one    = cuGet<TCompute>(1); // line 1282
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 1283
// line 1284
            if( ree < one) // line 1285
            { // line 1286
                lambda = one / (one - ree); // line 1287
            } // line 1288
// line 1289
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 1290
            { // line 1291
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 1292
            } // line 1293
// line 1294
            TCompute reeInv = one / (lambda * ree); // line 1295
// line 1296
            // saturate error precision // line 1297
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION)) // line 1298
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION); // line 1299
// line 1300
            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 1301
        } // line 1302
// line 1303
#ifdef ENABLE_DEBUG // line 1304
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y); // line 1305
#endif // line 1306
        // thisThrdBlk.sync(); // line 1307
        currIdx ^= 1; // line 1308
    } // line 1309
} // line 1310
// line 1311
// Equalization kernel for high order MIMO and per PRB // line 1312
// This flavor uses fewer threads (as many needed as solve the joint LU/back substitution processing) // line 1313
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16} // line 1314
// Inputs and outputs assumed to be column major // line 1315
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER) // line 1316
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb) // line 1317
template <typename TStorageIn, // line 1318
          typename TStorageOut, // line 1319
          typename TCompute, // line 1320
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix) // line 1321
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix) // line 1322
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block // line 1323
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 1324
__device__ void // line 1325
eqMmseCoefCompHighMimoKernel_v3(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr) // line 1326
{ // line 1327
// line 1328
    // Early exit check // line 1329
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 1330
    // processed by this thread block does not exist in the UE group // line 1331
    const uint32_t PRB_IDX = blockIdx.y; // line 1332
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];     // line 1333
// line 1334
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 1335
// line 1336
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 1337
    if(PRB_IDX >= nPrb) return; // line 1338
// line 1339
    //-------------------------------------------------------------------------------------------------------- // line 1340
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 1341
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 1342
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 1343
    typedef float                                           TCompute32; // line 1344
    typedef cuComplex                                       TComplexCompute32; // line 1345
// line 1346
    // clang-format off // line 1347
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides      );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 1348
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides);// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 1349
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides      );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 1350
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides       ); // line 1351
    // clang-format on // line 1352
// line 1353
    // set diagonal regularizer: // line 1354
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false; // line 1355
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER; // line 1356
    //-------------------------------------------------------------------------------------------------------- // line 1357
    // Dimensions // line 1358
// line 1359
    // H is channel matrix // line 1360
    // G is the enhanced Gram matrix // line 1361
    // A is the augmented matrix, A = [ G | I | M ] // line 1362
// line 1363
    // H  : Channel matrix // line 1364
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 1365
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 1366
// line 1367
    // M  : Intermediate matrix, M = H'*RwwInv // line 1368
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS // line 1369
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS // line 1370
// line 1371
    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx) // line 1372
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 1373
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 1374
// line 1375
    // U  : Upper triangular matrix // line 1376
    constexpr uint32_t N_ROWS_U = N_ROWS_G; // line 1377
    constexpr uint32_t N_COLS_U = N_COLS_G; // line 1378
// line 1379
    // I  : Identity matrix, I = G*Ginv // line 1380
    constexpr uint32_t N_ROWS_I = N_ROWS_G; // line 1381
    constexpr uint32_t N_COLS_I = N_COLS_G; // line 1382
// line 1383
    // Ree: Residual error covariance matrix, Ree = Ginv // line 1384
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 1385
    // constexpr uint32_t N_COLS_REE = N_COLS_G; // line 1386
// line 1387
    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M // line 1388
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 1389
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 1390
// line 1391
    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ] // line 1392
    constexpr uint32_t N_ROWS_A = N_ROWS_G; // line 1393
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M; // line 1394
// line 1395
    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix // line 1396
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the // line 1397
    // unknowns being solved for) // line 1398
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U; // line 1399
// line 1400
    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER; // line 1401
// line 1402
    constexpr uint32_t N_INST = 1; // double buffering for pipelining // line 1403
// line 1404
    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin // line 1405
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y // line 1406
// line 1407
    // Reciprocal of symbol energy // line 1408
    const TCompute ES_INV = cuGet<TCompute>(1); // line 1409
// line 1410
    //-------------------------------------------------------------------------------------------------------- // line 1411
    // Compute indices used for element access // line 1412
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 1413
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x; // line 1414
// line 1415
    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 1416
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 1417
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES); // line 1418
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET; // line 1419
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 1420
// line 1421
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 1422
// line 1423
    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW; // line 1424
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements) // line 1425
// line 1426
    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H; // line 1427
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H; // line 1428
// line 1429
    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I; // line 1430
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I; // line 1431
// line 1432
    // const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M; // line 1433
    // const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M; // line 1434
// line 1435
    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G; // line 1436
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements) // line 1437
// line 1438
    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE; // line 1439
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements) // line 1440
// line 1441
    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C; // line 1442
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C; // line 1443
// line 1444
    const uint32_t N_COLS_H_RD_PER_ITER = N_THREADS_X / N_ROWS_H; // line 1445
    const uint32_t N_ITER_TO_RD_H       = div_round_up(N_COLS_H, N_COLS_H_RD_PER_ITER); // line 1446
// line 1447
    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G; // line 1448
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER); // line 1449
// line 1450
    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C; // line 1451
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER); // line 1452
// line 1453
    //-------------------------------------------------------------------------------------------------------- // line 1454
    // Shared memory allocation // line 1455
    // H[N_TONES_PER_ITER*N_INST] // line 1456
// line 1457
    // Shared memory contents as processing progresses: // line 1458
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ] // line 1459
// line 1460
    constexpr uint32_t N_SMEM_BLK1_ELEMS = // line 1461
        ((N_ROWS_H + 1) * N_COLS_H * N_INST) * N_TONES_PER_ITER; // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts // line 1462
// line 1463
    constexpr uint32_t N_SMEM_BLK2_ELEMS =  // line 1464
        (N_ROWS_A + 1) * N_COLS_A * N_TONES_PER_ITER; // line 1465
// line 1466
    // Two smem block, one for fp16 another for fp32 // line 1467
    __shared__ TComplexCompute smemBlk1[N_SMEM_BLK1_ELEMS]; // line 1468
    __shared__ TComplexCompute32 smemBlk2[N_SMEM_BLK2_ELEMS]; // line 1469
// line 1470
    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0; // line 1471
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST; // line 1472
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk1[SMEM_START_OFFSET_H]); // line 1473
// line 1474
    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = 0; // line 1475
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 1476
    // const uint32_t                                     SMEM_START_OFFSET_A     = 0; // line 1477
    block_2D<TComplexCompute32*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk2[SMEM_START_OFFSET_A]); // line 1478
// line 1479
    // SMEM overlay: A with [ G | I | M ] // line 1480
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A; // line 1481
    block_2D<TComplexCompute32*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk2[SMEM_START_OFFSET_G]); // line 1482
// line 1483
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem(); // line 1484
    block_2D<TComplexCompute32*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk2[SMEM_START_OFFSET_I]); // line 1485
// line 1486
    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 1487
    block_2D<TComplexCompute32*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk2[SMEM_START_OFFSET_M]); // line 1488
// line 1489
    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M // line 1490
    auto& shU    = shG; // line 1491
    auto& shLinv = shI; // line 1492
    auto& shF    = shM; // line 1493
// line 1494
    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F // line 1495
    // (i.e. results are stored inplace) // line 1496
    auto& shRee = shLinv; // line 1497
    auto& shC   = shF; // line 1498
// line 1499
    // cudaTextureObject_t rwwTexObj = statDescr.coefComp_tex; // line 1500
// line 1501
    //-------------------------------------------------------------------------------------------------------- // line 1502
    // Stage1: Load inputs // line 1503
    thread_block const& thisThrdBlk = this_thread_block(); // line 1504
// line 1505
// line 1506
    // Prologue // line 1507
    // Prefetch H into shared memory // line 1508
    uint32_t       currIdx      = 0; // line 1509
// line 1510
    for(int32_t f = 0; f < N_ITER; ++f) // line 1511
    { // line 1512
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 1513
// line 1514
        // Prefetch H for next iteration // line 1515
        const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 0) * N_TONES_PER_ITER); // line 1516
        const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX; // line 1517
// #pragma unroll // line 1518
        for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i) // line 1519
        { // line 1520
            uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H; // line 1521
            // All threads may not participate in the last iteration // line 1522
            if(iCol < N_COLS_H) // line 1523
            { // line 1524
                shH(ROW_IDX_H, iCol, currIdx) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, NXT_ABS_FREQ_IDX, chEqTimeInstIdx)); // line 1525
// line 1526
#ifdef ENABLE_DEBUG // line 1527
                printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx ^ 1).x, shH(ROW_IDX_H, iCol, currIdx ^ 1).y); // line 1528
#endif // line 1529
            } // line 1530
        } // line 1531
// line 1532
        // A thread can process elements different from what it loaded, so wait for all threads in the thread block // line 1533
        // to complete // line 1534
        thisThrdBlk.sync(); // line 1535
// line 1536
        //--------------------------------------------------------------------------------------------------- // line 1537
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx)) // line 1538
// line 1539
        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS // line 1540
        // Select a subset of the threads in the warp to access the columns of RwwInv and each thread computes one // line 1541
        // column of M // line 1542
        if(THREAD_X_IDX < N_BS_ANTS) // line 1543
        { // line 1544
            // Each thread computes one column of M // line 1545
#pragma unroll // line 1546
            for(uint32_t j = 0; j < N_COLS_H; ++j) // line 1547
            { // line 1548
                shM(j, THREAD_X_IDX) = type_convert<TComplexCompute32>(cuConj(shH(THREAD_X_IDX, j, currIdx)) * invDiagReg); // line 1549
// line 1550
#ifdef ENABLE_DEBUG // line 1551
                printf("M[%d][%d] = %f+j%f\n", j, THREAD_X_IDX, shM(j, THREAD_X_IDX).x, shM(j, THREAD_X_IDX).y); // line 1552
#endif // line 1553
                // tDbg(j,THREAD_X_IDX,ABS_FREQ_IDX,chEqTimeInstIdx) = // line 1554
                  //    type_convert<TComplexStorageOut>(shM(j,THREAD_X_IDX)); // line 1555
            } // line 1556
        } // line 1557
// line 1558
        // Wait for matrix M computation to finish, before using it in computation of G // line 1559
        // thisThrdBlk.sync(); // line 1560
        __syncthreads(); // line 1561
// line 1562
        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS // line 1563
#pragma unroll // line 1564
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i) // line 1565
        { // line 1566
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G; // line 1567
// line 1568
            // All threads may not participate in the last iteration // line 1569
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G)) // line 1570
            { // line 1571
                TComplexCompute G{}; // line 1572
                // if (threadIdx.x == 0 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0) printf("G={%f, %f}, i=%d\n", (float)G.x, (float)G.y, i); // line 1573
// line 1574
#pragma unroll // line 1575
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem) // line 1576
                { // line 1577
                    // TComplexCompute32 H32 = type_convert<TComplexCompute32>(shH(elem, iCol, currIdx)); // line 1578
                    // TComplexCompute32 M32 = shM(ROW_IDX_G, elem); // line 1579
                    TComplexCompute M16 = type_convert<TComplexCompute>(__float22half2_rn(shM(ROW_IDX_G, elem))); // line 1580
                    TComplexCompute H16 = shH(elem, iCol, currIdx); // line 1581
                    G = cuCma(M16, H16, G); // line 1582
                    // if (THREAD_X_IDX==55 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) { // line 1583
                    //     printf("tid=%d, M={%f, %f}, H={%f, %f}    G[%d,%d]={%f, %f}, elem=%d, f=%d\n", THREAD_X_IDX, shM(ROW_IDX_G, elem).x, shM(ROW_IDX_G, elem).y, H32.x, H32.y, ROW_IDX_G, iCol, G.x, G.y, elem, f); // line 1584
                    //     // printf("G={%f, %f}, elem=%d, f=%d\n", (float)G.x, (float)G.y, elem, f); // line 1585
                    // } // line 1586
                } // line 1587
// line 1588
                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity // line 1589
                if(ROW_IDX_G == iCol) // line 1590
                { // line 1591
                    G += ES_INV; // line 1592
                } // line 1593
                shG(ROW_IDX_G, iCol) = type_convert<TComplexCompute32>(G); // line 1594
// line 1595
#ifdef ENABLE_DEBUG // line 1596
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y); // line 1597
#endif // line 1598
// line 1599
                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) = // line 1600
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol)); // line 1601
            } // line 1602
// line 1603
            // Initialize matrix I (which has the same dimenison as G) // line 1604
            if(iCol < N_COLS_I) // line 1605
            { // line 1606
                    if(N_COLS_I > 1) // line 1607
                    { // line 1608
                        shI(ROW_IDX_I, iCol) = // line 1609
                        (ROW_IDX_I != iCol) ? cuGet<TComplexCompute32>(0) : cuGet<TComplexCompute32>(1); // line 1610
                    } // line 1611
                    else // line 1612
                    { // line 1613
                        shI(ROW_IDX_I, iCol) = cuGet<TComplexCompute32>(1); // line 1614
                    } // line 1615
// line 1616
            } // line 1617
        } // line 1618
// line 1619
        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW); // line 1620
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx); // line 1621
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M); // line 1622
// line 1623
        // Wait for matrix G computation to finish, before using it in computation of Ginv // line 1624
        thisThrdBlk.sync(); // line 1625
// line 1626
        //--------------------------------------------------------------------------------------------------- // line 1627
        // Stage3: Perform joint LU factorization // line 1628
        // A = [ G | I | M ] -> [ U | Linv | F ] // line 1629
        // where U = L\G, Linv = L\I, F = L\M // line 1630
// line 1631
        // eq_mmse_coef_comp_high_mimo_kernel_v2: thread block size == # of columns of augmented matrix // line 1632
        // (thread block size = row length of augmented matrix = (2*N_LAYERS + N_BS_ANTS)). // line 1633
        // Thus no benefit in using the parallel version of factorization algorithm (for sub-matrix updates) // line 1634
        // if (threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) { // line 1635
        //     printf("shA[0, %d]={%f, %f}\n", threadIdx.x, (float)shA(0, threadIdx.x).x, (float)shA(0, threadIdx.x).y); // line 1636
        // } // line 1637
        // if (threadIdx.x<64 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) { // line 1638
        //     printf("shM[0, %d]={%f, %f}\n", threadIdx.x, (float)shM(0, threadIdx.x).x, (float)shM(0, threadIdx.x).y); // line 1639
        // } // line 1640
        luFactorizeIter<TCompute32, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1641
        // if (threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) { // line 1642
        //     printf("shA[0, %d]={%f, %f}\n", threadIdx.x, (float)shA(0, threadIdx.x).x, (float)shA(0, threadIdx.x).y); // line 1643
        // } // line 1644
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1645
        // luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 1646
// line 1647
        //--------------------------------------------------------------------------------------------------- // line 1648
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse // line 1649
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C // line 1650
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F // line 1651
// line 1652
        backSub<TCompute32, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA); // line 1653
// line 1654
        //-------------------------------------------------------------------------------------------------------- // line 1655
        // Stage5: Write the results (Ree and C) into device memory // line 1656
// line 1657
#pragma unroll // line 1658
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i) // line 1659
        { // line 1660
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C; // line 1661
// line 1662
            // All threads may not participate in the last iteration // line 1663
            if(iCol < N_COLS_C) // line 1664
            { // line 1665
                // Compute bias correction factor lambda and apply to coefficients // line 1666
                // TCompute32 lambda = cuGet<TCompute32>(1) / (cuGet<TCompute32>(1) - type_convert<TCompute32>(cuReal(shRee(ROW_IDX_C, ROW_IDX_C)))); // line 1667
                TCompute32 one = cuGet<TCompute32>(1); // line 1668
                TCompute32 lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT); // line 1669
                TCompute32 realRee = type_convert<TCompute32>(cuReal(shRee(ROW_IDX_C, ROW_IDX_C))); // line 1670
                if(realRee < one) // line 1671
                { // line 1672
                    lambda = one / (one - realRee); // line 1673
                } // line 1674
// line 1675
                if(lambda > static_cast<TCompute32>(MAX_BIAS_LIMIT)) // line 1676
                { // line 1677
                    lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT); // line 1678
                } // line 1679
// line 1680
                tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) = // line 1681
                    type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda); // line 1682
            } // line 1683
        } // line 1684
// line 1685
        if(THREAD_X_IDX < N_ROWS_REE) // line 1686
        { // line 1687
            // Compute ReeInv while applying bias correction // line 1688
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1); // line 1689
            TCompute32 ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX)); // line 1690
            TCompute32 one    = cuGet<TCompute>(1); // line 1691
            TCompute32 lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT); // line 1692
// line 1693
            if( ree < one) // line 1694
            { // line 1695
                lambda = one / (one - ree); // line 1696
            } // line 1697
// line 1698
            if(lambda > static_cast<TCompute32>(MAX_BIAS_LIMIT)) // line 1699
            { // line 1700
                lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT); // line 1701
            } // line 1702
// line 1703
            TCompute32 reeInv = one / (lambda * ree); // line 1704
// line 1705
            // saturate error precision // line 1706
            if(reeInv > static_cast<TCompute32>(MAX_ERROR_PRECISION)) // line 1707
                reeInv = static_cast<TCompute32>(MAX_ERROR_PRECISION); // line 1708
// line 1709
            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 1710
        } // line 1711
// line 1712
#ifdef ENABLE_DEBUG // line 1713
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y); // line 1714
#endif // line 1715
        // thisThrdBlk.sync(); // line 1716
        // currIdx ^= 1; // line 1717
    } // line 1718
} // line 1719
// line 1720
#ifndef FAST_COMPILE // line 1721
template <typename TStorageIn, // line 1722
          typename TStorageOut, // line 1723
          typename TCompute, // line 1724
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix) // line 1725
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix) // line 1726
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block // line 1727
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 1728
__global__ void // line 1729
eqMmseCoefCompHighMimoKernel(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr) // line 1730
{ // line 1731
  // Only for 64 ants // line 1732
    if (N_BS_ANTS == 64) // line 1733
    { // line 1734
        eqMmseCoefCompHighMimoKernel_v3<TStorageIn, // line 1735
                                        TStorageOut, // line 1736
                                        TCompute, // line 1737
                                        N_BS_ANTS, // line 1738
                                        N_LAYERS, // line 1739
                                        N_THRD_BLK_TONES, // line 1740
                                        N_TONES_PER_ITER>(pStatDescr, dynDescr); // line 1741
    } // line 1742
    else // line 1743
    // v1 has a better memory BW utilization (85% v1 vs 71% v2) but 4us (58us vs 62us) slower for 100MHz (273PRB) usecase // line 1744
#if(EQ_COEF_COMP_H_MIMO_VER == 1) // line 1745
  { // line 1746
    eqMmseCoefCompHighMimoKernel_v1<TStorageIn, // line 1747
                                    TStorageOut, // line 1748
                                    TCompute, // line 1749
                                    N_BS_ANTS, // line 1750
                                    N_LAYERS, // line 1751
                                    N_THRD_BLK_TONES, // line 1752
                                    N_TONES_PER_ITER>(pStatDescr, dynDescr); // line 1753
  } // line 1754
#elif(EQ_COEF_COMP_H_MIMO_VER == 2) // line 1755
  { // line 1756
    eqMmseCoefCompHighMimoKernel_v2<TStorageIn, // line 1757
                                    TStorageOut, // line 1758
                                    TCompute, // line 1759
                                    N_BS_ANTS, // line 1760
                                    N_LAYERS, // line 1761
                                    N_THRD_BLK_TONES, // line 1762
                                    N_TONES_PER_ITER>(pStatDescr, dynDescr); // line 1763
  } // line 1764
#endif // line 1765
} // line 1766
// line 1767
// Equalization kernel for massive MIMO // line 1768
// {N_LAYERS, N_BS_ANTS} = {16,64} // line 1769
// Inputs and outputs assumed to be column major // line 1770
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER) // line 1771
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb) // line 1772
template <typename TStorageIn, // line 1773
          typename TStorageOut, // line 1774
          typename TCompute, // line 1775
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)  // used in block_3D(). // used for too many instances requireing constant expressions. // line 1776
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix) // line 1777
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block // line 1778
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 1779
// line 1780
__global__ void // line 1781
eqMmseCoefCompMassiveMimoKernel_v1(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr) // line 1782
{ // line 1783
    // Early exit check // line 1784
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 1785
    // processed by this thread block does not exist in the UE group // line 1786
    const uint32_t PRB_IDX = blockIdx.y; // line 1787
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];     // line 1788
// line 1789
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 1790
// line 1791
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 1792
    if(PRB_IDX >= nPrb) return; // line 1793
// line 1794
    //-------------------------------------------------------------------------------------------------------- // line 1795
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 1796
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 1797
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 1798
// line 1799
    // clang-format off // line 1800
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides      );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 1801
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides);// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 1802
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides      );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 1803
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides       ); // line 1804
    // clang-format on // line 1805
// line 1806
    // set diagonal regularizer: // line 1807
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false; // line 1808
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER; // line 1809
// line 1810
    // H is channel matrix // line 1811
    // G is the enhanced Gram matrix // line 1812
    // A is the augmented matrix, A = [ G | I | M ] // line 1813
// line 1814
    //-------------------------------------------------------------------------------------------------------- // line 1815
    // Dimensions // line 1816
// line 1817
    // H  : Channel matrix // line 1818
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 1819
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 1820
// line 1821
    // M  : Intermediate matrix, M = H'*RwwInv // line 1822
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS // line 1823
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS // line 1824
// line 1825
    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx) // line 1826
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 1827
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 1828
// line 1829
    // U  : Upper triangular matrix // line 1830
    constexpr uint32_t N_ROWS_U = N_ROWS_G; // line 1831
    constexpr uint32_t N_COLS_U = N_COLS_G; // line 1832
// line 1833
    // I  : Identity matrix, I = G*Ginv // line 1834
    constexpr uint32_t N_ROWS_I = N_ROWS_G; // line 1835
    constexpr uint32_t N_COLS_I = N_COLS_G; // line 1836
// line 1837
    // Ree: Residual error covariance matrix, Ree = Ginv // line 1838
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 1839
    // constexpr uint32_t N_COLS_REE = N_COLS_G; // line 1840
// line 1841
    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M // line 1842
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 1843
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 1844
// line 1845
    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ] // line 1846
    constexpr uint32_t N_ROWS_A = N_ROWS_G; // line 1847
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M; // line 1848
// line 1849
    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix // line 1850
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the // line 1851
    // unknowns being solved for) // line 1852
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U; // line 1853
// line 1854
    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER; // line 1855
// line 1856
    constexpr uint32_t N_INST = 1; // buffering for pipelining // line 1857
// line 1858
    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin // line 1859
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y // line 1860
// line 1861
    const uint32_t N_COLS_M_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_M; // line 1862
    const uint32_t N_ITER_TO_COMPUTE_M       = div_round_up(N_COLS_M, N_COLS_M_COMPUTE_PER_ITER); // line 1863
// line 1864
    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G; // line 1865
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER); // line 1866
// line 1867
    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C; // line 1868
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER); // line 1869
// line 1870
    // Reciprocal of symbol energy // line 1871
    const TCompute ES_INV = cuGet<TCompute>(1); // line 1872
// line 1873
    //-------------------------------------------------------------------------------------------------------- // line 1874
    // Compute indices used for element access // line 1875
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 1876
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x; // line 1877
// line 1878
    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 1879
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 1880
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES); // line 1881
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET; // line 1882
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 1883
// line 1884
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 1885
// line 1886
    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW; // line 1887
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements) // line 1888
// line 1889
    // const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H; // line 1890
    // const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H; // line 1891
// line 1892
    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I; // line 1893
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I; // line 1894
// line 1895
    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M; // line 1896
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M; // line 1897
// line 1898
    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G; // line 1899
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements) // line 1900
// line 1901
    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE; // line 1902
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements) // line 1903
// line 1904
    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C; // line 1905
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C; // line 1906
// line 1907
    //-------------------------------------------------------------------------------------------------------- // line 1908
    // Shared memory allocation // line 1909
    // H[N_TONES_PER_ITER*N_INST] // line 1910
// line 1911
    // Shared memory contents as processing progresses: // line 1912
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ] // line 1913
// line 1914
    constexpr uint32_t N_SMEM_ELEMS =  // line 1915
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts // line 1916
         (N_ROWS_A + 1) * N_COLS_A) * // line 1917
        N_TONES_PER_ITER; // line 1918
// line 1919
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 1920
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 1921
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 1922
// line 1923
    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS]; // line 1924
// line 1925
#if 0 // line 1926
    constexpr uint32_t SMEM_START_OFFSET_RWW = 0; // line 1927
// line 1928
    block_2D<TComplexCompute*, N_ROWS_RWW + 1, N_COLS_RWW> shRwwInv(&smemBlk[SMEM_START_OFFSET_RWW]); // line 1929
// line 1930
    constexpr uint32_t SMEM_START_OFFSET_H_BLK = SMEM_START_OFFSET_RWW + shRwwInv.num_elem(); // line 1931
    const uint32_t     SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST; // line 1932
#endif // line 1933
    constexpr uint32_t SMEM_START_OFFSET_H_BLK = 0; // line 1934
    const uint32_t     SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST; // line 1935
// line 1936
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 1937
// line 1938
    constexpr uint32_t SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem(); // line 1939
    const uint32_t     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 1940
// line 1941
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]); // line 1942
// line 1943
    // SMEM overlay: A with [ G | I | M ] // line 1944
    const uint32_t SMEM_START_OFFSET_G = SMEM_START_OFFSET_A; // line 1945
// line 1946
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]); // line 1947
// line 1948
    const uint32_t SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem(); // line 1949
// line 1950
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> // line 1951
        shI(&smemBlk[SMEM_START_OFFSET_I]); // line 1952
// line 1953
    const uint32_t SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 1954
// line 1955
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> // line 1956
        shM(&smemBlk[SMEM_START_OFFSET_M]); // line 1957
// line 1958
    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M // line 1959
    auto& shU    = shG; // line 1960
    auto& shLinv = shI; // line 1961
    auto& shF    = shM; // line 1962
// line 1963
    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F // line 1964
    // (i.e. results are stored inplace) // line 1965
    auto& shRee = shLinv; // line 1966
    auto& shC   = shF; // line 1967
// line 1968
    //-------------------------------------------------------------------------------------------------------- // line 1969
    // Stage1: Load inputs // line 1970
    thread_block const& thisThrdBlk = this_thread_block(); // line 1971
// line 1972
#ifdef ENABLE_DEBUG // line 1973
    if(0 != blockIdx.x) return; // line 1974
#endif // line 1975
// line 1976
    // Prologue // line 1977
    // Prefetch H for first iteration // line 1978
    uint32_t f       = 0; // line 1979
    uint32_t currIdx = 0; // line 1980
// line 1981
    const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 1982
    const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 1983
// line 1984
    block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_H, N_COLS_H> srcH(tH.addr + tH.offset(0, 0, ABS_FREQ_IDX, chEqTimeInstIdx)); // line 1985
    block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H>                                  dstH(&shH(0, 0, currIdx)); // line 1986
    cmplxMatLoad<TStorageIn, TCompute, N_ROWS_H, N_COLS_H>(thisThrdBlk, srcH, dstH); // line 1987
// line 1988
    for(int32_t f = 0; f < N_ITER; ++f) // line 1989
    { // line 1990
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER); // line 1991
        //const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 1992
// line 1993
        // A thread can process elements different from what it loaded, so wait for all threads in the thread block // line 1994
        // to complete // line 1995
        thisThrdBlk.sync(); // line 1996
// line 1997
        // Prefetch H for next iteration // line 1998
        if(f < (N_ITER - 1)) // line 1999
        { // line 2000
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER); // line 2001
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX; // line 2002
// line 2003
            block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_H, N_COLS_H> srcH(tH.addr + tH.offset(0, 0, NXT_ABS_FREQ_IDX, chEqTimeInstIdx)); // line 2004
            block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H>                                  dstH(&shH(0, 0, currIdx ^ 1)); // line 2005
            cmplxMatLoad<TStorageIn, TCompute, N_ROWS_H, N_COLS_H>(thisThrdBlk, srcH, dstH); // line 2006
        } // line 2007
// line 2008
        //--------------------------------------------------------------------------------------------------- // line 2009
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx)) // line 2010
// line 2011
        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS // line 2012
#pragma unroll // line 2013
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_M; ++i) // line 2014
        { // line 2015
            uint32_t iCol = i * N_COLS_M_COMPUTE_PER_ITER + COL_IDX_M; // line 2016
            // All threads may not participate in the last iteration // line 2017
            if((ROW_IDX_M < N_ROWS_M) && (iCol < N_COLS_M)) // line 2018
            { // line 2019
                TComplexCompute prod{}; // line 2020
// line 2021
                // Compute H'*inv(Rww) // line 2022
#pragma unroll // line 2023
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem) // line 2024
                { // line 2025
                    prod += cuConj(shH(elem, ROW_IDX_M, currIdx)) * invDiagReg; // line 2026
                } // line 2027
                shM(ROW_IDX_M, iCol) = prod; // line 2028
// line 2029
#ifdef ENABLE_DEBUG // line 2030
                printf("M[%d][%d] = %f+j%f\n", ROW_IDX_M, iCol, shM(ROW_IDX_M, iCol).x, shM(ROW_IDX_M, iCol).y); // line 2031
#endif // line 2032
            } // line 2033
        } // line 2034
// line 2035
        // Wait for matrix M computation to finish, before using it in computation of G // line 2036
        thisThrdBlk.sync(); // line 2037
// line 2038
        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW); // line 2039
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx); // line 2040
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M); // line 2041
// line 2042
        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS // line 2043
#pragma unroll // line 2044
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i) // line 2045
        { // line 2046
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G; // line 2047
// line 2048
            // All threads may not participate in the last iteration // line 2049
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G)) // line 2050
            { // line 2051
                TComplexCompute G{}; // line 2052
// line 2053
#pragma unroll // line 2054
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem) // line 2055
                { // line 2056
                    G = cuCma(shM(ROW_IDX_G, elem), shH(elem, iCol, currIdx), G); // line 2057
                } // line 2058
// line 2059
                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity // line 2060
                if(ROW_IDX_G == iCol) // line 2061
                { // line 2062
                    G += ES_INV; // line 2063
                } // line 2064
                shG(ROW_IDX_G, iCol) = G; // line 2065
// line 2066
#ifdef ENABLE_DEBUG // line 2067
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y); // line 2068
#endif // line 2069
// line 2070
                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) = // line 2071
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol)); // line 2072
            } // line 2073
// line 2074
            // Initialize matrix I (which has the same dimenison as G) // line 2075
            if(iCol < N_COLS_I) // line 2076
            { // line 2077
                shI(ROW_IDX_I, iCol) = // line 2078
                    (ROW_IDX_I != iCol) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1); // line 2079
            } // line 2080
        } // line 2081
// line 2082
        // Wait for matrix G computation to finish, before using it in computation of Ginv // line 2083
        thisThrdBlk.sync(); // line 2084
// line 2085
#ifdef ENABLE_DEBUG // line 2086
        // A0 // line 2087
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 2088
        { // line 2089
            if(THREAD_X_IDX < N_COLS_A) // line 2090
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 2091
        } // line 2092
#endif // line 2093
// line 2094
        //--------------------------------------------------------------------------------------------------- // line 2095
        // Stage3: Perform joint LU factorization // line 2096
        // A = [ G | I | M ] -> [ U | Linv | F ] // line 2097
        // where U = L\G, Linv = L\I, F = L\M // line 2098
// line 2099
        // eq_mmse_coef_comp_massive_mimo_kernel_v1: thread block size >> # of columns of augmented matrix // line 2100
        // (i.e. (N_LAYERS * N_LAYERS) >> (2*N_LAYERS + N_BS_ANTS)). Thus use parallel version of the // line 2101
        // factorization algorithm to cut down iteration count and increase active threads during sub-matrix // line 2102
        // updates // line 2103
        // luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 2104
        luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA); // line 2105
#ifdef ENABLE_DEBUG // line 2106
        // A1 // line 2107
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 2108
        { // line 2109
            if(THREAD_X_IDX < N_COLS_A) // line 2110
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 2111
        } // line 2112
#endif // line 2113
// line 2114
        //--------------------------------------------------------------------------------------------------- // line 2115
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse // line 2116
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C // line 2117
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F // line 2118
// line 2119
        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA); // line 2120
#ifdef ENABLE_DEBUG // line 2121
        // A2 // line 2122
        for(uint32_t i = 0; i < N_ROWS_A; ++i) // line 2123
        { // line 2124
            if(THREAD_X_IDX < N_COLS_A) // line 2125
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX)); // line 2126
        } // line 2127
#endif // line 2128
// line 2129
        //-------------------------------------------------------------------------------------------------------- // line 2130
        // Stage5: Write the results (Ree and C) into device memory // line 2131
#pragma unroll // line 2132
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i) // line 2133
        { // line 2134
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C; // line 2135
// line 2136
            // All threads may not participate in the last iteration // line 2137
            if(iCol < N_COLS_C) // line 2138
            { // line 2139
                // Compute bias correction factor lambda and apply to coefficients // line 2140
                // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C))); // line 2141
                TCompute one = cuGet<TCompute>(1); // line 2142
                TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2143
                TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C)); // line 2144
                if(realRee < one) // line 2145
                { // line 2146
                    lambda = one / (one - realRee); // line 2147
                } // line 2148
// line 2149
                if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 2150
                { // line 2151
                    lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2152
                } // line 2153
// line 2154
                tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) = // line 2155
                    type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda); // line 2156
            } // line 2157
        } // line 2158
// line 2159
        if(THREAD_X_IDX < N_ROWS_REE) // line 2160
        { // line 2161
            // Compute ReeInv while applying bias correction // line 2162
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1); // line 2163
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX)); // line 2164
            TCompute one    = cuGet<TCompute>(1); // line 2165
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2166
// line 2167
            if( ree < one) // line 2168
            { // line 2169
                lambda = one / (one - ree); // line 2170
            } // line 2171
// line 2172
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 2173
            { // line 2174
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2175
            } // line 2176
// line 2177
            TCompute reeInv = one / (lambda * ree); // line 2178
// line 2179
            // saturate error precision // line 2180
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION)) // line 2181
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION); // line 2182
// line 2183
            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 2184
        } // line 2185
// line 2186
#ifdef ENABLE_DEBUG // line 2187
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y); // line 2188
#endif // line 2189
        currIdx ^= 1; // line 2190
    } // line 2191
} // line 2192
#endif // line 2193
// line 2194
// Equalizer coefficient compute kernel for low order MIMO per PRB // line 2195
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8} // line 2196
// Inputs and outputs assumed to be column major // line 2197
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8 // line 2198
//           N_FREQ_BINS_PER_ITER = 4 // line 2199
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains: // line 2200
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4 // line 2201
// dimGrid : Nprb // line 2202
template <typename TStorageIn, // line 2203
          typename TStorageOut, // line 2204
          typename TCompute, // line 2205
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix) // line 2206
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix)  // used for static shared allocation // line 2207
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 2208
__device__ void // line 2209
eqLegacyMmseCoefCompLowMimoKernel(const puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr, typename complex_from_scalar<TCompute>::type *smemBlk) // line 2210
{ // line 2211
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n", // line 2212
                           __PRETTY_FUNCTION__, // line 2213
                           gridDim.x, gridDim.y, gridDim.z, // line 2214
                           blockDim.x, blockDim.y, blockDim.z, // line 2215
                           N_BS_ANTS, // line 2216
                           N_LAYERS, // line 2217
                           N_FREQ_BINS_PER_ITER); // line 2218
// line 2219
    // Early exit check // line 2220
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 2221
    // processed by this thread block does not exist in the UE group // line 2222
    const uint32_t PRB_IDX = blockIdx.x; // line 2223
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y]; // line 2224
// line 2225
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 2226
// line 2227
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 2228
    if(PRB_IDX >= nPrb) return; // line 2229
// line 2230
    //-------------------------------------------------------------------------------------------------------- // line 2231
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 2232
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 2233
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 2234
// line 2235
    // clang-format off // line 2236
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 2237
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 2238
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 2239
    tensor_ref<const TComplexStorageIn> tCfoEst    (drvdUeGrpPrms.tInfoCfoEst.pAddr     , drvdUeGrpPrms.tInfoCfoEst.strides    ); // (MAX_ND_SUPPORTED, N_LAYERS) // line 2240
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    ); // line 2241
    // clang-format on // line 2242
// line 2243
    // set diagonal regularizer: // line 2244
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false; // line 2245
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER; // line 2246
// line 2247
    uint8_t* dmrsSymLoc = drvdUeGrpPrms.dmrsSymLoc; // line 2248
// line 2249
    //-------------------------------------------------------------------------------------------------------- // line 2250
    // Dimensions // line 2251
// line 2252
    // H  : Channel matrix // line 2253
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 2254
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 2255
// line 2256
    // M  : Intermediate matrix, M = H'*RwwInv // line 2257
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS // line 2258
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS // line 2259
// line 2260
    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx) // line 2261
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 2262
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 2263
// line 2264
    // DU : Upper Triangular + Diagonal matrix in G = U'*(D*U) // line 2265
    // constexpr uint32_t N_ROWS_DU = N_ROWS_G; // line 2266
    // constexpr uint32_t N_COLS_DU = N_COLS_G; // line 2267
// line 2268
    // Ree: Residual error covariance matrix, Ree = GInv // line 2269
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 2270
    constexpr uint32_t N_COLS_REE = N_COLS_G; // line 2271
// line 2272
    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M // line 2273
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 2274
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 2275
// line 2276
    // I  : Identity matrix, I = G*GInv // line 2277
    constexpr uint32_t N_ROWS_I = N_ROWS_G; // line 2278
    constexpr uint32_t N_COLS_I = N_COLS_G; // line 2279
// line 2280
    // J  : Intermediate matrix used in Ree = GInv computation, J = D*U*GInv // line 2281
    // constexpr uint32_t N_ROWS_J = N_ROWS_DU; // line 2282
    // constexpr uint32_t N_COLS_J = N_COLS_G; // line 2283
// line 2284
    // K  : Intermediate matrix used in C (MMSE coefficients) computation, K = D*U*C // line 2285
    // constexpr uint32_t N_ROWS_K = N_ROWS_DU; // line 2286
    // constexpr uint32_t N_COLS_K = N_COLS_C; // line 2287
// line 2288
    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C] // line 2289
    constexpr uint32_t N_ROWS_A = N_ROWS_I; // line 2290
    constexpr uint32_t N_COLS_A = N_COLS_I + N_COLS_M; // line 2291
// line 2292
    // Need to compute: // line 2293
    // Residual error covariance matrix Ree = GInv and // line 2294
    // MMSE coefficients C = Ree*H'*RwwInv = Ree*M // line 2295
// line 2296
    // a. Factorize G = U'*D*U (transforms G to DU) // line 2297
// line 2298
    // G*GInv = I => U'*D*U*GInv = I // line 2299
    // C = Ree*M = GInv*M => G*C = M => U'*D*U*C = M // line 2300
// line 2301
    // concatenating the two problems: // line 2302
    // U'*D*U*[GInv | C] = [I | M] // line 2303
// line 2304
    // Set D*U*GInv = J, D*U*C = K // line 2305
    // b. Forward substitution : U'*[J    | K] = [I | M], solve for J and K // line 2306
    // c. Backward substitution: DU*[GInv | C] = [J | K], solve for GInv and C // line 2307
// line 2308
    // const uint32_t N_THREADS_X = blockDim.x; // line 2309
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_FREQ_BINS_PER_ITER == blockDim.y // line 2310
// line 2311
    static_assert(N_LAYERS <= N_BS_ANTS, "Recevied layer count should atmost equal base station antenna count"); // line 2312
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_FREQ_BINS_PER_ITER), "Number of freq bins processed per iter must be a multiple of PRB size"); // line 2313
    constexpr uint32_t N_ITER_PER_PRB = CUPHY_N_TONES_PER_PRB / N_FREQ_BINS_PER_ITER; // line 2314
// line 2315
    // Reciprocal of symbol energy // line 2316
    const TCompute ES_INV = cuGet<TCompute>(1); // line 2317
// line 2318
    //-------------------------------------------------------------------------------------------------------- // line 2319
    // Compute indices used for element access // line 2320
    const uint32_t THREAD_X_IDX = threadIdx.x; // line 2321
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x; // line 2322
// line 2323
    // There are N_FREQ_BINS_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 2324
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 2325
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 2326
// line 2327
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 2328
// line 2329
    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW; // line 2330
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements) // line 2331
// line 2332
    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H; // line 2333
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H; // line 2334
// line 2335
    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I; // line 2336
    const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I; // line 2337
// line 2338
    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M; // line 2339
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M; // line 2340
// line 2341
    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G; // line 2342
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements) // line 2343
// line 2344
    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE; // line 2345
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements) // line 2346
// line 2347
    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C; // line 2348
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C; // line 2349
// line 2350
    //-------------------------------------------------------------------------------------------------------- // line 2351
    // Shared memory allocation // line 2352
// line 2353
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 2354
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 2355
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 2356
// line 2357
    // H overlays C (note: while H and C both have the same size they have different dimensions. Since // line 2358
    // N_COLS_C > N_COLS_H, padding the rows of C by 1 makes C bigger overall, thus H start is aligned to C // line 2359
    // start boundary and not vice-versa) // line 2360
    constexpr uint32_t                                                        SMEM_START_OFFSET_C_BLK = 0; // line 2361
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, CUPHY_N_TONES_PER_PRB> shMemBlkC(&smemBlk[SMEM_START_OFFSET_C_BLK]); // line 2362
// line 2363
    constexpr uint32_t                                     SMEM_START_OFFSET_REE_DIAG_BLK = SMEM_START_OFFSET_C_BLK + shMemBlkC.num_elem(); // line 2364
    block_2D<TCompute*, N_ROWS_REE, CUPHY_N_TONES_PER_PRB> shMemBlkReeDiag(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_REE_DIAG_BLK])); // line 2365
// line 2366
    const uint32_t                SMEM_START_OFFSET_DINV_BLK = SMEM_START_OFFSET_REE_DIAG_BLK + shMemBlkReeDiag.num_elem(); // line 2367
    const uint32_t                SMEM_START_OFFSET_DINV     = SMEM_START_OFFSET_DINV_BLK + THRD_GRP_FREQ_OFFSET * N_LAYERS; // line 2368
    block_1D<TCompute*, N_LAYERS> shDInv(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_DINV])); // line 2369
// line 2370
    const uint32_t                                     SMEM_START_OFFSET_G_BLK = SMEM_START_OFFSET_DINV_BLK + N_FREQ_BINS_PER_ITER * shDInv.num_elem(); // line 2371
    const uint32_t                                     SMEM_START_OFFSET_G     = SMEM_START_OFFSET_G_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_G + 1) * N_COLS_G; // line 2372
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]); // line 2373
// line 2374
    const uint32_t                                     SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_G_BLK + N_FREQ_BINS_PER_ITER * shG.num_elem(); // line 2375
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 2376
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]); // line 2377
// line 2378
    // I and M overlay on A // line 2379
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_A; // line 2380
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]); // line 2381
// line 2382
    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 2383
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]); // line 2384
// line 2385
    // SMEM overlays // line 2386
    auto& shDU = shG; // G and DU have the same dimension // line 2387
// line 2388
    bool     enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection) ? true : false; // line 2389
    uint8_t* pUeGrpLayerToUeIdx  = drvdUeGrpPrms.ueGrpLayerToUeIdx;     // line 2390
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen; // line 2391
// line 2392
    // Overlays on A: A = [I | M] -> [J | K] -> [Ree | C] // line 2393
    // I, J and Ree have the same dimension and are overlaid // line 2394
    // M, K and C have the same dimension and are overlaid // line 2395
    // auto& shJ   = shI; // line 2396
    // auto& shRee = shJ; // line 2397
// line 2398
    // auto& shK   = shM; // line 2399
    // auto& shC   = shK; // line 2400
// line 2401
    thread_block const& thisThrdBlk = this_thread_block(); // line 2402
// line 2403
#ifdef ENABLE_DEBUG // line 2404
    if(0 != blockIdx.x) return; // line 2405
#endif // line 2406
// line 2407
// line 2408
#ifdef ENABLE_DEBUG // line 2409
     if((0 == blockIdx.x) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z)) // line 2410
     printf("%s\n grid = (%u %u %u) block = (%u %u %u) blockIdx.y %d UE_GRP_IDX %d hetCfgUeGrpMap[0] %d hetCfgUeGrpMap[1] %d hetCfgUeGrpMap[2] %d\n", __PRETTY_FUNCTION__, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, blockIdx.y, UE_GRP_IDX, dynDescr.hetCfgUeGrpMap[0], dynDescr.hetCfgUeGrpMap[1], dynDescr.hetCfgUeGrpMap[2]); // line 2411
// line 2412
     if((0 == blockIdx.x) && (0 == blockIdx.y) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z)) // line 2413
     { // line 2414
         printf("Addr: tH %lp tReeDiagInv %lp tCoef %lp\n", tH.addr, tReeDiagInv.addr, tCoef.addr); // line 2415
// line 2416
         printf("nPrb     : %d \n", nPrb); // line 2417
         printf("tH          : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<const TComplexStorageIn*>(tH.addr)     , tH.strides[0]         , tH.strides[1]         , tH.strides[2]         , tH.strides[3]         ); // line 2418
         printf("tReeDiagInv : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TStorageOut*>(tReeDiagInv.addr)        , tReeDiagInv.strides[0], tReeDiagInv.strides[1], tReeDiagInv.strides[2], tReeDiagInv.strides[3]); // line 2419
         printf("tCoef       : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TComplexStorageOut*>(tCoef.addr)       , tCoef.strides[0]      , tCoef.strides[1]      , tCoef.strides[2]      , tCoef.strides[3]      ); // line 2420
         // printf("tDbg    strides[0] %d strides[1] %d strides[2] %d\n", tDbg.strides[0], tDbg.strides[1], tDbg.strides[2]); // line 2421
     } // line 2422
#endif      // line 2423
// line 2424
    //-------------------------------------------------------------------------------------------------------- // line 2425
    // 1. Prefetch H into shared memory // line 2426
// line 2427
    // Read H for whole PRB in one burst. Each N_THREADS_X group of threads can read one H matrix // line 2428
#pragma unroll // line 2429
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 2430
    { // line 2431
        const uint32_t FREQ_IDX     = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 2432
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 2433
// line 2434
        // SMEM overlay, align H start to C start boundary // line 2435
        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C; // line 2436
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C; // line 2437
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 2438
// line 2439
        if(COL_IDX_H < N_COLS_H) // line 2440
        {              // line 2441
            // If needed, scale channel estimates by CFO correction // line 2442
            if(enableCfoCorrection && (chEqTimeInstIdx > 0)) // line 2443
            { // line 2444
                shH(ROW_IDX_H, COL_IDX_H) = // line 2445
                        cuCmul(type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx)), // line 2446
                        type_convert<TComplexCompute>(tCfoEst(dmrsSymLoc[chEqTimeInstIdx *dmrsMaxLen], pUeGrpLayerToUeIdx[COL_IDX_H]))); // line 2447
            } // line 2448
            else // line 2449
            { // line 2450
                shH(ROW_IDX_H, COL_IDX_H) = // line 2451
                    type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx)); // line 2452
            } // line 2453
// line 2454
            // tDbg(ROW_IDX_H,COL_IDX_H,ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H); // line 2455
#ifdef ENABLE_DEBUG // line 2456
            printf("H[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H).x, shH(ROW_IDX_H, COL_IDX_H).y); // line 2457
#endif // line 2458
        } // line 2459
    } // line 2460
// line 2461
    // Wait for loads to complete. Thread(s) processing an entry of H may not be the same ones loading // line 2462
    // it // line 2463
    __syncthreads(); // line 2464
// line 2465
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 2466
    { // line 2467
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 2468
// line 2469
        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C; // line 2470
        block_2D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C> shCRes(&smemBlk[SMEM_START_OFFSET_C]); // line 2471
// line 2472
        // SMEM overlay, align H start to C start boundary // line 2473
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C; // line 2474
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 2475
// line 2476
        //--------------------------------------------------------------------------------------------------- // line 2477
        // 2. Compute enhanced Gram matrix: G = (H'*RwwInv*H + RxxInv) // line 2478
// line 2479
// line 2480
// line 2481
        // Compute intermediate matrix M = H'*RwwInv // line 2482
        if(COL_IDX_M < N_COLS_M) // line 2483
        { // line 2484
            shM(ROW_IDX_M, COL_IDX_M) = cuConj(shH(COL_IDX_M, ROW_IDX_M)) * invDiagReg; // line 2485
        } // line 2486
// line 2487
        // Wait for matrix M computation to finish, before using it in computation of G // line 2488
        __syncthreads(); // line 2489
// line 2490
        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW); // line 2491
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H); // line 2492
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M); // line 2493
// line 2494
        // Compute G = (M*H + RxxInv) // line 2495
        if(COL_IDX_G < N_COLS_G) // line 2496
        { // line 2497
            TComplexCompute G = cuGet<TComplexCompute>(0); // line 2498
// line 2499
#pragma unroll // line 2500
            for(uint32_t i = 0; i < N_ROWS_H; ++i) // line 2501
            { // line 2502
                G = cuCma(shM(ROW_IDX_G, i), shH(i, COL_IDX_G), G); // line 2503
            } // line 2504
// line 2505
            if(ROW_IDX_G == COL_IDX_G) // line 2506
            { // line 2507
                G += ES_INV; // line 2508
            } // line 2509
            shG(ROW_IDX_G, COL_IDX_G) = G; // line 2510
// line 2511
#ifdef ENABLE_DEBUG // line 2512
            printf("After: M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y); // line 2513
            printf("G[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_G, COL_IDX_G, shG(ROW_IDX_G, COL_IDX_G).x, shG(ROW_IDX_G, COL_IDX_G).y); // line 2514
#endif // line 2515
// line 2516
            // tDbg(ROW_IDX_G,COL_IDX_G,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shG(ROW_IDX_G,COL_IDX_G); // line 2517
        } // line 2518
// line 2519
        // Wait for matrix G computation to finish, before using it in computation of GInv // line 2520
        __syncthreads(); // line 2521
// line 2522
        //----------------------------------------------------------------------------------------------- // line 2523
        // 3. Compute residual error covariance matrix Ree as the inverse of Gram matrix: GInv = Ree // line 2524
// line 2525
        // 3a. LDL factorization: G = U'*D*U // line 2526
        // Single threaded section (only N_FREQ_BINS_PER_ITER threads are active inside the if condition) // line 2527
// line 2528
        if(0 == THREAD_X_IDX) // line 2529
        { // line 2530
#pragma unroll // line 2531
            for(int32_t i = 0; i < N_LAYERS; ++i) // line 2532
            { // line 2533
                // compute ith diagonal entry of diagonal matrix D // line 2534
                TCompute sum1 = cuGet<TCompute>(0); // line 2535
                for(int32_t j = 0; j < i; ++j) // line 2536
                { // line 2537
                    sum1 += cuReal(shDU(j, j)) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i))); // line 2538
// line 2539
#ifdef ENABLE_DEBUG // line 2540
                    printf("FREQ_IDX %d Row %d Iter %d DU[%d][%d][%d] = %f+j%f, DU[%d][%d][%d] = %f+j%f, sum1 = %f\n", FREQ_IDX, i, j, FREQ_IDX, j, j, shDU(j, j).x, shDU(j, j).y, FREQ_IDX, j, i, shDU(j, i).x, shDU(j, i).y, sum1); // line 2541
#endif // line 2542
                } // line 2543
                shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1); // line 2544
                shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i)); // line 2545
// line 2546
                // tDbg(i,i,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shDU(i,i); // line 2547
// line 2548
#ifdef ENABLE_DEBUG // line 2549
                printf("DU[%d][%d][%d] = %f+j%f, DInv[%d] = %f\n", FREQ_IDX, i, i, shDU(i, i).x, shDU(i, i).y, i, shDInv(i)); // line 2550
#endif // line 2551
                // compute upper diagonal elements of ith row of matrix U (U is an upper triangular matrix) // line 2552
                for(int32_t j = i + 1; j < N_LAYERS; ++j) // line 2553
                { // line 2554
                    TComplexCompute sum2 = cuGet<TComplexCompute>(0); // line 2555
                    for(int32_t k = 0; k < i; ++k) // line 2556
                    { // line 2557
                        sum2 += cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k)); // line 2558
                    } // line 2559
                    shDU(i, j) = (shG(i, j) - sum2) * shDInv(i); // line 2560
// line 2561
                    // tDbg(i,j,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shDU(i,j); // line 2562
#ifdef ENABLE_DEBUG // line 2563
                    printf("FREQ_IDX %d Row %d Col %d DU[%d][%d][%d] = %f+j%f, sum2 = %f+j%f\n", FREQ_IDX, i, j, FREQ_IDX, i, j, shDU(i, j).x, shDU(i, j).y, sum2.x, sum2.y); // line 2564
#endif // line 2565
                } // line 2566
            } // line 2567
        } // line 2568
// line 2569
        if(COL_IDX_I < N_COLS_I) // line 2570
        { // line 2571
            shI(ROW_IDX_I, COL_IDX_I) = // line 2572
                (ROW_IDX_I != COL_IDX_I) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1); // line 2573
        } // line 2574
// line 2575
        // Wait for LDL factorization to complete // line 2576
        __syncthreads(); // line 2577
// line 2578
#ifdef ENABLE_DEBUG // line 2579
        for(int32_t i = 0; i < N_ROWS_A; ++i) // line 2580
        { // line 2581
            const uint32_t COL_IDX_A = THREAD_X_IDX; // line 2582
            if((COL_IDX_A < N_COLS_A) && (0 == FREQ_IDX)) printf("A[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_A, shA(i, COL_IDX_A).x, shA(i, COL_IDX_A).y); // line 2583
        } // line 2584
// line 2585
        if((COL_IDX_I < N_COLS_I) && (0 == FREQ_IDX)) printf("I[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_I, COL_IDX_I, shI(ROW_IDX_I, COL_IDX_I).x, shI(ROW_IDX_I, COL_IDX_I).y); // line 2586
        if((COL_IDX_M < N_COLS_M) && (0 == FREQ_IDX)) printf("M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y); // line 2587
#endif // line 2588
// line 2589
        // 3b. Forward substitution: U'*[J | K] = [I | M], solve for J, K // line 2590
        const uint32_t COL_IDX_A = THREAD_X_IDX; // line 2591
        if(COL_IDX_A < N_COLS_A) // line 2592
        { // line 2593
#pragma unroll // line 2594
            for(int32_t i = 0; i < N_LAYERS; ++i) // line 2595
            { // line 2596
                // Compute row i of intermediate matrices J, K // line 2597
                TComplexCompute sum = cuGet<TComplexCompute>(0); // line 2598
                for(int32_t j = 0; j < i; ++j) // line 2599
                { // line 2600
                    sum = cuCma(cuConj(shDU(j, i)) , shA(j, COL_IDX_A), sum); // line 2601
                } // line 2602
// line 2603
                shA(i, COL_IDX_A) = shA(i, COL_IDX_A) - sum; // line 2604
                // tDbg(i, COL_IDX_A, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A); // line 2605
            } // line 2606
        } // line 2607
// line 2608
        // Wait for Forward substitution to complete // line 2609
        __syncthreads(); // line 2610
// line 2611
        // 3c. Backward substitution: D*U*[GInv | C] = [J | K], solve for GInv, C // line 2612
        if(COL_IDX_A < N_COLS_A) // line 2613
        { // line 2614
#pragma unroll // line 2615
            for(int32_t i = N_LAYERS - 1; i >= 0; --i) // line 2616
            { // line 2617
                // Compute a row of intermediate matrices J, K // line 2618
                TComplexCompute sum = cuGet<TComplexCompute>(0); // line 2619
                for(int32_t j = i + 1; j < N_LAYERS; ++j) // line 2620
                { // line 2621
                    sum = cuCma(shA(j, COL_IDX_A), shDU(i, j), sum); // line 2622
                } // line 2623
// line 2624
                shA(i, COL_IDX_A) = (shA(i, COL_IDX_A) * shDInv(i)) - sum; // line 2625
                // tDbg(i, COL_IDX_A, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A); // line 2626
// line 2627
#ifdef ENABLE_DEBUG // line 2628
                printf("A[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_A, shA(i, COL_IDX_A).x, shA(i, COL_IDX_A).y); // line 2629
#endif // line 2630
// line 2631
                // Store results to be available for writes later // line 2632
                if((COL_IDX_A >= N_COLS_REE) && (COL_IDX_A < N_COLS_A)) // line 2633
                { // line 2634
                    const uint32_t COL_IDX_C_DERIVED = COL_IDX_A - N_COLS_REE; // line 2635
                    shCRes(i, COL_IDX_C_DERIVED)     = shA(i, COL_IDX_A); // line 2636
                    // tDbg(i, COL_IDX_C_DERIVED, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A);//  shCRes(i, COL_IDX_C_DERIVED); // line 2637
// line 2638
#ifdef ENABLE_DEBUG // line 2639
                    if((0 == blockIdx.x) && (4 == FREQ_IDX)) printf("C[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_C_DERIVED, shCRes(i, COL_IDX_C_DERIVED).x, shCRes(i, COL_IDX_C_DERIVED).y); // line 2640
#endif // line 2641
                } // line 2642
                if(COL_IDX_A == i) // line 2643
                { // line 2644
                    shMemBlkReeDiag(i, FREQ_IDX) = cuReal(shA(i, i)); // line 2645
                    // shMemBlkReeDiag(i, FREQ_IDX) = cuGet<TCompute>(1)/(cuReal(shA(i, i))); // line 2646
                    // tDbg(i, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx).x = shMemBlkReeDiag(i, FREQ_IDX); // line 2647
                    // tDbg(i, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx).y = 0; // line 2648
#ifdef ENABLE_DEBUG // line 2649
                    if((0 == blockIdx.x) && (4 == FREQ_IDX)) printf("ReeDiag[%d][%d] = %f\n", FREQ_IDX, i, shMemBlkReeDiag(i)); // line 2650
#endif // line 2651
                } // line 2652
            } // line 2653
        } // line 2654
// line 2655
        // Wait for Ree = GInv to be computed // line 2656
        __syncthreads(); // line 2657
    } // line 2658
// line 2659
    //-------------------------------------------------------------------------------------------------------- // line 2660
    // 5. Apply bias correction and write MMSE coefficients out to global memory // line 2661
// line 2662
    // Write C for whole PRB in one burst. Each N_THREADS_X group of threads can write one C matrix // line 2663
#pragma unroll // line 2664
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 2665
    { // line 2666
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 2667
// line 2668
        if(COL_IDX_C < N_COLS_C) // line 2669
        { // line 2670
            // Compute bias correction factor lambda and apply to coefficients // line 2671
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX)); // line 2672
            TCompute one = cuGet<TCompute>(1); // line 2673
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);; // line 2674
            if(shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX) < one) // line 2675
            { // line 2676
                lambda = one / (one - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX)); // line 2677
            } // line 2678
// line 2679
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 2680
            { // line 2681
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2682
            } // line 2683
// line 2684
            tCoef(COL_IDX_C, FREQ_IDX, ROW_IDX_C, PRB_IDX, chEqTimeInstIdx) = // line 2685
                type_convert<TComplexStorageOut>(shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX) * lambda); // line 2686
// line 2687
#ifdef ENABLE_DEBUG // line 2688
            printf("C[%d][%d][%d][%d] = %f+j%f\n", PRB_IDX, FREQ_IDX, ROW_IDX_C, COL_IDX_C, shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX).x, shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX).y); // line 2689
#endif // line 2690
        } // line 2691
        if(THREAD_X_IDX < N_ROWS_REE) // line 2692
        { // line 2693
            // Compute ReeInv while applying bias correction // line 2694
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1); // line 2695
            TCompute ree    = shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX); // line 2696
            TCompute one    = cuGet<TCompute>(1); // line 2697
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2698
// line 2699
            if( ree < one) // line 2700
            { // line 2701
                lambda = one / (one - ree); // line 2702
            } // line 2703
// line 2704
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 2705
            { // line 2706
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 2707
            } // line 2708
// line 2709
            TCompute reeInv = one / (lambda * ree); // line 2710
// line 2711
            // saturate error precision // line 2712
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION)) // line 2713
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION); // line 2714
// line 2715
            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 2716
            //drvdUeGrpPrms.noiseVarForDtx = CUPHY_NOISE_RATIO_LEGACYMMSE*CUPHY_NOISE_REGULARIZER; //used for DTX detection when MMSEIRC and noise-interference estimation are not applied // line 2717
        } // line 2718
    } // line 2719
// line 2720
    // thisThrdBlk.sync(); // line 2721
} // line 2722
// line 2723
template <typename TComplexCompute, // line 2724
          typename TCompute, // line 2725
          int N_LAYERS> __device__ __forceinline__ void // line 2726
computeLDL(block_2D<TComplexCompute*, N_LAYERS + 1, N_LAYERS>& shG,     // shG: Holds the input Hermitian matrix to be factorized // line 2727
           block_1D<TCompute*, N_LAYERS>&                      shDInv,  // shDInv: Stores the inverse of the diagonal elements of D for efficient scaling during factorization // line 2728
           const uint32_t                                     lane) // line 2729
{ // line 2730
    // shDU is in-place storage for the current Hermitian factorization; // line 2731
    // it holds both the unit upper triangular matrix (U) and diagonal D in an LDL^H factorization. // line 2732
    auto& shDU = shG; // line 2733
// line 2734
//    // fully sequential version ========================================== // line 2735
//     if(0 == lane) // line 2736
//     { // line 2737
// #pragma unroll // line 2738
//         for(int32_t i = 0; i < N_LAYERS; ++i) // line 2739
//         { // line 2740
//             // compute ith diagonal entry of diagonal matrix D // line 2741
//             TCompute sum1 = cuGet<TCompute>(0); // line 2742
//             for(int32_t j = 0; j < i; ++j) // line 2743
//             { // line 2744
//                 sum1 += cuReal(shDU(j, j) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i)))); // line 2745
//             } // line 2746
//             shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1); // line 2747
//             shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i)); // line 2748
// // line 2749
//             // compute upper diagonal elements of ith row of matrix U (U is an upper triangular matrix) // line 2750
//             for(int32_t j = i + 1; j < N_LAYERS; ++j) // line 2751
//             { // line 2752
//                 TComplexCompute sum2 = cuGet<TComplexCompute>(0); // line 2753
//                 for(int32_t k = 0; k < i; ++k) // line 2754
//                 { // line 2755
//                     sum2 += type_convert<TComplexCompute>(cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k))); // line 2756
//                 } // line 2757
//                 shDU(i, j) = (shG(i, j) - sum2) * shDInv(i); // line 2758
//             } // line 2759
//         } // line 2760
//     } // line 2761
//    //==================================================================== // line 2762
// line 2763
#pragma unroll // line 2764
    for (int i = 0; i < N_LAYERS; ++i) // line 2765
    { // line 2766
        // diagonal // line 2767
        if (lane == 0) // line 2768
        { // line 2769
            TCompute sum1 = cuGet<TCompute>(0); // line 2770
#pragma unroll // line 2771
            for (int j = 0; j < i; ++j) // line 2772
            { // line 2773
                sum1 += cuReal(shDU(j, j) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i)))); // line 2774
            } // line 2775
            shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1); // line 2776
            shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i)); // line 2777
        } // line 2778
// line 2779
        __syncwarp(); // line 2780
// line 2781
        // upper row updates (multi-threaded) // line 2782
        const int numActiveLanes = N_LAYERS - (i + 1); // line 2783
// line 2784
        if (lane < numActiveLanes) // line 2785
        { // line 2786
#pragma unroll 1 // line 2787
            for (int j = i + 1 + lane; j < int(N_LAYERS); j += numActiveLanes) // line 2788
            { // line 2789
                TComplexCompute sum2 = cuGet<TComplexCompute>(0); // line 2790
                for(int32_t k = 0; k < i; ++k) // line 2791
                { // line 2792
                    sum2 += type_convert<TComplexCompute>(cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k))); // line 2793
                } // line 2794
                shDU(i, j) = (shG(i, j) - sum2) * shDInv(i); // line 2795
            } // line 2796
        } // line 2797
// line 2798
        __syncwarp(); // finish row i before moving to i+1 // line 2799
    } // line 2800
// line 2801
} // line 2802
// line 2803
// Equalizer coefficient compute kernel for low order MIMO per PRB // line 2804
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8} // line 2805
// Inputs and outputs assumed to be column major // line 2806
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8 // line 2807
//           N_FREQ_BINS_PER_ITER = 4 // line 2808
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains: // line 2809
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4 // line 2810
// dimGrid : Nprb // line 2811
template <typename TStorageIn, // line 2812
          typename TStorageOut, // line 2813
          typename TCompute, // line 2814
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix) // line 2815
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix) // line 2816
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 2817
__device__ void // line 2818
eqMmseIrcCoefCompLowMimoKernel(const puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr, typename complex_from_scalar<TCompute>::type *smemBlk) // line 2819
{ // line 2820
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n", // line 2821
                           __PRETTY_FUNCTION__, // line 2822
                           gridDim.x, gridDim.y, gridDim.z, // line 2823
                           blockDim.x, blockDim.y, blockDim.z, // line 2824
                           N_BS_ANTS, // line 2825
                           N_LAYERS, // line 2826
                           N_FREQ_BINS_PER_ITER); // line 2827
// line 2828
    // Early exit check // line 2829
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 2830
    // processed by this thread block does not exist in the UE group // line 2831
    const uint32_t PRB_IDX = blockIdx.x; // line 2832
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y]; // line 2833
// line 2834
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 2835
// line 2836
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 2837
    if(PRB_IDX >= nPrb) return; // line 2838
// line 2839
    //-------------------------------------------------------------------------------------------------------- // line 2840
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 2841
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 2842
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 2843
// line 2844
    // clang-format off // line 2845
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH) // line 2846
    tensor_ref<const TComplexStorageIn> tLwwInv    (drvdUeGrpPrms.tInfoLwInv.pAddr      , drvdUeGrpPrms.tInfoLwInv.strides      );// (N_BS_ANTS, N_BS_ANTS, N_PRB) // line 2847
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH) // line 2848
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH) // line 2849
    tensor_ref<const TComplexStorageIn> tCfoEst    (drvdUeGrpPrms.tInfoCfoEst.pAddr     , drvdUeGrpPrms.tInfoCfoEst.strides    ); // (MAX_ND_SUPPORTED, N_LAYERS) // line 2850
    //tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    ); // line 2851
// line 2852
    // clang-format on // line 2853
// line 2854
    uint8_t* dmrsSymLoc = drvdUeGrpPrms.dmrsSymLoc; // line 2855
// line 2856
    //-------------------------------------------------------------------------------------------------------- // line 2857
    // Dimensions // line 2858
// line 2859
    // H  : Channel matrix // line 2860
    constexpr uint32_t N_ROWS_H = N_BS_ANTS; // line 2861
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 2862
// line 2863
    // LwwInv: Inverse cholesky factor of Noise-interference covariance matrix // line 2864
    constexpr uint32_t N_ROWS_LWW_INV = N_BS_ANTS; // line 2865
    constexpr uint32_t N_COLS_LWW_INV = N_BS_ANTS; // line 2866
// line 2867
    // N  : Intermediate matrix, N = LwwInv*H // line 2868
    constexpr uint32_t N_ROWS_N = N_BS_ANTS; // = N_ROWS_LWW_INV; // line 2869
    constexpr uint32_t N_COLS_N = N_LAYERS;  // = N_COLS_H; // line 2870
// line 2871
    // M  : Intermediate matrix, M = N'*LwwInv // line 2872
    constexpr uint32_t N_ROWS_M = N_LAYERS;         // = N_COLS_N; // line 2873
    constexpr uint32_t N_COLS_M = N_BS_ANTS;        // = N_COLS_LWW_INV; // line 2874
// line 2875
    // G  : Enhanced Gram matrix, G = N'*N + inv(Rxx) // line 2876
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 2877
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 2878
// line 2879
    // DU : Upper Triangular + Diagonal matrix in G = U'*(D*U) // line 2880
    // constexpr uint32_t N_ROWS_DU = N_ROWS_G; // line 2881
    // constexpr uint32_t N_COLS_DU = N_COLS_G; // line 2882
// line 2883
    // Ree: Residual error covariance matrix, Ree = GInv // line 2884
    constexpr uint32_t N_ROWS_REE = N_LAYERS; // = N_ROWS_G; // line 2885
    constexpr uint32_t N_COLS_REE = N_LAYERS; // = N_COLS_G; // line 2886
// line 2887
    // C  : MMSE coefficient matrix, C = Ree*N'*LwwInv = Ree*M // line 2888
    constexpr uint32_t N_ROWS_C = N_LAYERS;     // = N_ROWS_REE; // line 2889
    constexpr uint32_t N_COLS_C = N_BS_ANTS;    // = N_COLS_M; // line 2890
// line 2891
    // I  : Identity matrix, I = G*GInv // line 2892
    constexpr uint32_t N_ROWS_I = N_LAYERS; // = N_ROWS_G; // line 2893
    constexpr uint32_t N_COLS_I = N_LAYERS; // = N_COLS_G; // line 2894
// line 2895
    // J  : Intermediate matrix used in Ree = GInv computation, J = D*U*GInv // line 2896
    // constexpr uint32_t N_ROWS_J = N_ROWS_DU; // line 2897
    // constexpr uint32_t N_COLS_J = N_COLS_G; // line 2898
// line 2899
    // K  : Intermediate matrix used in C (MMSE coefficients) computation, K = D*U*C // line 2900
    // constexpr uint32_t N_ROWS_K = N_ROWS_DU; // line 2901
    // constexpr uint32_t N_COLS_K = N_COLS_C; // line 2902
// line 2903
    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C] // line 2904
    constexpr uint32_t N_ROWS_A = N_LAYERS;             // = N_ROWS_I; // line 2905
    constexpr uint32_t N_COLS_A = N_LAYERS + N_BS_ANTS; // = N_COLS_I + N_COLS_M; // line 2906
// line 2907
    // Need to compute: // line 2908
    // Residual error covariance matrix Ree = GInv and // line 2909
    // MMSE coefficients C = Ree*N'*LwwInv = Ree*M // line 2910
// line 2911
    // a. Factorize G = U'*D*U (transforms G to DU) // line 2912
// line 2913
    // G*GInv = I => U'*D*U*GInv = I // line 2914
    // C = Ree*M = GInv*M => G*C = M => U'*D*U*C = M // line 2915
// line 2916
    // concatenating the two problems: // line 2917
    // U'*D*U*[GInv | C] = [I | M] // line 2918
// line 2919
    // Set D*U*GInv = J, D*U*C = K // line 2920
    // b. Forward substitution : U'*[J    | K] = [I | M], solve for J and K // line 2921
    // c. Backward substitution: DU*[GInv | C] = [J | K], solve for GInv and C // line 2922
// line 2923
    // const uint32_t N_THREADS_X = blockDim.x; // line 2924
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_FREQ_BINS_PER_ITER == blockDim.y // line 2925
// line 2926
    static_assert(N_LAYERS <= N_BS_ANTS, "Received layer count should at most equal base station antenna count"); // line 2927
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_FREQ_BINS_PER_ITER), "Number of freq bins processed per iter must be a multiple of PRB size"); // line 2928
    constexpr uint32_t N_ITER_PER_PRB = CUPHY_N_TONES_PER_PRB / N_FREQ_BINS_PER_ITER; // line 2929
// line 2930
    // Reciprocal of symbol energy // line 2931
    const TCompute ES_INV = cuGet<TCompute>(1); // line 2932
// line 2933
    //-------------------------------------------------------------------------------------------------------- // line 2934
    // Compute indices used for element access // line 2935
    constexpr uint32_t N_THREADS_PER_FREQ_BIN = getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>(); // line 2936
    const uint32_t lane = threadIdx.x & 31;   // 0..31 // line 2937
// line 2938
    // There are N_FREQ_BINS_PER_ITER groups of threads with each group containing N_THREADS_X per group // line 2939
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y; // line 2940
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 2941
// line 2942
    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx; // line 2943
// line 2944
    // H overlays C (note: while H and C both have the same size they have different dimensions. Since // line 2945
    // N_COLS_C > N_COLS_H, padding the rows of C by 1 makes C bigger overall, thus H start is aligned to C // line 2946
    // start boundary and not vice-versa) // line 2947
    constexpr uint32_t                                                        SMEM_START_OFFSET_C_BLK = 0; // line 2948
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, CUPHY_N_TONES_PER_PRB> shMemBlkC(&smemBlk[SMEM_START_OFFSET_C_BLK]); // line 2949
// line 2950
    constexpr uint32_t                                     SMEM_START_OFFSET_REE_DIAG_BLK = SMEM_START_OFFSET_C_BLK + shMemBlkC.num_elem(); // line 2951
    block_2D<TCompute*, N_ROWS_REE, CUPHY_N_TONES_PER_PRB> shMemBlkReeDiag(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_REE_DIAG_BLK])); // line 2952
// line 2953
    // LwwInv shared across all frequency bins in PRB // line 2954
    constexpr uint32_t                                     SMEM_START_OFFSET_LWW_INV = SMEM_START_OFFSET_REE_DIAG_BLK + shMemBlkReeDiag.num_elem(); // line 2955
    block_2D<TComplexCompute*, N_ROWS_LWW_INV + 1, N_COLS_LWW_INV> shLwwInv(&smemBlk[SMEM_START_OFFSET_LWW_INV]); // line 2956
// line 2957
    const uint32_t                SMEM_START_OFFSET_DINV_BLK = SMEM_START_OFFSET_LWW_INV + shLwwInv.num_elem(); // line 2958
    const uint32_t                SMEM_START_OFFSET_DINV     = SMEM_START_OFFSET_DINV_BLK + THRD_GRP_FREQ_OFFSET * N_LAYERS; // line 2959
    block_1D<TCompute*, N_LAYERS> shDInv(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_DINV])); // line 2960
// line 2961
    const uint32_t                                     SMEM_START_OFFSET_G_BLK = SMEM_START_OFFSET_DINV_BLK + N_FREQ_BINS_PER_ITER * shDInv.num_elem(); // line 2962
    const uint32_t                                     SMEM_START_OFFSET_G     = SMEM_START_OFFSET_G_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_G + 1) * N_COLS_G; // line 2963
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]); // line 2964
// line 2965
    const uint32_t                                     SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_G_BLK + N_FREQ_BINS_PER_ITER * shG.num_elem(); // line 2966
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A; // line 2967
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]); // line 2968
// line 2969
    // I and M overlay on A // line 2970
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_A; // line 2971
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]); // line 2972
// line 2973
    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem(); // line 2974
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]); // line 2975
// line 2976
    const uint32_t                                     SMEM_START_OFFSET_N_BLK = SMEM_START_OFFSET_A_BLK + N_FREQ_BINS_PER_ITER * shA.num_elem(); // line 2977
    const uint32_t                                     SMEM_START_OFFSET_N     = SMEM_START_OFFSET_N_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_N + 1) * N_COLS_N; // line 2978
    block_2D<TComplexCompute*, N_ROWS_N + 1, N_COLS_N> shN(&smemBlk[SMEM_START_OFFSET_N]); // line 2979
// line 2980
    // SMEM overlays // line 2981
    auto& shDU = shG; // G and DU have the same dimension // line 2982
// line 2983
    bool     enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection) ? true : false; // line 2984
    uint8_t* pUeGrpLayerToUeIdx  = drvdUeGrpPrms.ueGrpLayerToUeIdx;     // line 2985
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen; // line 2986
// line 2987
    // Overlays on A: A = [I | M] -> [J | K] -> [Ree | C] // line 2988
    // I, J and Ree have the same dimension and are overlaid // line 2989
    // M, K and C have the same dimension and are overlaid // line 2990
    // auto& shJ   = shI; // line 2991
    // auto& shRee = shJ; // line 2992
// line 2993
    // auto& shK   = shM; // line 2994
    // auto& shC   = shK; // line 2995
// line 2996
    thread_block const& thisThrdBlk = this_thread_block(); // line 2997
// line 2998
    // In this kernel each frequency bin is handled by one warp (blockDim.x=32). // line 2999
    // Shared-memory tiles (H, N, G, M, A, etc.) are per-bin and warp-private. // line 3000
    // Therefore warp-scope barriers (__syncwarp) are sufficient except for shLwwInv, // line 3001
    // which is shared across warps and still needs a full __syncthreads(). // line 3002
// line 3003
    //-------------------------------------------------------------------------------------------------------- // line 3004
    // 1. Prefetch H and LwwInv into shared memory // line 3005
// line 3006
    // Read LwwInv (LwwInv is used by all subcarriers within the PRB) // line 3007
    // @todo: suficient to load only the lower triangular elements // line 3008
    block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_LWW_INV, N_COLS_LWW_INV> srcLwwInv(tLwwInv.addr + tLwwInv.offset(0, 0, PRB_IDX)); // line 3009
    cmplxMatLoad<TStorageIn, TCompute, N_ROWS_LWW_INV, N_COLS_LWW_INV>(thisThrdBlk, srcLwwInv, shLwwInv); // line 3010
    // no immediate __syncthreads() needed here, since there is another __syncthreads() before shLwwInv is used // line 3011
// line 3012
    const bool doCfo   = enableCfoCorrection && (chEqTimeInstIdx > 0); // line 3013
    const int  dmrsIdx = dmrsSymLoc[chEqTimeInstIdx * dmrsMaxLen]; // line 3014
// line 3015
    // Read H for whole PRB in one burst. Each N_THREADS_X group of threads can read one H matrix // line 3016
#pragma unroll // line 3017
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 3018
    { // line 3019
        const uint32_t FREQ_IDX     = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 3020
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX; // line 3021
// line 3022
        // SMEM overlay, align H start to C start boundary // line 3023
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C; // per frequency-bin offset // line 3024
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 3025
// line 3026
        // Offset for (r=0,c=0,ABS_FREQ_IDX,chEqTimeInstIdx) // line 3027
        const int baseIdx = tH.offset(0, 0, ABS_FREQ_IDX, chEqTimeInstIdx); // line 3028
        const auto * Hptr = tH.addr + baseIdx; // line 3029
        const int s_row   = tH.strides[0]; // line 3030
        const int s_col   = tH.strides[1]; // line 3031
// line 3032
        for (uint32_t e = lane; e < N_ROWS_H * N_COLS_H; e += N_THREADS_PER_FREQ_BIN) { // line 3033
            const uint32_t r = e % N_ROWS_H; // line 3034
            const uint32_t c = e / N_ROWS_H; // line 3035
// line 3036
            const int idx = int(r) * s_row + int(c) * s_col; // line 3037
            TComplexCompute Hval = type_convert<TComplexCompute>(Hptr[idx]); // line 3038
            if (doCfo) { // line 3039
                Hval = cuCmul(Hval,  type_convert<TComplexCompute>(tCfoEst(dmrsIdx, pUeGrpLayerToUeIdx[c]))); // line 3040
            } // line 3041
            shH(r, c) = Hval; // line 3042
        } // line 3043
    } // line 3044
// line 3045
    // Wait for loads in H and LwwInv to be complete // line 3046
    __syncthreads(); // line 3047
// line 3048
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 3049
    { // line 3050
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 3051
// line 3052
        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C; // line 3053
        block_2D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C> shCRes(&smemBlk[SMEM_START_OFFSET_C]); // line 3054
// line 3055
        // SMEM overlay, align H start to C start boundary // line 3056
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C; // line 3057
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]); // line 3058
// line 3059
        //--------------------------------------------------------------------------------------------------- // line 3060
        // 2. Compute enhanced Gram matrix: G = (N'*N + RxxInv), where N = LwwInv*H // line 3061
// line 3062
        // 2a. Compute intermediate matrix N = LwwInv*H // line 3063
        // Each lane computes one or more element of N // line 3064
        for (uint32_t e = lane; e < N_ROWS_N * N_COLS_N; e += N_THREADS_PER_FREQ_BIN) { // line 3065
            const uint32_t r = e % N_ROWS_N;   // 0..N_BS_ANTS-1 // line 3066
            const uint32_t c = e / N_ROWS_N;   // 0..N_LAYERS-1 // line 3067
// line 3068
            TComplexCompute Nv = cuGet<TComplexCompute>(0); // line 3069
#pragma unroll // line 3070
            for (uint32_t i = 0; i <= r; ++i) {            // lower-triangular left multiply // line 3071
                Nv = cuCma(shLwwInv(r, i), shH(i, c), Nv); // line 3072
            } // line 3073
            shN(r, c) = Nv; // line 3074
        } // line 3075
// line 3076
        // Wait for matrix N computation to finish, before using it in computation of G matrix (and subsequently matrix M) // line 3077
        // shN is written and later read only by this warp (per frequency-bin). // line 3078
        // Replacing __syncthreads() with __syncwarp() is safe // line 3079
        __syncwarp(); //__syncthreads(); // line 3080
// line 3081
        // 2b. Compute G = (N'*N + RxxInv) // line 3082
        // Since G is Hermitian symmetric, it is sufficient to compute the lower triangular matrix elements and compute the // line 3083
        // entries above the main diagonal via conjugation // line 3084
        for (uint32_t e = lane; e < N_ROWS_G * N_COLS_G; e += N_THREADS_PER_FREQ_BIN) { // line 3085
            const uint32_t r = e % N_ROWS_G;   // 0..N_LAYERS-1 // line 3086
            const uint32_t c = e / N_ROWS_G;   // 0..N_LAYERS-1 // line 3087
            if (r <= c) { // line 3088
                TComplexCompute Gv = cuGet<TComplexCompute>(0); // line 3089
#pragma unroll // line 3090
                for (uint32_t i = 0; i < N_ROWS_N; ++i) // line 3091
                { // line 3092
                    Gv = cuCma(cuConj(shN(i, r)), shN(i, c), Gv); // line 3093
                } // line 3094
// line 3095
                if (r == c) // line 3096
                { // line 3097
                    Gv += ES_INV;               // diagonal Es^{-1} // line 3098
                } // line 3099
                // No need to write shG(c,r) (the symmetric mate). LDL only reads the upper. // line 3100
                // else // line 3101
                // { // line 3102
                //     shG(c, r) = cuConj(Gv);     // symmetric mate // line 3103
                // } // line 3104
                shG(r, c) = Gv; // line 3105
            } // line 3106
        } // line 3107
// line 3108
        // Compute intermediate matrix M = N'*LwwInv // line 3109
        for(uint32_t e = lane; e < N_ROWS_M * N_COLS_M; e += N_THREADS_PER_FREQ_BIN) // line 3110
        { // line 3111
            const uint32_t  r  = e % N_ROWS_M; // 0..N_LAYERS-1 // line 3112
            const uint32_t  c  = e / N_ROWS_M; // 0..N_BS_ANTS-1 // line 3113
            TComplexCompute Mv = cuGet<TComplexCompute>(0); // line 3114
#pragma unroll // line 3115
            for(uint32_t i = c; i < N_ROWS_LWW_INV; ++i) // line 3116
            { // line 3117
                // right multiply by lower-triangular // line 3118
                Mv = cuCma(cuConj(shN(i, r)), shLwwInv(i, c), Mv); // line 3119
            } // line 3120
            shM(r, c) = Mv; // line 3121
        } // line 3122
// line 3123
        // Wait for matrix G computation to finish, before using it in computation of GInv // line 3124
        // shG slice belongs to one warp only; LDL runs in the same warp. // line 3125
        // Warp-level sync enforces ordering, CTA sync not required. // line 3126
        __syncwarp(); //assuming blockDim.x=32 // line 3127
// line 3128
        //----------------------------------------------------------------------------------------------- // line 3129
        // 3. LDL factorization: G = U'*D*U // line 3130
        // Single threaded section // line 3131
        computeLDL(shG, shDInv, lane); // line 3132
// line 3133
        for (uint32_t e = lane; e < N_ROWS_I * N_COLS_I; e += N_THREADS_PER_FREQ_BIN) { // line 3134
            const uint32_t r = e % N_ROWS_I; // line 3135
            const uint32_t c = e / N_ROWS_I; // line 3136
            shI(r, c) = (r == c) ? cuGet<TComplexCompute>(1) : cuGet<TComplexCompute>(0); // line 3137
        } // line 3138
// line 3139
        // Wait for LDL factorization and computation of M to complete // line 3140
        // LDL for a given bin is done by lane 0 of that bin's warp, and M is computed by other lanes of the same warp. // line 3141
        // Next step reads, the same warp consumes the corresponding bin, hence safe to replace __syncthreads() with __syncwarp() // line 3142
        __syncwarp(); // line 3143
// line 3144
        //----------------------------------------------------------------------------------------------- // line 3145
        // 4. Forward substitution: U'*[J | K] = [I | M], solve for J, K // line 3146
        for (uint32_t col = lane; col < N_COLS_A; col += N_THREADS_PER_FREQ_BIN) // line 3147
        { // line 3148
            // Cache column A(:, col) into registers (max L=8) to help reducing MIO throttle // line 3149
            TComplexCompute regA[N_LAYERS]; // line 3150
#pragma unroll // line 3151
            for (int j = 0; j < N_LAYERS; ++j) // line 3152
            { // line 3153
                regA[j] = shA(j, col); // line 3154
            } // line 3155
// line 3156
#pragma unroll // line 3157
            for(int32_t i = 0; i < N_LAYERS; ++i) // line 3158
            { // line 3159
                // Compute row i of intermediate matrices J, K // line 3160
                TComplexCompute sum = cuGet<TComplexCompute>(0); // line 3161
                for(int32_t j = 0; j < i; ++j) // line 3162
                { // line 3163
                    sum = cuCma(cuConj(shDU(j, i)), regA[j], sum); // line 3164
                } // line 3165
// line 3166
                regA[i] = regA[i] - sum; // line 3167
            } // line 3168
// line 3169
            //----------------------------------------------------------------------------------------------- // line 3170
            // 5. Backward substitution: D*U*[GInv | C] = [J | K], solve for GInv, C // line 3171
            // Residual error covariance matrix Ree is the inverse of Gram matrix: Ree = GInv // line 3172
#pragma unroll // line 3173
            for(int32_t i = N_LAYERS - 1; i >= 0; --i) // line 3174
            { // line 3175
                // accumulate over j>i // line 3176
                TComplexCompute sum = cuGet<TComplexCompute>(0); // line 3177
#pragma unroll // line 3178
                for(int32_t j = i + 1; j < N_LAYERS; ++j) // line 3179
                { // line 3180
                    sum = cuCma(regA[j], shDU(i, j), sum); // line 3181
                } // line 3182
// line 3183
                regA[i] = (regA[i] * shDInv(i)) - sum; // line 3184
// line 3185
                // side outputs unchanged, but taken from the register value // line 3186
                if ((col >= N_COLS_REE) && (col < N_COLS_A)) // line 3187
                { // line 3188
                    const uint32_t COL_IDX_C_DERIVED = col - N_COLS_REE; // line 3189
                    shCRes(i, COL_IDX_C_DERIVED) = regA[i]; // line 3190
                } // line 3191
                if (col == i) // line 3192
                { // line 3193
                    shMemBlkReeDiag(i, FREQ_IDX) = cuReal(regA[i]); // line 3194
                } // line 3195
            } // line 3196
// line 3197
        } // line 3198
// line 3199
        // Wait for Ree = GInv to be computed // line 3200
        __syncwarp(); // line 3201
    } // line 3202
// line 3203
    //-------------------------------------------------------------------------------------------------------- // line 3204
    // 6. Apply bias correction and write MMSE coefficients out to global memory // line 3205
// line 3206
    // Write C for whole PRB in one burst. Each N_THREADS_X group of threads can write one C matrix // line 3207
#pragma unroll // line 3208
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f) // line 3209
    { // line 3210
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET); // line 3211
// line 3212
        for(uint32_t e = lane; e < N_ROWS_C * N_COLS_C; e += N_THREADS_PER_FREQ_BIN) // line 3213
        { // line 3214
            const uint32_t r = e % N_ROWS_C; // layer // line 3215
            const uint32_t c = e / N_ROWS_C; // antenna // line 3216
// line 3217
            // Compute bias correction factor lambda and apply to coefficients // line 3218
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX)); // line 3219
            TCompute one    = cuGet<TCompute>(1); // line 3220
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);; // line 3221
            if(shMemBlkReeDiag(r, FREQ_IDX) < one) // line 3222
            { // line 3223
                TCompute ree = shMemBlkReeDiag(r, FREQ_IDX); // line 3224
                lambda       = one / (one - ree); //FixMe check for near 0 denominator // line 3225
                lambda       = min(lambda, cuGet<TCompute>(MAX_BIAS_LIMIT)); // line 3226
            } // line 3227
// line 3228
            auto Cres                                       = shMemBlkC(r, c, FREQ_IDX) * lambda; // line 3229
            tCoef(c, FREQ_IDX, r, PRB_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(Cres); // line 3230
        } // line 3231
// line 3232
        if(lane < N_ROWS_REE) // line 3233
        { // line 3234
            // Compute ReeInv while applying bias correction // line 3235
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(lane, FREQ_IDX)) - cuGet<TCompute>(1); // line 3236
            TCompute ree    = shMemBlkReeDiag(lane, FREQ_IDX); // line 3237
            TCompute one    = cuGet<TCompute>(1); // line 3238
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 3239
// line 3240
            if( ree < one) // line 3241
            { // line 3242
                lambda = one / (one - ree); // line 3243
            } // line 3244
// line 3245
            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT)) // line 3246
            { // line 3247
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT); // line 3248
            } // line 3249
// line 3250
            TCompute reeInv = one / (lambda * ree); // line 3251
// line 3252
            // saturate error precision // line 3253
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION)) // line 3254
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION); // line 3255
// line 3256
            tReeDiagInv(FREQ_IDX, lane, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv); // line 3257
        } // line 3258
    } // line 3259
// line 3260
    // thisThrdBlk.sync(); // line 3261
} // line 3262
// line 3263
// Compile-time computation of the maximum number of shared memory elements needed by the // line 3264
// eqMmseCoefCompLowMimoKernel kernel. This kernel uses more memory when MMSE-IRC is enabled, // line 3265
// so this smem computation corresponds to that case (i.e., it includes space for the Lww matrix). // line 3266
template <uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix) // line 3267
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix) // line 3268
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 3269
__device__ constexpr uint32_t eqMmseCoefCompLowMimoKernelSmemNumElems() // line 3270
{ // line 3271
    // H  : Channel matrix // line 3272
    constexpr uint32_t N_COLS_H = N_LAYERS; // line 3273
// line 3274
    // LwwInv: Inverse cholesky factor of Noise-interference covariance matrix // line 3275
    constexpr uint32_t N_ROWS_LWW_INV = N_BS_ANTS; // line 3276
    constexpr uint32_t N_COLS_LWW_INV = N_BS_ANTS; // line 3277
// line 3278
    // N  : Intermediate matrix, N = LwwInv*H // line 3279
    constexpr uint32_t N_ROWS_N = N_ROWS_LWW_INV;   // N_BS_ANTS // line 3280
    constexpr uint32_t N_COLS_N = N_COLS_H;         // N_LAYERS // line 3281
// line 3282
    // M  : Intermediate matrix, M = N'*LwwInv // line 3283
    constexpr uint32_t N_COLS_M = N_COLS_LWW_INV; // N_BS_ANTS // line 3284
// line 3285
    // G  : Enhanced Gram matrix, G = N'*N + inv(Rxx) // line 3286
    constexpr uint32_t N_ROWS_G = N_LAYERS; // line 3287
    constexpr uint32_t N_COLS_G = N_LAYERS; // line 3288
// line 3289
    // Ree: Residual error covariance matrix, Ree = GInv // line 3290
    constexpr uint32_t N_ROWS_REE = N_ROWS_G; // line 3291
// line 3292
    // C  : MMSE coefficient matrix, C = Ree*N'*LwwInv = Ree*M // line 3293
    constexpr uint32_t N_ROWS_C = N_ROWS_REE; // line 3294
    constexpr uint32_t N_COLS_C = N_COLS_M; // line 3295
// line 3296
    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C] // line 3297
    constexpr uint32_t N_ROWS_A = N_ROWS_G; // line 3298
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_M; // line 3299
// line 3300
    constexpr uint32_t N_SMEM_ELEMS = // line 3301
        (((N_ROWS_C + 1) * N_COLS_C) + N_ROWS_REE) * CUPHY_N_TONES_PER_PRB + // line 3302
        ((N_ROWS_LWW_INV + 1) * N_COLS_LWW_INV) + // line 3303
        (N_LAYERS + ((N_ROWS_G + 1) * N_COLS_G) + ((N_ROWS_A + 1) * N_COLS_A) + ((N_ROWS_N + 1) * N_COLS_N)) * N_FREQ_BINS_PER_ITER; // line 3304
// line 3305
    return N_SMEM_ELEMS; // line 3306
} // line 3307
// line 3308
// equalizer coefficient compute kernel forwarding function to eqMmseIrcCoefCompLowMimoKernel or eqMmseCoefCompLowMimoKernel // line 3309
// Used for low order MIMO and works per PRB // line 3310
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8} // line 3311
// Inputs and outputs assumed to be column major // line 3312
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8 // line 3313
//           N_FREQ_BINS_PER_ITER = 4 // line 3314
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains: // line 3315
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4 // line 3316
// dimGrid : Nprb // line 3317
template <typename TStorageIn, // line 3318
          typename TStorageOut, // line 3319
          typename TCompute, // line 3320
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix) // line 3321
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix) // line 3322
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block // line 3323
__global__ void // line 3324
__launch_bounds__(getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>() * N_FREQ_BINS_PER_ITER, 4) // line 3325
eqMmseCoefCompLowMimoKernel(const puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr) // line 3326
{ // line 3327
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 3328
// line 3329
    constexpr uint32_t N_SMEM_ELEMS = eqMmseCoefCompLowMimoKernelSmemNumElems<N_BS_ANTS, N_LAYERS, N_FREQ_BINS_PER_ITER>(); // line 3330
// line 3331
    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS]; // line 3332
// line 3333
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y]; // line 3334
    if(dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC || // line 3335
       dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW || // line 3336
       dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS) // line 3337
    { // line 3338
        eqMmseIrcCoefCompLowMimoKernel<TStorageIn, // line 3339
                                       TStorageOut, // line 3340
                                       TCompute, // line 3341
                                       N_BS_ANTS, // line 3342
                                       N_LAYERS, // line 3343
                                       N_FREQ_BINS_PER_ITER>(pStatDescr, dynDescr, smemBlk); // line 3344
    } // line 3345
    else // line 3346
    { // line 3347
        eqLegacyMmseCoefCompLowMimoKernel<TStorageIn,  // line 3348
                                         TStorageOut, // line 3349
                                         TCompute, // line 3350
                                         N_BS_ANTS, // line 3351
                                         N_LAYERS, // line 3352
                                         N_FREQ_BINS_PER_ITER>(pStatDescr, dynDescr, smemBlk); // line 3353
    } // line 3354
} // line 3355
// line 3356
#if (EQ_SOFT_DEMAP_USE_TEX == 0) // line 3357
// line 3358
//////////////////////////////////////////////////////////////////////// // line 3359
// ch_eq_soft_demapper() // line 3360
// Original soft demapper implementation // line 3361
template <typename TStorageOut, // line 3362
          typename TCompute, // line 3363
          typename TLLR> // line 3364
__device__ void ch_eq_soft_demapper(const int                                           PER_LAYER_THRD_IDX, // line 3365
                                    int32_t                                             nPamBits, // line 3366
                                    TCompute                                            noiseInv, // line 3367
                                    const typename complex_from_scalar<TCompute>::type& softEst, // line 3368
                                    int                                                 layerIdx, // line 3369
                                    TCompute*                                           shWrkBuf, // line 3370
                                    TLLR*                                               shLlr, // line 3371
                                    const int                                           GMEM_ABS_WR_FREQ_IDX, // line 3372
                                    const int                                           DATA_SYMB_ABS_IDX, // line 3373
                                    const int                                           LLR_START_IDX, // line 3374
                                    const int                                           WRK_BUF_START_IDX, // line 3375
                                    TLLR*                                               LLRout) // line 3376
{ // line 3377
// line 3378
    if(PER_LAYER_THRD_IDX < 2) // line 3379
    { // line 3380
        // PER_LAYER_THRD_IDX = 0 processes inphase sample and PER_LAYER_THRD_IDX = 1 processes // line 3381
        // quadrature sample // line 3382
        uint32_t iqIdx    = PER_LAYER_THRD_IDX; // line 3383
// line 3384
#ifdef ENABLE_DEBUG // line 3385
        if((0 == layerIdx) && (1 == GMEM_ABS_WR_FREQ_IDX) && (0 == dataSymLoc[DATA_SYMB_ABS_IDX])) // line 3386
#endif // line 3387
        computePamLlr<TCompute, TStorageOut>(nPamBits, // line 3388
                                             iqIdx, // line 3389
                                             noiseInv, // line 3390
                                             softEst, // line 3391
                                             &shWrkBuf[WRK_BUF_START_IDX], // line 3392
                                             &shLlr[LLR_START_IDX]); // line 3393
// line 3394
        // Only 2 (out of N_BS_ANTS) threads used to compute LLRs // line 3395
        coalesced_group activeThrds = coalesced_threads(); // line 3396
        activeThrds.sync(); // line 3397
// line 3398
        KERNEL_PRINT_GRID_ONCE("layerIdx = %u, nPamBits = %i, noiseInv = %f, softEst = (%f, %f), LLR = (%f %f %f %f  %f %f %f %f)\n", // line 3399
                               layerIdx, // line 3400
                               nPamBits, // line 3401
                               noiseInv, // line 3402
                               softEst.x, // line 3403
                               softEst.y, // line 3404
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 0), // line 3405
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 1), // line 3406
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 2), // line 3407
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 3), // line 3408
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 0), // line 3409
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 1), // line 3410
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 2), // line 3411
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 3)); // line 3412
#ifdef ENABLE_DEBUG // line 3413
        // if((2 == layerIdx) && (3122 == GMEM_ABS_WR_FREQ_IDX) && (8 == dataSymLoc[DATA_SYMB_ABS_IDX])) // line 3414
        if((0 == layerIdx) && (1 == GMEM_ABS_WR_FREQ_IDX) && (0 == dataSymLoc[DATA_SYMB_ABS_IDX])) // line 3415
            printf("computePamLlr: [%d][%d][%d][%d] nPamBits = %d softEst = %f+j%f noiseInv = %f \n\t llr[0] = %f llr[1] = %f llr[2] = %f llr[3] = %f llr[4] = %f llr[5] = %f llr[6] = %f llr[7] = %f\n", // line 3416
                   layerIdx, // line 3417
                   FREQ_IDX, // line 3418
                   PRB_IDX, // line 3419
                   dataSymLoc[DATA_SYMB_ABS_IDX], // line 3420
                   nPamBits, // line 3421
                   cuReal(softEst), // line 3422
                   cuImag(softEst), // line 3423
                   noiseInv, // line 3424
                   shLlr[LLR_START_IDX + 0].x, // line 3425
                   shLlr[LLR_START_IDX + 0].y, // line 3426
                   shLlr[LLR_START_IDX + 0].z, // line 3427
                   shLlr[LLR_START_IDX + 0].w, // line 3428
                   shLlr[LLR_START_IDX + 1].x, // line 3429
                   shLlr[LLR_START_IDX + 1].y, // line 3430
                   shLlr[LLR_START_IDX + 1].z, // line 3431
                   shLlr[LLR_START_IDX + 1].w); // line 3432
#endif // line 3433
// line 3434
        // LLRs are packed in 2 vector float objects (float4 if FP32 and float2 if FP16). Enble writes // line 3435
        // of the 2nd vector only when there are enough LLRs // line 3436
        bool enableWrite = (PER_LAYER_THRD_IDX <= ((nPamBits - 1) / 2)) ? true : false; // line 3437
        if(enableWrite) // line 3438
        { // line 3439
             // *reinterpret_cast<float4*>(tLlr.addr + llrStartOffsetGmem) = static_cast<float4>(shLlr[LLR_START_IDX + PER_LAYER_THRD_IDX]); // line 3440
            *LLRout = static_cast<TLLR>(shLlr[LLR_START_IDX + PER_LAYER_THRD_IDX]); // line 3441
        } // line 3442
    } // line 3443
} // line 3444
#endif // #if (EQ_SOFT_DEMAP_USE_TEX == 0) // line 3445
// line 3446
//////////////////////////////////////////////////////////////////////// // line 3447
// ch_eq_simplified_soft_demapper() // line 3448
template <typename TStorageOut, // line 3449
          typename TCompute> // line 3450
__device__ void ch_eq_simplified_soft_demapper(const int                                    PER_LAYER_THRD_IDX, // line 3451
                                        int32_t                                             nPamBits, // line 3452
                                        TCompute                                            noiseInv, // line 3453
                                        const typename complex_from_scalar<TCompute>::type& softEst, // line 3454
                                        TStorageOut*                                        llr) // line 3455
{ // line 3456
    // Only 1 thread performs soft demapping // line 3457
    // TODO: Refactor calling kernel to have per-thread dot product + soft demapping // line 3458
// line 3459
    if(0 == PER_LAYER_THRD_IDX) // line 3460
    { // line 3461
        typedef soft_demapper::soft_demapper_simplified<TCompute, TStorageOut> soft_demapper_t; // line 3462
        typedef soft_demapper::LLR_group<TStorageOut, 8>                       llr_group_t; // line 3463
        typedef soft_demapper::noise_type_map<TStorageOut>                     noise_type_map_t; // line 3464
// line 3465
        // LLR output structure. Up to 8 LLRs may be required (for QAM256). // line 3466
        llr_group_t grp; // line 3467
        grp.ui32_4 = {0,0,0,0}; // line 3468
// line 3469
        if(nPamBits==0) // line 3470
        { // line 3471
            soft_demapper_t::symbol_to_LLR_group(grp,                                           // LLR output // line 3472
                                                 softEst,                                       // symbol input // line 3473
                                                 noise_type_map_t::scale(noiseInv, 1.0f),       // PAM noise var inverse  //TODO // line 3474
                                                 1);                                            // pi/2 BPSK // line 3475
        } // line 3476
        else // line 3477
        { // line 3478
            // noiseInv input is the inverse of the (complex, QAM) noise variance // line 3479
            // PAM_variance = QAM_variance / 2 // line 3480
            // 1 / PAM_variance = inv_PAM_variance = 2 / QAM_variance = 2 * inv_QAM_variance // line 3481
            soft_demapper_t::symbol_to_LLR_group(grp,                                     // LLR output // line 3482
                                             softEst,                                     // symbol input // line 3483
                                             noise_type_map_t::scale(noiseInv, 2.0f),     // PAM noise var inverse // line 3484
                                             nPamBits * 2);                               // QAM bits // line 3485
        } // line 3486
        KERNEL_PRINT_GRID_ONCE("LLR_tex = (%f %f %f %f  %f %f %f %f)\n", // line 3487
                               grp[0], // line 3488
                               grp[1], // line 3489
                               grp[2], // line 3490
                               grp[3], // line 3491
                               grp[4], // line 3492
                               grp[5], // line 3493
                               grp[6], // line 3494
                               grp[7]); // line 3495
// line 3496
        // Write to output (global) memory. Note that as written below, this writes // line 3497
        // all 8 values, whether valid for the given QAM or not. // line 3498
        grp.write(llr); // line 3499
    } // line 3500
} // ch_eq_simplified_soft_demapper // line 3501
// line 3502
// line 3503
//////////////////////////////////////////////////////////////////////// // line 3504
// ch_eq_soft_demapper_tex() // line 3505
// Soft demapper implementation using the GPU texture unit (for some // line 3506
// QAMs) // line 3507
template <typename TStorageOut, // line 3508
          typename TCompute> // line 3509
__device__ void ch_eq_soft_demapper_tex(const int                                           PER_LAYER_THRD_IDX, // line 3510
                                        int32_t                                             nPamBits, // line 3511
                                        TCompute                                            noiseInv, // line 3512
                                        const typename complex_from_scalar<TCompute>::type& softEst, // line 3513
                                        TStorageOut*                                        llr, // line 3514
                                        cudaTextureObject_t                                 texObj) // line 3515
{ // line 3516
    // Only 1 thread performs soft demapping // line 3517
    // TODO: Refactor calling kernel to have per-thread dot product + soft demapping // line 3518
// line 3519
    if(0 == PER_LAYER_THRD_IDX) // line 3520
    { // line 3521
        typedef soft_demapper::soft_demapper_any<TCompute, TStorageOut> soft_demapper_t; // line 3522
        typedef soft_demapper::LLR_group<TStorageOut, 8>                llr_group_t; // line 3523
        typedef soft_demapper::noise_type_map<TStorageOut>              noise_type_map_t; // line 3524
// line 3525
        // LLR output structure. Up to 8 LLRs may be required (for QAM256). // line 3526
        llr_group_t grp; // line 3527
        grp.ui32_4 = {0,0,0,0}; // line 3528
// line 3529
        if(nPamBits==0) // line 3530
        { // line 3531
            soft_demapper_t::symbol_to_LLR_group(grp,                                       // LLR output // line 3532
                                             softEst,                                       // symbol input // line 3533
                                             noise_type_map_t::scale(noiseInv, 1.0f),       // PAM noise var inverse  //TODO // line 3534
                                             1,                                             // pi/2 BPSK // line 3535
                                             texObj);                                       // CUDA texture object // line 3536
        } // line 3537
        else // line 3538
        { // line 3539
            // noiseInv input is the inverse of the (complex, QAM) noise variance // line 3540
            // PAM_variance = QAM_variance / 2 // line 3541
            // 1 / PAM_variance = inv_PAM_variance = 2 / QAM_variance = 2 * inv_QAM_variance // line 3542
            soft_demapper_t::symbol_to_LLR_group(grp,                                     // LLR output // line 3543
                                             softEst,                                     // symbol input // line 3544
                                             noise_type_map_t::scale(noiseInv, 2.0f),     // PAM noise var inverse // line 3545
                                             nPamBits * 2,                                // QAM bits // line 3546
                                             texObj);                                     // CUDA texture object // line 3547
        } // line 3548
        KERNEL_PRINT_GRID_ONCE("LLR_tex = (%f %f %f %f  %f %f %f %f)\n", // line 3549
                               grp[0], // line 3550
                               grp[1], // line 3551
                               grp[2], // line 3552
                               grp[3], // line 3553
                               grp[4], // line 3554
                               grp[5], // line 3555
                               grp[6], // line 3556
                               grp[7]); // line 3557
// line 3558
        // Write to output (global) memory. Note that as written below, this writes // line 3559
        // all 8 values, whether valid for the given QAM or not. // line 3560
        grp.write(llr); // line 3561
    } // line 3562
} // line 3563
// line 3564
// Per PRB equalizer coefficient application fused with soft demap // line 3565
// Inputs and outputs assumed to be column major // line 3566
// dimBlock: (N_PRB_TONES, BLK_DATA_SYMBS) // line 3567
// dimGrid : (N_PRB, N_LAYERS, N_UE_GRPS) // line 3568
// Note: NF = N_PRB_TONES * N_PRB // line 3569
template <typename TStorageIn, // line 3570
          typename TDataRx, // line 3571
          typename TStorageOut, // line 3572
          typename TCompute, // line 3573
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix) [difficult to remove as this is used by cooperative groups.] // line 3574
          uint16_t SYMBOL_BITMASK> // line 3575
__device__ void // line 3576
eqMmseSoftDemapKernel_v4(const puschRxChEqStatDescr_t *pStatDescr, const puschRxChEqSoftDemapDynDescr_t &dynDescr) // line 3577
{ // line 3578
    // Early exit check // line 3579
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 3580
    // processed by this thread block does not exist in the UE group // line 3581
    const uint32_t PRB_IDX  = blockIdx.x; // line 3582
// line 3583
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z]; // line 3584
// line 3585
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 3586
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 3587
    if(PRB_IDX >= nPrb) return; // line 3588
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers; // line 3589
    const uint32_t layerIdx = blockIdx.y; // line 3590
    if (layerIdx >= N_LAYERS) return; // line 3591
// line 3592
    uint16_t nDataSym = drvdUeGrpPrms.nDataSym; // line 3593
    const uint8_t nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData; // line 3594
    if(nDmrsCdmGrpsNoData==1) // line 3595
    { // line 3596
        nDataSym += drvdUeGrpPrms.nDmrsSyms; // line 3597
    } // line 3598
// line 3599
    const uint16_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen; // line 3600
    const uint16_t nDmrsSym    = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen; // line 3601
// line 3602
    //-------------------------------------------------------------------------------------------------------- // line 3603
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 3604
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx; // line 3605
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 3606
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 3607
// line 3608
    bool enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection); // line 3609
    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) && nDmrsSym > 1; // line 3610
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 3611
    { // line 3612
        enableCfoCorrection = false; // line 3613
        enableTdi = false; // line 3614
    } // line 3615
// line 3616
    // clang-format off // line 3617
    uint16_t startPrb           = drvdUeGrpPrms.startPrb; // line 3618
    uint8_t *dataSymLoc         = drvdUeGrpPrms.dataSymLoc; // line 3619
    uint8_t *dmrsSymLoc         = drvdUeGrpPrms.dmrsSymLoc; // line 3620
    uint8_t *qam                = drvdUeGrpPrms.qam; // line 3621
    uint8_t *pUeGrpLayerToUeIdx = drvdUeGrpPrms.ueGrpLayerToUeIdx; // line 3622
    uint8_t enableTfPrcd        = drvdUeGrpPrms.enableTfPrcd; // line 3623
// line 3624
    tensor_ref<const TComplexStorageIn> tCoef       (drvdUeGrpPrms.tInfoEqCoef.pAddr         , drvdUeGrpPrms.tInfoEqCoef.strides         ); // (N_LAYERS, N_BS_ANTS, NF, NH) // line 3625
    tensor_ref<const TComplexStorageIn> tCfoEst     (drvdUeGrpPrms.tInfoCfoEst.pAddr         , drvdUeGrpPrms.tInfoCfoEst.strides         ); // (MAX_ND_SUPPORTED, N_LAYERS) // line 3626
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH) // line 3627
    tensor_ref<const TComplexDataRx>    tDataRx     (drvdUeGrpPrms.tInfoDataRx.pAddr         , drvdUeGrpPrms.tInfoDataRx.strides         ); // (NF, ND, N_BS_ANTS) // line 3628
    tensor_ref<TComplexStorageOut>      tDataEq     (drvdUeGrpPrms.tInfoDataEq.pAddr         , drvdUeGrpPrms.tInfoDataEq.strides         ); // (N_LAYERS, NF, ND) // line 3629
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND) // line 3630
    tensor_ref<TStorageOut>             tLlrCdm1    (drvdUeGrpPrms.tInfoLLRCdm1.pAddr        , drvdUeGrpPrms.tInfoLLRCdm1.strides        ); // (N_LLR, N_LAYERS, NF, ND) // line 3631
#ifdef ENABLE_DEBUG // line 3632
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides); // line 3633
#endif // line 3634
    // clang-format on // line 3635
// line 3636
    thread_block const& thisThrdBlk = this_thread_block(); // line 3637
    __shared__ bool smem_is_dmrs_symbol[OFDM_SYMBOLS_PER_SLOT]; // line 3638
    __shared__ int  smem_llr_addr_offset[OFDM_SYMBOLS_PER_SLOT]; // line 3639
    if ((nDataSym > 0) && (enableTfPrcd==0) && (nDmrsCdmGrpsNoData==1)) { // line 3640
        constexpr uint32_t WARP_SIZE = 32; // line 3641
        const uint32_t tid = thisThrdBlk.thread_rank(); // line 3642
        const uint32_t warp_id = tid / WARP_SIZE; // line 3643
// line 3644
        if (warp_id == 0) { // line 3645
            for (uint32_t t = tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) { // line 3646
                smem_is_dmrs_symbol[t] = false; // line 3647
                smem_llr_addr_offset[t] = 0; // line 3648
            } // line 3649
// line 3650
            __syncwarp(); // line 3651
// line 3652
            for (uint8_t dmrs_idx=tid; dmrs_idx<drvdUeGrpPrms.nDmrsSyms; dmrs_idx += WARP_SIZE) { // line 3653
                smem_is_dmrs_symbol[dmrsSymLoc[dmrs_idx]] = true; // line 3654
            } // line 3655
// line 3656
            __syncwarp(); // line 3657
// line 3658
            const int addr_accum_per_data_sym = tLlr.strides[3]; // line 3659
            const int addr_accum_per_dmrs_sym = (tLlr.strides[3]>>1); // line 3660
            for (uint32_t t = dataSymLoc[0]+1+tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) { // line 3661
                smem_llr_addr_offset[t] = (smem_is_dmrs_symbol[t-1] ? addr_accum_per_dmrs_sym : addr_accum_per_data_sym); // line 3662
            } // line 3663
// line 3664
            __syncwarp(); // line 3665
// line 3666
            if (tid == 0) { // line 3667
                // This prefix sum could be done more efficiently in parallel. The maximum length is // line 3668
                // OFDM_SYMBOLS_PER_SLOT (=14) and the current implementation is ~1.5% of the // line 3669
                // executed instrutions of the kernel for one profile. // line 3670
                for (int i = dataSymLoc[0]+1; i < OFDM_SYMBOLS_PER_SLOT; i++) { // line 3671
                    smem_llr_addr_offset[i] += smem_llr_addr_offset[i-1]; // line 3672
                } // line 3673
            } // line 3674
        } // line 3675
// line 3676
        __syncthreads(); // line 3677
    } // line 3678
// line 3679
    //-------------------------------------------------------------------------------------------------------- // line 3680
// line 3681
    const uint32_t FREQ_IDX = threadIdx.x; // line 3682
    const uint32_t DATA_SYMB_ABS_IDX = threadIdx.y; // line 3683
// line 3684
    if (DATA_SYMB_ABS_IDX >= nDataSym) return; // line 3685
// line 3686
    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX; // line 3687
// line 3688
    // PRB index processed by this thread // line 3689
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 3690
// line 3691
    // Subcarrier sample location in global memory // line 3692
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX; // line 3693
    const uint32_t GMEM_ABS_RD_FREQ_IDX = GMEM_ABS_WR_FREQ_IDX + 12 * startPrb; // line 3694
// line 3695
    // Cache commonly used index once // line 3696
    const uint8_t symIdx = dataSymLoc[DATA_SYMB_ABS_IDX]; // line 3697
// line 3698
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 3699
    { // line 3700
        if(!((SYMBOL_BITMASK>>symIdx)&1)) // line 3701
        { // line 3702
            return; // line 3703
        } // line 3704
    } // line 3705
// line 3706
    static_assert(EQ_SOFT_DEMAP_USE_TEX == 1 || EQ_SOFT_DEMAP_USE_TEX == 2, "v4 soft demapper kernel assumes EQ_SOFT_DEMAP_USE_TEX == 1 or 2"); // line 3707
// line 3708
    //-------------------------------------------------------------------------------------------------------- // line 3709
    // Compute interpolated equalizer coefficients // line 3710
    TCompute alpha1; // line 3711
    TCompute alpha2; // line 3712
    uint32_t dmrsIdx = 1; // line 3713
// line 3714
    if (enableTdi) // line 3715
    { // line 3716
         while ((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1] < symIdx)) // line 3717
         { // line 3718
             dmrsIdx++; // line 3719
         } // line 3720
// line 3721
        alpha1 = (dmrsSymLoc[dmrsIdx*dmrsMaxLen] - static_cast<uint8_t>(symIdx)) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]); // line 3722
        alpha2 = (static_cast<uint8_t>(symIdx) - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]); // line 3723
    } // line 3724
// line 3725
    //-------------------------------------------------------------------------------------------------------- // line 3726
    // Process // line 3727
// line 3728
    // Load QAM info for each layer // line 3729
    const uint8_t pamBitLen = qam[layerIdx] / 2; // line 3730
// line 3731
    TComplexCompute softEst = cuGet<TComplexCompute>(0.f); // line 3732
// line 3733
    // cache tCoef into shared mem to avoid repeated access to gmem; +1 if you want, I can copy the full  padding to avoid bank conflicts // line 3734
    // Store all dIdx planes so each thread can use its own dmrsIdx // line 3735
    __shared__ __align__(16) // line 3736
    TComplexCompute sC[N_BS_ANTS][N_MAX_DMRS_SYMS][CUPHY_N_TONES_PER_PRB + 1]; // line 3737
// line 3738
    if (enableTdi) // line 3739
    { // line 3740
        // TDI path ------------------------------------------------------------------- // line 3741
        // Cooperatively load into shared mem // line 3742
        if (threadIdx.y < nDmrsSym) // line 3743
        { // line 3744
            const int32_t strideAnt = tCoef.strides[0]; // line 3745
            const int32_t strideH   = tCoef.strides[4]; // line 3746
            const int dIdx  = threadIdx.y; // line 3747
            int32_t coefOff = tCoef.offset(0, FREQ_IDX, layerIdx, PRB_IDX, 0) + dIdx * strideH; // line 3748
// line 3749
#pragma unroll // line 3750
            for (int ant = 0; ant < (int)N_BS_ANTS; ++ant) // line 3751
            { // line 3752
                sC[ant][dIdx][FREQ_IDX] = type_convert<TComplexCompute>(tCoef.addr[coefOff]); // line 3753
                coefOff += strideAnt; // line 3754
            } // line 3755
        } // line 3756
        __syncthreads(); // line 3757
// line 3758
        TComplexCompute Cnext; // line 3759
        TComplexCompute Ynext; // line 3760
// line 3761
        // prefetch; Each thread uses its own dmrsIdx // line 3762
        Cnext = (sC[0][dmrsIdx - 1][FREQ_IDX] * alpha1 + sC[0][dmrsIdx][FREQ_IDX] * alpha2); // line 3763
        Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, 0)); // line 3764
// line 3765
#pragma unroll // line 3766
        for (int ant = 0; ant + 1 < (int)N_BS_ANTS; ant++) { // line 3767
            softEst = cuCma(Cnext, Ynext, softEst); // line 3768
            // prefetch next // line 3769
            Cnext = (sC[ant + 1][dmrsIdx - 1][FREQ_IDX] * alpha1 + sC[ant + 1][dmrsIdx][FREQ_IDX] * alpha2); // line 3770
            Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, ant + 1)); // line 3771
        } // line 3772
        // tail // line 3773
        softEst = cuCma(Cnext, Ynext, softEst); // line 3774
    } // line 3775
    else // line 3776
    { // line 3777
        // non-TDI path --------------------------------------------------------------- // line 3778
        // Load once for DATA_SYMB_ABS_IDX = 0 (threadIdx.y==0) into shared and reuse // line 3779
        if (threadIdx.y == 0) // line 3780
        { // line 3781
            const int32_t strideAnt = tCoef.strides[0]; // line 3782
            int32_t coefOff = tCoef.offset(0, FREQ_IDX, layerIdx, PRB_IDX, 0); // line 3783
#pragma unroll // line 3784
            for (int ant = 0; ant < (int)N_BS_ANTS; ++ant) // line 3785
            { // line 3786
                sC[ant][0][FREQ_IDX] = type_convert<TComplexCompute>(tCoef.addr[coefOff]); // line 3787
                coefOff += strideAnt; // line 3788
            } // line 3789
        } // line 3790
        __syncthreads(); // line 3791
// line 3792
        // prefetch // line 3793
        TComplexCompute Cnext = sC[0][0][FREQ_IDX]; // line 3794
        TComplexCompute Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, 0)); // line 3795
// line 3796
#pragma unroll // line 3797
        for (int ant = 0; ant + 1 < (int)N_BS_ANTS; ant++) { // line 3798
            softEst = cuCma(Cnext, Ynext, softEst); // line 3799
            // prefetch next // line 3800
            Cnext = sC[ant + 1][0][FREQ_IDX]; // line 3801
            Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, ant + 1)); // line 3802
        } // line 3803
        // tail // line 3804
        softEst = cuCma(Cnext, Ynext, softEst); // line 3805
    } // line 3806
// line 3807
    if(enableCfoCorrection) // line 3808
    { // line 3809
        softEst = cuCmul(softEst, type_convert<TComplexCompute>(tCfoEst(symIdx, pUeGrpLayerToUeIdx[layerIdx]))); // line 3810
    } // line 3811
// line 3812
    if(enableTfPrcd==0) // line 3813
    { // line 3814
        // Determine the output LLR address // line 3815
        TStorageOut* LLRdst = tLlr.addr + tLlr.offset(0, // line 3816
                                                      layerIdx, // line 3817
                                                      GMEM_ABS_WR_FREQ_IDX, // line 3818
                                                      DATA_SYMB_ABS_IDX); // line 3819
        // Perform the soft demapping operation // line 3820
        TStorageOut* LLRCdm1dst; // line 3821
        uint8_t write_flag = 0; // line 3822
        if(nDmrsCdmGrpsNoData==1) // line 3823
        { // line 3824
            const uint8_t dmrs_flag = smem_is_dmrs_symbol[dataSymLoc[DATA_SYMB_ABS_IDX]]; // line 3825
            int addr_offset = smem_llr_addr_offset[dataSymLoc[DATA_SYMB_ABS_IDX]]; // line 3826
// line 3827
            if(dmrs_flag) // line 3828
            { // line 3829
                if(GMEM_ABS_WR_FREQ_IDX%2) // line 3830
                { // line 3831
                    addr_offset += (tLlr.strides[1]*layerIdx+tLlr.strides[2]*(GMEM_ABS_WR_FREQ_IDX>>1)); // line 3832
                    write_flag = 1; // line 3833
                } // line 3834
                else // line 3835
                { // line 3836
                    write_flag = 0; // line 3837
                } // line 3838
            } // line 3839
            else // line 3840
            { // line 3841
                addr_offset += (tLlr.strides[1]*layerIdx+tLlr.strides[2]*GMEM_ABS_WR_FREQ_IDX); // line 3842
                write_flag = 1; // line 3843
            } // line 3844
            LLRCdm1dst = tLlrCdm1.addr + addr_offset; // line 3845
        } // line 3846
// line 3847
        // Load noiseInv for each layer // line 3848
        TCompute reeDiagInv; // line 3849
        if (enableTdi && symIdx > dmrsSymLoc[dmrsMaxLen - 1]) { // line 3850
            reeDiagInv = type_convert<TCompute>(tReeDiagInv(FREQ_IDX, layerIdx, PRB_IDX, dmrsIdx)); // line 3851
        } else { // line 3852
            reeDiagInv = type_convert<TCompute>(tReeDiagInv(FREQ_IDX, layerIdx, PRB_IDX, 0)); // line 3853
        } // line 3854
// line 3855
#if(EQ_SOFT_DEMAP_USE_TEX == 2) // line 3856
        ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,        // PER_LAYER_THRD_IDX // line 3857
                                                              pamBitLen,                 // nPamBits // line 3858
                                                              reeDiagInv,                // noiseInv // line 3859
                                                              softEst,                   // softEst // line 3860
                                                              LLRdst);                   // LLR_output address // line 3861
// line 3862
        if(write_flag) // line 3863
        { // line 3864
            ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,     // PER_LAYER_THRD_IDX // line 3865
                                                                  pamBitLen,              // nPamBits // line 3866
                                                                  reeDiagInv,             // noiseInv // line 3867
                                                                  softEst,                // softEst // line 3868
                                                                  LLRCdm1dst);            // LLR_output address // line 3869
        } // line 3870
#elif(EQ_SOFT_DEMAP_USE_TEX == 1) // line 3871
// line 3872
        ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,        // PER_LAYER_THRD_IDX // line 3873
                                                       pamBitLen,              // nPamBits // line 3874
                                                       reeDiagInv,             // noiseInv // line 3875
                                                       softEst,                   // softEst // line 3876
                                                       LLRdst,                    // LLR_output address // line 3877
                                                       statDescr->demapper_tex); // texture object // line 3878
// line 3879
        if(write_flag) // line 3880
        { // line 3881
            ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,        // PER_LAYER_THRD_IDX // line 3882
                                                           pamBitLen,              // nPamBits // line 3883
                                                           reeDiagInv,             // noiseInv // line 3884
                                                           softEst,                   // softEst // line 3885
                                                           LLRCdm1dst,                // LLR_output address // line 3886
                                                           statDescr->demapper_tex); // texture object // line 3887
        } // line 3888
#else // line 3889
    #error "Unsupported EQ_SOFT_DEMAP_USE_TEX value" // line 3890
#endif // line 3891
// line 3892
// line 3893
    } // line 3894
    else if(enableTfPrcd==1) // line 3895
    { // line 3896
        tensor_ref<TComplexCompute>         tDataEqDft  (drvdUeGrpPrms.tInfoDataEqDft.pAddr      , drvdUeGrpPrms.tInfoDataEqDft.strides); // (NF*ND) // line 3897
        tDataEqDft(GMEM_ABS_WR_FREQ_IDX + DATA_SYMB_ABS_IDX*nPrb*CUPHY_N_TONES_PER_PRB) = softEst; // line 3898
    } // line 3899
#ifdef ENABLE_DEBUG // line 3900
    // FixMe update comments related to enableDebugEqOutput // line 3901
    if (pStatDescr->enableDebugEqOutput) { // line 3902
        // Pick one of the N_BS_ANTS threads to store the resulting soft estimate // line 3903
        tDataEq(layerIdx, GMEM_ABS_WR_FREQ_IDX, DATA_SYMB_ABS_IDX) = type_convert<TComplexStorageOut>(softEst); // line 3904
    } // line 3905
#endif // line 3906
} //eqMmseSoftDemapKernel_v4 // line 3907
// line 3908
template <class FFT, // line 3909
          typename TStorageIn, // line 3910
          typename TDataRx, // line 3911
          typename TStorageOut, // line 3912
          typename TCompute, // line 3913
          uint16_t SYMBOL_BITMASK> // line 3914
__global__ void bluestein_Idft_kernel(puschRxChEqIdftStatDescr_t* pIdftStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr) // line 3915
{ // line 3916
    puschRxChEqSoftDemapDynDescr_t& dynDescr = *(pDynDescr);  // line 3917
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z]; // line 3918
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 3919
    uint8_t  enableTfPrcd       = drvdUeGrpPrms.enableTfPrcd; // line 3920
// line 3921
    if(enableTfPrcd!=1) return; // line 3922
    if(blockIdx.x>=drvdUeGrpPrms.nDataSym) return; // line 3923
// line 3924
    uint8_t *dataSymLoc = drvdUeGrpPrms.dataSymLoc; // line 3925
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 3926
    { // line 3927
        if(!((SYMBOL_BITMASK>>dataSymLoc[blockIdx.x])&1)) // line 3928
        { // line 3929
            return; // line 3930
        } // line 3931
    } // line 3932
// line 3933
    using namespace cufftdx; // line 3934
    uint8_t locBluesteinWorkspace = 0;  // line 3935
    uint16_t blue_fft_size = size_of<FFT>::value; // line 3936
    uint16_t DFTSize = CUPHY_N_TONES_PER_PRB*drvdUeGrpPrms.nPrb; // line 3937
    if(blue_fft_size==FFT128) // line 3938
    { // line 3939
        if(DFTSize==12) // line 3940
        { // line 3941
            locBluesteinWorkspace = 0; // line 3942
        } // line 3943
        else if(DFTSize==24) // line 3944
        { // line 3945
            locBluesteinWorkspace = 1; // line 3946
        } // line 3947
        else if(DFTSize==36) // line 3948
        { // line 3949
            locBluesteinWorkspace = 2; // line 3950
        } // line 3951
        else if(DFTSize==48) // line 3952
        { // line 3953
            locBluesteinWorkspace = 3; // line 3954
        } // line 3955
        else if(DFTSize==60) // line 3956
        { // line 3957
            locBluesteinWorkspace = 4; // line 3958
        } // line 3959
        else // line 3960
        { // line 3961
            return; // line 3962
        } // line 3963
    } // line 3964
    else if(blue_fft_size==FFT256) // line 3965
    { // line 3966
        if(DFTSize==72) // line 3967
        { // line 3968
            locBluesteinWorkspace = 5; // line 3969
        } // line 3970
        else if(DFTSize==96) // line 3971
        { // line 3972
            locBluesteinWorkspace = 6; // line 3973
        } // line 3974
        else if(DFTSize==108) // line 3975
        { // line 3976
            locBluesteinWorkspace = 7; // line 3977
        } // line 3978
        else if(DFTSize==120) // line 3979
        { // line 3980
            locBluesteinWorkspace = 8; // line 3981
        } // line 3982
        else // line 3983
        { // line 3984
            return; // line 3985
        } // line 3986
    } // line 3987
    else if(blue_fft_size==FFT512) // line 3988
    { // line 3989
        if(DFTSize==144)   // line 3990
        { // line 3991
            locBluesteinWorkspace = 9; // line 3992
        } // line 3993
        else if(DFTSize==180) // line 3994
        { // line 3995
            locBluesteinWorkspace = 10; // line 3996
        } // line 3997
        else if(DFTSize==192) // line 3998
        { // line 3999
            locBluesteinWorkspace = 11; // line 4000
        } // line 4001
        else if(DFTSize==216) // line 4002
        { // line 4003
            locBluesteinWorkspace = 12; // line 4004
        } // line 4005
        else if(DFTSize==240) // line 4006
        { // line 4007
            locBluesteinWorkspace = 13; // line 4008
        } // line 4009
        else // line 4010
        { // line 4011
            return; // line 4012
        } // line 4013
// line 4014
    } // line 4015
    else if(blue_fft_size==FFT1024) // line 4016
    { // line 4017
        if(DFTSize==288) // line 4018
        { // line 4019
            locBluesteinWorkspace = 14; // line 4020
        } // line 4021
        else if(DFTSize==300) // line 4022
        { // line 4023
            locBluesteinWorkspace = 15; // line 4024
        } // line 4025
        else if(DFTSize==324) // line 4026
        { // line 4027
            locBluesteinWorkspace = 16; // line 4028
        } // line 4029
        else if(DFTSize==360) // line 4030
        { // line 4031
            locBluesteinWorkspace = 17; // line 4032
        } // line 4033
        else if(DFTSize==384) // line 4034
        { // line 4035
            locBluesteinWorkspace = 18; // line 4036
        } // line 4037
        else if(DFTSize==432) // line 4038
        { // line 4039
            locBluesteinWorkspace = 19; // line 4040
        } // line 4041
        else if(DFTSize==480) // line 4042
        { // line 4043
            locBluesteinWorkspace = 20; // line 4044
        } // line 4045
        else // line 4046
        { // line 4047
            return; // line 4048
        } // line 4049
// line 4050
    } // line 4051
    else if(blue_fft_size==FFT2048) // line 4052
    { // line 4053
        if(DFTSize==540) // line 4054
        { // line 4055
            locBluesteinWorkspace = 21; // line 4056
        } // line 4057
        else if(DFTSize==576) // line 4058
        { // line 4059
            locBluesteinWorkspace = 22; // line 4060
        } // line 4061
        else if(DFTSize==600) // line 4062
        { // line 4063
            locBluesteinWorkspace = 23; // line 4064
        } // line 4065
        else if(DFTSize==648) // line 4066
        { // line 4067
            locBluesteinWorkspace = 24; // line 4068
        } // line 4069
        else if(DFTSize==720) // line 4070
        { // line 4071
            locBluesteinWorkspace = 25; // line 4072
        } // line 4073
        else if(DFTSize==768) // line 4074
        { // line 4075
            locBluesteinWorkspace = 26; // line 4076
        } // line 4077
        else if(DFTSize==864) // line 4078
        { // line 4079
            locBluesteinWorkspace = 27; // line 4080
        } // line 4081
        else if(DFTSize==900) // line 4082
        { // line 4083
            locBluesteinWorkspace = 28; // line 4084
        } // line 4085
        else if(DFTSize==960) // line 4086
        { // line 4087
            locBluesteinWorkspace = 29; // line 4088
        } // line 4089
        else if(DFTSize==972) // line 4090
        { // line 4091
            locBluesteinWorkspace = 30; // line 4092
        } // line 4093
        else // line 4094
        { // line 4095
            return; // line 4096
        } // line 4097
// line 4098
    } // line 4099
    else if(blue_fft_size==FFT4096) // line 4100
    { // line 4101
        if(DFTSize==1080) // line 4102
        { // line 4103
            locBluesteinWorkspace = 31; // line 4104
        } // line 4105
        else if(DFTSize==1152) // line 4106
        { // line 4107
            locBluesteinWorkspace = 32; // line 4108
        } // line 4109
        else if(DFTSize==1200) // line 4110
        { // line 4111
            locBluesteinWorkspace = 33; // line 4112
        } // line 4113
        else if(DFTSize==1296) // line 4114
        { // line 4115
            locBluesteinWorkspace = 34; // line 4116
        } // line 4117
        else if(DFTSize==1440) // line 4118
        { // line 4119
            locBluesteinWorkspace = 35; // line 4120
        } // line 4121
        else if(DFTSize==1500) // line 4122
        { // line 4123
            locBluesteinWorkspace = 36; // line 4124
        } // line 4125
        else if(DFTSize==1536) // line 4126
        { // line 4127
            locBluesteinWorkspace = 37; // line 4128
        } // line 4129
        else if(DFTSize==1620) // line 4130
        { // line 4131
            locBluesteinWorkspace = 38; // line 4132
        } // line 4133
        else if(DFTSize==1728) // line 4134
        { // line 4135
            locBluesteinWorkspace = 39; // line 4136
        } // line 4137
        else if(DFTSize==1800) // line 4138
        { // line 4139
            locBluesteinWorkspace = 40; // line 4140
        } // line 4141
        else if(DFTSize==1920) // line 4142
        { // line 4143
            locBluesteinWorkspace = 41; // line 4144
        } // line 4145
        else if(DFTSize==1944) // line 4146
        { // line 4147
            locBluesteinWorkspace = 42; // line 4148
        } // line 4149
        else // line 4150
        { // line 4151
            return; // line 4152
        } // line 4153
    } // line 4154
    else if(blue_fft_size==FFT8192) // line 4155
    { // line 4156
        if(DFTSize==2160) // line 4157
        { // line 4158
            locBluesteinWorkspace = 43; // line 4159
        } // line 4160
        else if(DFTSize==2304) // line 4161
        { // line 4162
            locBluesteinWorkspace = 44; // line 4163
        } // line 4164
        else if(DFTSize==2400) // line 4165
        { // line 4166
            locBluesteinWorkspace = 45; // line 4167
        } // line 4168
        else if(DFTSize==2592) // line 4169
        { // line 4170
            locBluesteinWorkspace = 46; // line 4171
        } // line 4172
        else if(DFTSize==2700) // line 4173
        { // line 4174
            locBluesteinWorkspace = 47; // line 4175
        } // line 4176
        else if(DFTSize==2880) // line 4177
        { // line 4178
            locBluesteinWorkspace = 48; // line 4179
        } // line 4180
        else if(DFTSize==2916) // line 4181
        { // line 4182
            locBluesteinWorkspace = 49; // line 4183
        } // line 4184
        else if(DFTSize==3000) // line 4185
        { // line 4186
            locBluesteinWorkspace = 50; // line 4187
        } // line 4188
        else if(DFTSize==3072) // line 4189
        { // line 4190
            locBluesteinWorkspace = 51; // line 4191
        } // line 4192
        else if(DFTSize==3240) // line 4193
        { // line 4194
            locBluesteinWorkspace = 52; // line 4195
        } // line 4196
        else // line 4197
        { // line 4198
            return; // line 4199
        } // line 4200
    } // line 4201
    else // line 4202
    { // line 4203
        return; // line 4204
    } // line 4205
// line 4206
    puschRxChEqIdftStatDescr_t& idftStatDescr = *(pIdftStatDescr); // line 4207
// line 4208
    extern __shared__ unsigned char shared_mem[]; // line 4209
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 4210
    tensor_ref<TComplexCompute>         tDftBluesteinWorkspaceTime  (idftStatDescr.tInfoDftBluesteinWorkspaceTime.pAddr, idftStatDescr.tInfoDftBluesteinWorkspaceTime.strides);  // line 4211
    tensor_ref<TComplexCompute>         tDftBluesteinWorkspaceFreq  (idftStatDescr.tInfoDftBluesteinWorkspaceFreq.pAddr, idftStatDescr.tInfoDftBluesteinWorkspaceFreq.strides);  // line 4212
    tensor_ref<TComplexCompute>         tDataEqDft                  (drvdUeGrpPrms.tInfoDataEqDft.pAddr, drvdUeGrpPrms.tInfoDataEqDft.strides);                                 //(NF*ND) // line 4213
// line 4214
    using complex_type = typename FFT::value_type; // line 4215
    const unsigned int stride = size_of<FFT>::value / FFT::elements_per_thread; // line 4216
    complex_type input[FFT::storage_size]; // line 4217
// line 4218
    assert(stride == FFT::max_threads_per_block); // line 4219
// line 4220
    // SR - was Idft_1 // line 4221
// line 4222
    int indexIn = threadIdx.x + DFTSize * blockIdx.x; // line 4223
    int indexWorkspaceTime = threadIdx.x; // line 4224
// line 4225
    for (int i = 0; i < FFT::elements_per_thread; ++i){ // line 4226
// line 4227
      if((threadIdx.x + i * stride) < DFTSize) { // line 4228
	// swap real<->imag for inverse FFT // line 4229
	input[i].y = tDataEqDft(indexIn + i * stride).x; // line 4230
	input[i].x = tDataEqDft(indexIn + i * stride).y; // line 4231
        input[i] *= tDftBluesteinWorkspaceTime(locBluesteinWorkspace, indexWorkspaceTime); // line 4232
        indexWorkspaceTime += stride; // line 4233
      } // line 4234
      else { // line 4235
	input[i].x = 0.0f; // line 4236
	input[i].y = 0.0f; // line 4237
      } // line 4238
    } // line 4239
// line 4240
    FFT().execute(input, shared_mem); // line 4241
// line 4242
    int indexOut = threadIdx.x + size_of<FFT>::value * blockIdx.x; // line 4243
    int indexWorkspaceFreq = threadIdx.x; // line 4244
    for (unsigned int i = 0; i < FFT::elements_per_thread; ++i) { // line 4245
        input[i] *= tDftBluesteinWorkspaceFreq(locBluesteinWorkspace, indexWorkspaceFreq); // line 4246
        input[i].y = -input[i].y; // conjugate // line 4247
        indexWorkspaceFreq += stride; // line 4248
    } // line 4249
// line 4250
    FFT().execute(input, shared_mem); // line 4251
// line 4252
    const double dftscale = 1.0/TCompute((size_of<FFT>::value)*sqrt(DFTSize));            // the compiler would do this just as well ... but looks cleaner this way. // line 4253
// line 4254
    ////////////////////////////////////////////////////////////////////////////////  // line 4255
    // We can limit the last loop to just max_meaningful_ept, other values are not needed. // line 4256
    unsigned int max_meaningful_ept = (DFTSize + (stride - 1)) / stride; // line 4257
    indexOut = threadIdx.x + DFTSize * blockIdx.x; // line 4258
    indexWorkspaceTime = threadIdx.x; // line 4259
    for (unsigned int i = 0; i < max_meaningful_ept; ++i) { // line 4260
// line 4261
      if((threadIdx.x + i * stride) < DFTSize) { // line 4262
// line 4263
        input[i].y = -input[i].y * dftscale; // conjugate and scale // line 4264
        input[i].x = input[i].x*dftscale; // line 4265
// line 4266
        input[i] *= tDftBluesteinWorkspaceTime(locBluesteinWorkspace, indexWorkspaceTime); // line 4267
// line 4268
        indexWorkspaceTime += stride; // line 4269
// line 4270
        // Make swap real<->imag for inverse FFT // line 4271
        const auto tmp = input[i].x; // line 4272
        input[i].x     = input[i].y; // line 4273
        input[i].y     = tmp; // line 4274
        tDataEqDft(indexOut + i * stride).x = input[i].x; // line 4275
        tDataEqDft(indexOut + i * stride).y = input[i].y; // line 4276
// line 4277
      } // line 4278
// line 4279
    } // line 4280
// line 4281
} // line 4282
// line 4283
// Per PRB equalizer coefficient application fused with soft demap // line 4284
// Inputs and outputs assumed to be column major // line 4285
// dimBlock: (N_BS_ANTS*N_PRB_TONES, N_THRD_BLK_DATA_SYMBS) // line 4286
// dimGrid : (N_PRB, N_DATA_SYMBS/N_THRD_BLK_DATA_SYMBS, N_UE_GRPS) // line 4287
// Note: NF = N_PRB_TONES * N_PRB // line 4288
template <typename TStorageIn, // line 4289
          typename TDataRx, // line 4290
          typename TStorageOut, // line 4291
          typename TCompute, // line 4292
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix) // line 4293
          uint32_t N_SYMBS_PER_THRD_BLK, // # of data symbols processed by a thread block // line 4294
          uint16_t SYMBOL_BITMASK> // line 4295
__device__ void // line 4296
eqMmseSoftDemapAfterDftKernel_v2(puschRxChEqStatDescr_t* pStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr) // line 4297
{ // line 4298
    //-------------------------------------------------------------------------------------------------------- // line 4299
    // Setup local parameters based on descriptor // line 4300
    // puschRxChEqStatDescr_t&         statDescr = *(pStatDescr); // line 4301
    puschRxChEqSoftDemapDynDescr_t& dynDescr = *(pDynDescr); // line 4302
// line 4303
    // Early exit check // line 4304
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 4305
    // processed by this thread block does not exist in the UE group // line 4306
    const uint32_t PRB_IDX  = blockIdx.x; // line 4307
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z]; // line 4308
// line 4309
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 4310
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers; // line 4311
// line 4312
    uint8_t  enableTfPrcd       = drvdUeGrpPrms.enableTfPrcd; // line 4313
// line 4314
    if(enableTfPrcd!=1) return; // line 4315
// line 4316
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 4317
    if(PRB_IDX >= nPrb) return; // line 4318
// line 4319
    const uint16_t nDataSym = drvdUeGrpPrms.nDataSym; // line 4320
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen; // line 4321
    const uint16_t nDmrsSym   = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen; // line 4322
    uint8_t *qam                = drvdUeGrpPrms.qam; // line 4323
    uint8_t *dataSymLoc         = drvdUeGrpPrms.dataSymLoc; // line 4324
    uint8_t *dmrsSymLoc         = drvdUeGrpPrms.dmrsSymLoc; // line 4325
// line 4326
    //-------------------------------------------------------------------------------------------------------- // line 4327
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 4328
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx; // line 4329
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 4330
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 4331
// line 4332
    typedef typename std::conditional<std::is_same<TStorageOut, __half>::value, float2, float4>::type TLlr;  // line 4333
    // static_assert(sizeof(TLlr) == sizeof(float4)); // line 4334
    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) ? true : false; // line 4335
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 4336
    { // line 4337
        enableTdi = false; // line 4338
    } // line 4339
// line 4340
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH) // line 4341
    tensor_ref<TComplexCompute>         tDataEqDft  (drvdUeGrpPrms.tInfoDataEqDft.pAddr      , drvdUeGrpPrms.tInfoDataEqDft.strides      ); // (NF*ND) // line 4342
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND) // line 4343
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides); // line 4344
    // clang-format on // line 4345
// line 4346
// line 4347
    thread_block const& thisThrdBlk = this_thread_block(); // line 4348
// line 4349
    // @todos: // line 4350
    // rename N_TONES_PER_PRB, N_SC to N_PRB_TONES // line 4351
    // rename N_BS_ANTS to N_BB_PORTS // line 4352
    // abbreviate _THREAD_ to _THRD_ to be consisten // line 4353
    // replace FREQ with TONES // line 4354
// line 4355
    //-------------------------------------------------------------------------------------------------------- // line 4356
    // Compute indices used for element access // line 4357
    const uint32_t N_THREADS = thisThrdBlk.size(); // line 4358
    const uint32_t THRD_IDX  = thisThrdBlk.thread_rank(); // line 4359
// line 4360
    // Indices used for read access from GMEM: frequency first, BB port next // line 4361
    // Y is laidout frequency first, so use threadIdx.x to read along frequency to perform a coalesced read // line 4362
    const uint32_t GMEM_RD_FREQ_IDX    = threadIdx.x % CUPHY_N_TONES_PER_PRB; // line 4363
// line 4364
    // Indices used for kernel shared memory access and writing to global memory: BB port first, frequency next // line 4365
    const uint32_t FREQ_IDX    = threadIdx.x; // line 4366
// line 4367
    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX; // line 4368
// line 4369
    // PRB index processed by this thread // line 4370
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 4371
// line 4372
    // Subcarrier sample location in global memory // line 4373
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX; // line 4374
// line 4375
    // const uint32_t chEqTimeInstIdx = 0; // @todo: add high mobility support i.e. handle multiple estimates of C in time // line 4376
// line 4377
    const uint32_t DATA_SYMB_IDX           = threadIdx.y; // line 4378
    const uint32_t DATA_SYMB_ABS_START_IDX = blockIdx.y * N_SYMBS_PER_THRD_BLK; // line 4379
    const uint32_t DATA_SYMB_ABS_IDX       = DATA_SYMB_ABS_START_IDX + DATA_SYMB_IDX; // line 4380
// line 4381
    if (DATA_SYMB_ABS_IDX >= nDataSym) return; // line 4382
// line 4383
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 4384
    { // line 4385
        if(!((SYMBOL_BITMASK>>dataSymLoc[DATA_SYMB_ABS_IDX])&1)) // line 4386
        { // line 4387
            return; // line 4388
        } // line 4389
    } // line 4390
// line 4391
    uint16_t dmrsIdx = 0; // line 4392
    if (enableTdi && nDmrsSym > 1) // line 4393
    { // line 4394
        while((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1]<dataSymLoc[DATA_SYMB_ABS_IDX])) // line 4395
        { // line 4396
            dmrsIdx++; // line 4397
        } // line 4398
    } // line 4399
// line 4400
    // Process // line 4401
    for(int layerIdx = 0; layerIdx < N_LAYERS; ++layerIdx) // line 4402
    { // line 4403
        // Load QAM info for each layer // line 4404
        uint8_t pamBitLen = qam[layerIdx] / 2; // line 4405
        TCompute reeDiagInv = type_convert<TCompute>(tReeDiagInv(GMEM_RD_FREQ_IDX, layerIdx, PRB_IDX, dmrsIdx)); // line 4406
        TComplexCompute softEst = tDataEqDft(GMEM_ABS_WR_FREQ_IDX + DATA_SYMB_ABS_IDX*nPrb*CUPHY_N_TONES_PER_PRB); // line 4407
//        /////DFT for DFT-s-OFDM///// // line 4408
//        TComplexCompute softEst = cuGet<TComplexCompute>(0); // line 4409
//        uint32_t sizeDft = nPrb*CUPHY_N_TONES_PER_PRB; // line 4410
//         // line 4411
//        for(uint32_t idxDft = 0; idxDft < sizeDft; idxDft++) // line 4412
//        { // line 4413
//            TComplexCompute coeffDft; // line 4414
//            coeffDft.x = (TCompute)cos(2 * M_PI / sizeDft * idxDft * GMEM_ABS_WR_FREQ_IDX); // line 4415
//            coeffDft.y = (TCompute)sin(2 * M_PI / sizeDft * idxDft * GMEM_ABS_WR_FREQ_IDX); // line 4416
//            softEst += (tDataEqDft(idxDft + DATA_SYMB_ABS_IDX*nPrb*CUPHY_N_TONES_PER_PRB) * coeffDft); // line 4417
//        } // line 4418
//        softEst.x *= (TCompute)(1/sqrt(sizeDft)); // line 4419
//        softEst.y *= (TCompute)(1/sqrt(sizeDft)); // line 4420
        ////////////////////////////////////////////////     // line 4421
// line 4422
        if(pamBitLen == 0) // line 4423
        { // line 4424
            // for pi/2 BPSK (cuphy_api.h: qamModOrder Value: 2,4,6,8 if transform precoding is disabled; 1,2,4,6,8 if transform precoding is enabled) // line 4425
            if(GMEM_ABS_WR_FREQ_IDX%2==1) // line 4426
            { // line 4427
                TComplexCompute coeff; // line 4428
                coeff.x = (TCompute)cos((-0.75f) * M_PI); // line 4429
                coeff.y = (TCompute)sin((-0.75f) * M_PI); // line 4430
                softEst = cuCmul(softEst, coeff); // line 4431
            } // line 4432
            else // line 4433
            { // line 4434
                TComplexCompute coeff; // line 4435
                coeff.x = (TCompute)cos((-0.25f) * M_PI); // line 4436
                coeff.y = (TCompute)sin((-0.25f) * M_PI); // line 4437
                softEst = cuCmul(softEst, coeff); // line 4438
            } // line 4439
        } // line 4440
        // Determine the output LLR address // line 4441
        TStorageOut* LLRdst = tLlr.addr + tLlr.offset(0 * MAX_BITS_PAM, // line 4442
                                                      layerIdx, // line 4443
                                                      GMEM_ABS_WR_FREQ_IDX, // line 4444
                                                      DATA_SYMB_ABS_IDX); // line 4445
        // Perform the soft demapping operation // line 4446
#if(EQ_SOFT_DEMAP_USE_TEX == 2) // line 4447
// line 4448
        ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,                         // PER_LAYER_THRD_IDX // line 4449
                                                              pamBitLen,                 // nPamBits // line 4450
                                                              reeDiagInv,                // noiseInv // line 4451
                                                              softEst,                   // softEst // line 4452
                                                              LLRdst);                   // LLR_output address // line 4453
// line 4454
// line 4455
#elif(EQ_SOFT_DEMAP_USE_TEX == 1) // line 4456
        // making sure layerIdx not // line 4457
        // Overrunning array pamBitLen of 2 bytes at byte offset 2 using index layerIdx (which evaluates to 2). // line 4458
        // coverity[overrun] // line 4459
        ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,                         // PER_LAYER_THRD_IDX // line 4460
                                                       pamBitLen,                 // nPamBits // line 4461
                                                       reeDiagInv,                // noiseInv // line 4462
                                                       softEst,                   // softEst // line 4463
                                                       LLRdst,                    // LLR_output address // line 4464
                                                       pStatDescr->demapper_tex); // texture object // line 4465
// line 4466
#endif // line 4467
    } // line 4468
} //eqMmseSoftDemapAfterDftKernel_v2 // line 4469
// line 4470
// Soft demapper for 64 antenna, one warp processes 64 ant's data // line 4471
// Per PRB equalizer coefficient application fused with soft demap // line 4472
// Inputs and outputs assumed to be column major // line 4473
// dimBlock: (N_BS_ANTS*N_PRB_TONES, N_THRD_BLK_DATA_SYMBS) // line 4474
// dimGrid : (N_PRB, N_DATA_SYMBS/N_THRD_BLK_DATA_SYMBS) // line 4475
// Note: NF = N_PRB_TONES * N_PRB // line 4476
template <typename TStorageIn, // line 4477
          typename TDataRx, // line 4478
          typename TStorageOut, // line 4479
          typename TCompute, // line 4480
          uint32_t N_LAYERS,             // # of layers (# of rows of C matrix) // line 4481
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block // line 4482
__device__ void // line 4483
eqMmseSoftDemapKernel_v3(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqSoftDemapDynDescr_t &dynDescr) // line 4484
{ // line 4485
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_SYMBS_PER_THRD_BLK = %u\n", // line 4486
                            __PRETTY_FUNCTION__, // line 4487
                            gridDim.x, gridDim.y, gridDim.z, // line 4488
                            blockDim.x, blockDim.y, blockDim.z, // line 4489
                            64, // line 4490
                            N_LAYERS, // line 4491
                            N_SYMBS_PER_THRD_BLK); // line 4492
    // Early exit check // line 4493
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be // line 4494
    // processed by this thread block does not exist in the UE group // line 4495
    // PRB index processed by this thread // line 4496
    const uint32_t PRB_IDX  = blockIdx.x; // line 4497
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z]; // line 4498
// line 4499
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX]; // line 4500
// line 4501
    const uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 4502
    if(PRB_IDX >= nPrb) return; // line 4503
// line 4504
    //-------------------------------------------------------------------------------------------------------- // line 4505
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 4506
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx; // line 4507
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn; // line 4508
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut; // line 4509
// line 4510
    typedef typename std::conditional<std::is_same<TStorageOut, __half>::value, float2, float4>::type TLlr;  // line 4511
    // static_assert(sizeof(TLlr) == sizeof(float4)); // line 4512
// line 4513
    // clang-format off // line 4514
    uint16_t startPrb   = drvdUeGrpPrms.startPrb; // line 4515
    uint8_t *dataSymLoc = drvdUeGrpPrms.dataSymLoc; // line 4516
    uint8_t *qam        = drvdUeGrpPrms.qam; // line 4517
    tensor_ref<const TComplexStorageIn> tCoef       (drvdUeGrpPrms.tInfoEqCoef.pAddr         , drvdUeGrpPrms.tInfoEqCoef.strides         ); // (N_LAYERS, N_BS_ANTS, NF, NH) // line 4518
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH) // line 4519
    tensor_ref<const TComplexDataRx>    tDataRx     (drvdUeGrpPrms.tInfoDataRx.pAddr         , drvdUeGrpPrms.tInfoDataRx.strides         ); // (NF, ND, N_BS_ANTS) // line 4520
    tensor_ref<TComplexStorageOut>      tDataEq     (drvdUeGrpPrms.tInfoDataEq.pAddr         , drvdUeGrpPrms.tInfoDataEq.strides         ); // (N_LAYERS, NF, ND) // line 4521
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND) // line 4522
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides); // line 4523
    // clang-format on // line 4524
// line 4525
    thread_block const& thisThrdBlk = this_thread_block(); // line 4526
// line 4527
    // @todos: // line 4528
    // rename N_TONES_PER_PRB, N_SC to N_PRB_TONES // line 4529
    // rename N_BS_ANTS to N_BB_PORTS // line 4530
    // abbreviate _THREAD_ to _THRD_ to be consisten // line 4531
    // replace FREQ with TONES // line 4532
// line 4533
    //-------------------------------------------------------------------------------------------------------- // line 4534
    // Dimensions // line 4535
    constexpr uint32_t N_BS_ANTS = 64; // Customized for 64 ANT // line 4536
    constexpr uint32_t N_IQ = 2; // 2 samples: 1 I + 1 Q // line 4537
    static_assert(N_BS_ANTS >= N_IQ, "Need N_IQ threads per PRB tone for soft demap compute"); // line 4538
// line 4539
    // Y         : Input data vector to be equalized // line 4540
    constexpr uint32_t N_ROWS_Y = N_BS_ANTS; // line 4541
    constexpr uint32_t N_COLS_Y = CUPHY_N_TONES_PER_PRB; // line 4542
// line 4543
    // if bs_ants > 32, use one warp with a loop. For 64 ants, use one warps iterating twice to do the dot product // line 4544
    constexpr uint32_t PRB_TONE_THRD_GRP_SIZE = (N_BS_ANTS > N_THREADS_PER_WARP) ? N_THREADS_PER_WARP : N_BS_ANTS; // line 4545
    static_assert(PRB_TONE_THRD_GRP_SIZE <= N_THREADS_PER_WARP, "using co-operative groups to compute an inner product across N_BS_ANTS"); // line 4546
// line 4547
    // C         : coefficient matrix // line 4548
    constexpr uint32_t N_ROWS_C = N_BS_ANTS; // line 4549
    constexpr uint32_t N_COLS_C = CUPHY_N_TONES_PER_PRB; // line 4550
// line 4551
    // ReeDiagInv: Inverse of the diagonal of residual error covariance matrix // line 4552
    // constexpr uint32_t N_ELEMS_REE_DIAG_INV = CUPHY_N_TONES_PER_PRB; // line 4553
// line 4554
    constexpr uint32_t N_INST = 2; // double buffer for pipelining // line 4555
// line 4556
    //-------------------------------------------------------------------------------------------------------- // line 4557
    // Compute indices used for element access // line 4558
    const uint32_t N_THREADS = thisThrdBlk.size(); // line 4559
    const uint32_t THRD_IDX  = thisThrdBlk.thread_rank(); // line 4560
// line 4561
    // Indices used for read access from GMEM: frequency first, BB port next // line 4562
    // Y is laidout frequency first, so use threadIdx.x to read along frequency to perform a coalesced read // line 4563
    const uint32_t GMEM_RD_FREQ_IDX    = threadIdx.x % CUPHY_N_TONES_PER_PRB; // line 4564
    const uint32_t GMEM_RD_BB_PORT_IDX = threadIdx.x / CUPHY_N_TONES_PER_PRB; // line 4565
// line 4566
    const uint32_t SMEM_WR_FREQ_IDX    = GMEM_RD_FREQ_IDX; // line 4567
    const uint32_t SMEM_WR_BB_PORT_IDX = GMEM_RD_BB_PORT_IDX; // line 4568
    // const uint32_t SMEM_WR_LAYER_IDX   = SMEM_WR_BB_PORT_IDX; // Needs boundary check with N_LAYERS // line 4569
// line 4570
    // Indices used for kernel shared memory access and writing to global memory: BB port first, frequency next // line 4571
    // uint32_t BB_PORT_IDX = threadIdx.x % N_BS_ANTS; // line 4572
    // uint32_t FREQ_IDX    = threadIdx.x / N_BS_ANTS; // line 4573
    const uint32_t BB_PORT_IDX = threadIdx.x & ((N_BS_ANTS >> 1) - 1); // line 4574
    const uint32_t FREQ_IDX    = threadIdx.x >> 5; // line 4575
// line 4576
    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX; // line 4577
// line 4578
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB; // line 4579
// line 4580
    // Subcarrier sample location in global memory // line 4581
    const uint32_t GMEM_ABS_RD_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_RD_FREQ_IDX + 12*startPrb; // line 4582
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX; // line 4583
// line 4584
    // const uint32_t chEqTimeInstIdx = 0; // @todo: add high mobility support i.e. handle multiple estimates of C in time // line 4585
// line 4586
    const uint32_t DATA_SYMB_IDX           = threadIdx.y; // line 4587
    const uint32_t DATA_SYMB_ABS_START_IDX = blockIdx.y * N_SYMBS_PER_THRD_BLK; // line 4588
    const uint32_t DATA_SYMB_ABS_IDX       = DATA_SYMB_ABS_START_IDX + DATA_SYMB_IDX; // line 4589
// line 4590
    const uint32_t SMEM_WR_DATA_SYMB_IDX = DATA_SYMB_IDX; // line 4591
// line 4592
    // 1 tile per PRB tone, each tile of size N_BS_ANTS // line 4593
    // The PRB tone thread group is used to compute the inner product across BB ports // line 4594
    thread_block_tile<PRB_TONE_THRD_GRP_SIZE> const& prbToneThrdGrp = // line 4595
        tiled_partition<PRB_TONE_THRD_GRP_SIZE>(thisThrdBlk); // line 4596
// line 4597
    const uint32_t PER_LAYER_THRD_IDX = prbToneThrdGrp.thread_rank(); // line 4598
// line 4599
    //-------------------------------------------------------------------------------------------------------- // line 4600
    // SMEM1 allocation: C[N_INST], Y[N_SYMBS_PER_THRD_BLK] are overlaid (C, Y objects are both of the same size) // line 4601
    constexpr uint32_t N_INST_SMEM       = (N_SYMBS_PER_THRD_BLK > N_INST) ? N_SYMBS_PER_THRD_BLK : N_INST; // line 4602
    constexpr uint32_t N_SMEM_BLK1_ELEMS = (((N_ROWS_C + 1) * N_COLS_C) * N_INST_SMEM); // line 4603
    __shared__ TComplexCompute smemBlk1[N_SMEM_BLK1_ELEMS]; // line 4604
// line 4605
    // SMEM2 allocation: ReeDiagInv // line 4606
    // constexpr uint32_t N_SMEM_BLK2_ELEMS = (N_ELEMS_REE_DIAG_INV + 1) * N_INST; // line 4607
    // __shared__ TCompute smemBlk2[N_SMEM_BLK2_ELEMS]; // line 4608
// line 4609
    constexpr uint32_t                                         SMEM_START_OFFSET_C = 0; // line 4610
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, N_INST> shC(&smemBlk1[SMEM_START_OFFSET_C]); // line 4611
// line 4612
    // Y ooverlaid with  C // line 4613
    constexpr uint32_t                                                       SMEM_START_OFFSET_Y = SMEM_START_OFFSET_C; // line 4614
    block_3D<TComplexCompute*, N_ROWS_Y + 1, N_COLS_Y, N_SYMBS_PER_THRD_BLK> shY(&smemBlk1[SMEM_START_OFFSET_Y]); // line 4615
// line 4616
    // constexpr uint32_t                                    SMEM_START_OFFSET_REE_DIAG_INV = 0; // line 4617
    // block_2D<TCompute*, N_ELEMS_REE_DIAG_INV + 1, N_INST> shReeDiagInv(&smemBlk2[SMEM_START_OFFSET_REE_DIAG_INV]); // line 4618
#if !EQ_SOFT_DEMAP_USE_TEX // line 4619
    // Storage for LLRs // line 4620
    __shared__ TLlr shLlr[CUPHY_N_TONES_PER_PRB * N_PAM_PER_QAM]; // [CUPHY_N_TONES_PER_PRB][N_PAM_PER_QAM]; // line 4621
    const uint32_t    LLR_START_IDX = FREQ_IDX * N_PAM_PER_QAM; // line 4622
// line 4623
    // 2 scratchpad buffers, each of size MAX_BITS_PAM: one to store softBits and other to store minDist // line 4624
    constexpr uint32_t PAM_LLR_COMP_WRK_BUF_LEN = 2 * MAX_BITS_PAM + 1; // line 4625
// line 4626
    __shared__ TCompute shWrkBuf[CUPHY_N_TONES_PER_PRB * N_IQ * PAM_LLR_COMP_WRK_BUF_LEN]; // line 4627
    const uint32_t      WRK_BUF_START_IDX = // line 4628
        ((FREQ_IDX * N_IQ) + PER_LAYER_THRD_IDX) * PAM_LLR_COMP_WRK_BUF_LEN; // line 4629
#endif // line 4630
// line 4631
    //-------------------------------------------------------------------------------------------------------- // line 4632
    // Load one time information: data to be equalized into shared memory // line 4633
// line 4634
    // Each per PRB tone thread group co-operates to compute an inner product across N_BS_ANTS. However, // line 4635
    // since data is laid out frequency first, use shared memory to transform from frequency first to BB port // line 4636
    // first order. // line 4637
    // Threads load gmemY[N_PRB_TONES][N_BS_ANTS][N_DATA_SYMBS_PER_THRD_BLK] to shmemY[N_BS_ANTS][N_PRB_TONES][N_DATA_SYMBS_PER_THRD_BLK] // line 4638
    shY(SMEM_WR_BB_PORT_IDX, SMEM_WR_FREQ_IDX, SMEM_WR_DATA_SYMB_IDX) = // line 4639
        type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, dataSymLoc[DATA_SYMB_ABS_IDX], GMEM_RD_BB_PORT_IDX)); // line 4640
    shY(SMEM_WR_BB_PORT_IDX + PRB_TONE_THRD_GRP_SIZE, SMEM_WR_FREQ_IDX, SMEM_WR_DATA_SYMB_IDX) = // line 4641
        type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, dataSymLoc[DATA_SYMB_ABS_IDX], GMEM_RD_BB_PORT_IDX + PRB_TONE_THRD_GRP_SIZE)); // line 4642
// line 4643
    thisThrdBlk.sync(); // line 4644
    // TComplexCompute Y = shY(BB_PORT_IDX, FREQ_IDX, DATA_SYMB_IDX); // line 4645
// line 4646
    //-------------------------------------------------------------------------------------------------------- // line 4647
    // Process // line 4648
#ifdef ENABLE_DEBUG // line 4649
    if((0 != blockIdx.x) || (0 != blockIdx.y)) return; // line 4650
#endif // line 4651
// line 4652
    //-------------------------------------------------------------------------------------------------------- // line 4653
    // Prefetch Coef for all N_SC subcarriers, all N_LAYERS and all N_BS_ANTS BB ports into registers // line 4654
// line 4655
    // Prologue // line 4656
    // Read coefficients, ReeDiagInv for the first iteration // line 4657
    uint32_t currIdx     = 0; // line 4658
    uint32_t nxtIdx      = currIdx ^ 0x1; // line 4659
    uint32_t layerIdx    = 0; // line 4660
    uint32_t nxtLayerIdx = layerIdx + 1; // line 4661
// line 4662
    TComplexCompute C; // line 4663
// line 4664
    // #pragma unroll // line 4665
    for(nxtLayerIdx = layerIdx + 1; nxtLayerIdx <= N_LAYERS; ++nxtLayerIdx) // line 4666
    { // line 4667
        // Load QAM info for each layer // line 4668
        uint8_t pamBitLen = qam[layerIdx] / 2; // line 4669
        TComplexCompute prod = {0}; // line 4670
        // #pragma unroll // line 4671
        for (uint32_t bbPortOffset = 0; bbPortOffset + PRB_TONE_THRD_GRP_SIZE <= N_BS_ANTS; bbPortOffset += PRB_TONE_THRD_GRP_SIZE) // line 4672
        { // line 4673
            TComplexCompute Y = shY(BB_PORT_IDX + bbPortOffset, FREQ_IDX, DATA_SYMB_IDX); // line 4674
// line 4675
            // Read coefficients, ReeDiagInv for the next iteration // line 4676
            if((0 == DATA_SYMB_IDX)) // line 4677
            { // line 4678
                // shC(BB_PORT_IDX, FREQ_IDX, nxtIdx) = // line 4679
                //     type_convert<TComplexCompute>(tCoef(BB_PORT_IDX, FREQ_IDX, nxtLayerIdx, PRB_IDX)); // line 4680
                C = type_convert<TComplexCompute>(tCoef(BB_PORT_IDX + bbPortOffset, PRB_IDX * 12 + FREQ_IDX, layerIdx, 0)); // line 4681
            } // line 4682
// line 4683
            // Apply coefficients of a given layer to Y // line 4684
// line 4685
            // Compute the product of coefficient vector C(0:N_BS_ANTS-1,freqIdx,layerIdx) with data vector // line 4686
            // Y(0:N_BS_ANTS-1,freqIdx,symbIdx) using a co-operative group of N_BS_ANTS. // line 4687
            // There is one such vector product per frequency bin // line 4688
            // TComplexCompute prod = shC(BB_PORT_IDX, FREQ_IDX, currIdx) * Y; // line 4689
            prod = cuCma(C, Y, prod); // line 4690
// line 4691
#ifdef ENABLE_DEBUG // line 4692
            printf("softDemap: C[%d][%d][%d][%d] = %f + j%f, y[%d][%d][%d] = %f + j%f, prod = %f + j%f\n", BB_PORT_IDX, FREQ_IDX, layerIdx, PRB_IDX, cuReal(shC(BB_PORT_IDX, FREQ_IDX, currIdx)), cuImag(shC(BB_PORT_IDX, FREQ_IDX, currIdx)), BB_PORT_IDX, FREQ_IDX, dataSymLoc(DATA_SYMB_ABS_IDX), cuReal(Y), cuImag(Y), cuReal(prod), cuImag(prod)); // line 4693
#endif // line 4694
        } // line 4695
// line 4696
        // Accumulate within the co-operative group of N_BS_ANTS threads to produce one element // line 4697
        // of the result: C*y // line 4698
        // Note that the result should be visible to all threads // line 4699
        TComplexCompute softEst = thrdGrpAllReduceSum<TComplexCompute, PRB_TONE_THRD_GRP_SIZE>(prbToneThrdGrp, prod); // line 4700
        TStorageOut* LLRdst = tLlr.addr + tLlr.offset(PER_LAYER_THRD_IDX * MAX_BITS_PAM, // line 4701
                                layerIdx, // line 4702
                                GMEM_ABS_WR_FREQ_IDX, // line 4703
                                DATA_SYMB_ABS_IDX); // line 4704
// line 4705
            TCompute noiseInv = tReeDiagInv(GMEM_RD_FREQ_IDX, layerIdx, PRB_IDX); // line 4706
// line 4707
#if EQ_SOFT_DEMAP_USE_TEX // line 4708
        ch_eq_soft_demapper_tex<TStorageOut, TCompute>(PER_LAYER_THRD_IDX,              // PER_LAYER_THRD_IDX // line 4709
                                                       pamBitLen,                       // nPamBits // line 4710
                                                       noiseInv,                        // noiseInv // line 4711
                                                       softEst,                         // softEst // line 4712
                                                       LLRdst,                          // LLR_output address // line 4713
                                                       pStatDescr->demapper_tex);       // texture object // line 4714
#else // line 4715
        ch_eq_soft_demapper<TStorageOut, TCompute>(PER_LAYER_THRD_IDX,               // PER_LAYER_THRD_IDX // line 4716
                                                   pamBitLen,                        // nPamBits // line 4717
                                                   noiseInv,                         // noiseInv // line 4718
                                                   softEst,                          // softEst // line 4719
                                                   layerIdx,                         // layerIdx // line 4720
                                                   shWrkBuf,                         // shWrkBuf // line 4721
                                                   shLlr,                            // shLlr // line 4722
                                                   GMEM_ABS_WR_FREQ_IDX,             // GMEM_ABS_WR_FREQ_IDX // line 4723
                                                   DATA_SYMB_ABS_IDX,                // DATA_SYMB_ABS_IDX // line 4724
                                                   LLR_START_IDX,                    // LLR_START_IDX // line 4725
                                                   WRK_BUF_START_IDX,                // WRK_BUF_START_IDX // line 4726
                                                   reinterpret_cast<TLlr*>(LLRdst)); // LLR output address // line 4727
#endif // line 4728
// line 4729
        if (pStatDescr->enableDebugEqOutput) { // line 4730
            // Pick one of the N_BS_ANTS threads to store the resulting soft estimate // line 4731
            if(2 == PER_LAYER_THRD_IDX) tDataEq(layerIdx, GMEM_ABS_WR_FREQ_IDX, DATA_SYMB_ABS_IDX) = type_convert<TComplexStorageOut>(softEst); // line 4732
        } // line 4733
// line 4734
        currIdx = nxtIdx; // line 4735
        nxtIdx ^= 0x1; // line 4736
        layerIdx = nxtLayerIdx; // line 4737
    } // line 4738
} // line 4739
// line 4740
template <typename TStorageIn, // line 4741
          typename TDataRx, // line 4742
          typename TStorageOut, // line 4743
          typename TCompute, // line 4744
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix) // line 4745
          uint16_t SYMBOL_BITMASK>        // line 4746
__launch_bounds__(CUPHY_N_TONES_PER_PRB * OFDM_SYMBOLS_PER_SLOT) // line 4747
__global__ void // line 4748
eqMmseSoftDemapKernel(puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr) // line 4749
{ // line 4750
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u\n", // line 4751
                           __PRETTY_FUNCTION__, // line 4752
                           gridDim.x, gridDim.y, gridDim.z, // line 4753
                           blockDim.x, blockDim.y, blockDim.z, // line 4754
                           N_BS_ANTS); // line 4755
    eqMmseSoftDemapKernel_v4<TStorageIn, // line 4756
                             TDataRx, // line 4757
                             TStorageOut, // line 4758
                             TCompute, // line 4759
                             N_BS_ANTS, // line 4760
                             SYMBOL_BITMASK>(pStatDescr, dynDescr); // line 4761
} // line 4762
// line 4763
// line 4764
template <typename TStorageIn, // line 4765
          typename TDataRx, // line 4766
          typename TStorageOut, // line 4767
          typename TCompute, // line 4768
          uint32_t N_BS_ANTS, // # of BS antenna (# of cols of C matrix) // line 4769
          uint32_t N_SYMBS_PER_THRD_BLK, // # of data symbols processed by a thread block // line 4770
          uint16_t SYMBOL_BITMASK> // line 4771
__global__ void // line 4772
eqMmseSoftDemapAfterDftKernel(puschRxChEqStatDescr_t* pStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr) // line 4773
{ // line 4774
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_SYMBS_PER_THRD_BLK = %u\n", // line 4775
                           __PRETTY_FUNCTION__, // line 4776
                           gridDim.x, gridDim.y, gridDim.z, // line 4777
                           blockDim.x, blockDim.y, blockDim.z, // line 4778
                           N_BS_ANTS, // line 4779
                           N_SYMBS_PER_THRD_BLK); // line 4780
// line 4781
    eqMmseSoftDemapAfterDftKernel_v2<TStorageIn, // line 4782
                                     TDataRx, // line 4783
                                     TStorageOut, // line 4784
                                     TCompute, // line 4785
                                     N_BS_ANTS, // line 4786
                                     N_SYMBS_PER_THRD_BLK, // line 4787
                                     SYMBOL_BITMASK>(pStatDescr, pDynDescr); // line 4788
} //eqMmseSoftDemapAfterDftKernel // line 4789
// line 4790
template <typename TStorageIn, // line 4791
          typename TDataRx, // line 4792
          typename TStorageOut, // line 4793
          typename TCompute, // line 4794
          uint32_t N_LAYERS,  // # of layers (# of rows of C matrix) // line 4795
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block // line 4796
__global__ void // line 4797
eqMmseSoftDemapKernel_64R(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr) // line 4798
{ // line 4799
    eqMmseSoftDemapKernel_v3<TStorageIn, // line 4800
                            TDataRx, // line 4801
                            TStorageOut, // line 4802
                            TCompute, // line 4803
                            N_LAYERS, // line 4804
                            N_SYMBS_PER_THRD_BLK>(pStatDescr, dynDescr); // line 4805
} // line 4806
// line 4807
template <uint32_t N_LAYERS, // line 4808
          uint32_t N_THRD_BLK_TONES, // line 4809
          uint32_t N_TONES_PER_ITER> // # of layers (# of cols in H matrix) // line 4810
void // line 4811
puschRxChEq::coefCompMassiveMimoKernelLaunchGeo(uint16_t nPrb, // line 4812
                                                uint16_t nUeGrps, // line 4813
                                                dim3&    gridDim, // line 4814
                                                dim3&    blockDim) // line 4815
{ // line 4816
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES); // line 4817
    // (N_BS_ANTS+N_LAYERS) > (N_BS_ANTS*N_LAYERS) if N_LAYERS = 1 // line 4818
    // const uint32_t N_THRDS_PER_TONE = std::max(N_BS_ANTS * N_LAYERS, N_BS_ANTS + N_LAYERS); // line 4819
    // const uint32_t N_THRDS_PER_TONE = round_up_to_next<uint32_t>(N_BS_ANTS + (2 * N_LAYERS), N_THREADS_PER_WARP); // line 4820
    // const uint32_t     N_THRDS_PER_TONE   = N_BS_ANTS + (2 * N_LAYERS); // line 4821
// line 4822
    const uint32_t N_THRDS_PER_TONE = N_LAYERS * N_LAYERS; // line 4823
// line 4824
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size"); // line 4825
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block"); // line 4826
// line 4827
    gridDim  = dim3(N_THRD_BLK_PER_PRB, nPrb, nUeGrps); // line 4828
    blockDim = dim3(N_THRDS_PER_TONE, N_TONES_PER_ITER); // line 4829
// line 4830
#ifdef ENABLE_DEBUG // line 4831
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 4832
#endif // line 4833
} // line 4834
// line 4835
// line 4836
#ifndef FAST_COMPILE // line 4837
template <typename TStorageIn, // line 4838
          typename TStorageOut, // line 4839
          typename TCompute, // line 4840
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix) // line 4841
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix) // line 4842
void // line 4843
puschRxChEq::eqMmseCoefCompMassiveMimo(uint16_t                     nPrb, // line 4844
                                       uint16_t                     nUeGrps, // line 4845
                                       cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 4846
{ // line 4847
    constexpr uint32_t N_THRD_BLK_TONES = 1; // CUPHY_N_TONES_PER_PRB; // line 4848
    constexpr uint32_t N_TONES_PER_ITER = 1; // 12; // line 4849
// line 4850
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size"); // line 4851
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block"); // line 4852
// line 4853
    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompMassiveMimoKernel_v1<TStorageIn, // line 4854
                                                                                  TStorageOut, // line 4855
                                                                                  TCompute, // line 4856
                                                                                  N_BS_ANTS, // line 4857
                                                                                  N_LAYERS, // line 4858
                                                                                  N_THRD_BLK_TONES, // line 4859
                                                                                  N_TONES_PER_ITER>); // line 4860
// line 4861
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 4862
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 4863
// line 4864
    dim3 blockDim, gridDim; // line 4865
    coefCompMassiveMimoKernelLaunchGeo<N_LAYERS, // line 4866
                                       N_THRD_BLK_TONES, // line 4867
                                       N_TONES_PER_ITER>(nPrb, nUeGrps, gridDim, blockDim); // line 4868
// line 4869
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 4870
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 4871
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 4872
// line 4873
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 4874
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 4875
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 4876
// line 4877
    kernelNodeParamsDriver.extra          = nullptr; // line 4878
// line 4879
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 4880
} // line 4881
// line 4882
template <uint32_t N_THRD_BLK_PER_PRB, // # of thread blocks needed to process 1 PRB (12 subcarriers) // line 4883
          uint32_t N_TONES_PER_ITER,   // # of frequency bins processed in 1 iteration by the thread block // line 4884
          uint32_t N_THRDS_PER_TONE>   // # of threads needed to process 1 tone (1 subcarrier) // line 4885
void // line 4886
puschRxChEq::coefCompHighMimoKernelLaunchGeo(uint16_t nPrb, // line 4887
                                             uint16_t nUeGrps, // line 4888
                                             dim3&    gridDim, // line 4889
                                             dim3&    blockDim) // line 4890
{ // line 4891
    gridDim  = dim3(N_THRD_BLK_PER_PRB, nPrb, nUeGrps); // line 4892
    blockDim = dim3(N_THRDS_PER_TONE, N_TONES_PER_ITER); // line 4893
// line 4894
#ifdef ENABLE_DEBUG // line 4895
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 4896
#endif // line 4897
} // line 4898
// line 4899
template <typename TStorageIn, // line 4900
          typename TStorageOut, // line 4901
          typename TCompute, // line 4902
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix) // line 4903
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix) // line 4904
void // line 4905
puschRxChEq::eqMmseCoefCompHighMimo(uint16_t                     nPrb, // line 4906
                                    uint16_t                     nUeGrps, // line 4907
                                    cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 4908
{ // line 4909
#if(EQ_COEF_COMP_H_MIMO_VER == 1) // line 4910
    constexpr uint32_t N_THRD_BLK_TONES   = 6; // CUPHY_N_TONES_PER_PRB; // line 4911
    constexpr uint32_t N_TONES_PER_ITER   = 2; // 12; // line 4912
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES); // line 4913
    // (N_BS_ANTS+N_LAYERS) > (N_BS_ANTS*N_LAYERS) if N_LAYERS = 1 // line 4914
    const uint32_t N_THRDS_PER_TONE = std::max(N_BS_ANTS * N_LAYERS, N_BS_ANTS + N_LAYERS); // line 4915
#elif(EQ_COEF_COMP_H_MIMO_VER == 2) // line 4916
    constexpr uint32_t N_THRD_BLK_TONES   = 6; // 3;// 6; // line 4917
    constexpr uint32_t N_TONES_PER_ITER   = 2; // 1;// 2; // line 4918
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES); // line 4919
    // const uint32_t N_THRDS_PER_TONE = round_up_to_next<uint32_t>(N_BS_ANTS + (2 * N_LAYERS), N_THREADS_PER_WARP); // line 4920
    const uint32_t N_THRDS_PER_TONE = N_BS_ANTS + (2 * N_LAYERS); // width of the augmented matrix to be factorized // line 4921
#endif // line 4922
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size"); // line 4923
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block"); // line 4924
// line 4925
    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompHighMimoKernel<TStorageIn, // line 4926
                                                                            TStorageOut, // line 4927
                                                                            TCompute, // line 4928
                                                                            N_BS_ANTS, // line 4929
                                                                            N_LAYERS, // line 4930
                                                                            N_THRD_BLK_TONES, // line 4931
                                                                            N_TONES_PER_ITER>); // line 4932
// line 4933
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 4934
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 4935
// line 4936
    dim3 blockDim, gridDim; // line 4937
    coefCompHighMimoKernelLaunchGeo<N_THRD_BLK_PER_PRB, // line 4938
                                    N_TONES_PER_ITER, // line 4939
                                    N_THRDS_PER_TONE>(nPrb, nUeGrps, gridDim, blockDim); // line 4940
// line 4941
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 4942
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 4943
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 4944
// line 4945
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 4946
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 4947
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 4948
// line 4949
    kernelNodeParamsDriver.extra          = nullptr; // line 4950
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 4951
} // line 4952
#endif // line 4953
// line 4954
template <uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix) // line 4955
          uint32_t N_LAYERS,  // # of layers (# of cols in H matrix) // line 4956
          uint32_t N_FREQ_BINS_PER_ITER> // line 4957
void puschRxChEq::coefCompLowMimoKernelLaunchGeo(uint16_t nPrb, // line 4958
                                                 uint16_t nUeGrps, // line 4959
                                                 dim3&    gridDim, // line 4960
                                                 dim3&    blockDim) // line 4961
{ // line 4962
    constexpr uint32_t N_THREADS_PER_FREQ_BIN = getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>(); // line 4963
// line 4964
    gridDim  = dim3(nPrb, nUeGrps); // line 4965
    blockDim = dim3(N_THREADS_PER_FREQ_BIN, N_FREQ_BINS_PER_ITER); // line 4966
// line 4967
#ifdef ENABLE_DEBUG // line 4968
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 4969
#endif // line 4970
} // line 4971
// line 4972
template <typename TStorageIn, // line 4973
          typename TStorageOut, // line 4974
          typename TCompute, // line 4975
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix) // line 4976
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix) // line 4977
void // line 4978
puschRxChEq::eqMmseCoefCompLowMimo(uint16_t                     nPrb, // line 4979
                                   uint16_t                     nUeGrps, // line 4980
                                   cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 4981
{ // line 4982
    constexpr uint32_t N_FREQ_BINS_PER_ITER = 4; // 12; // line 4983
// line 4984
    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompLowMimoKernel<TStorageIn, // line 4985
                                                                           TStorageOut, // line 4986
                                                                           TCompute, // line 4987
                                                                           N_BS_ANTS, // line 4988
                                                                           N_LAYERS, // line 4989
                                                                           N_FREQ_BINS_PER_ITER>); // line 4990
// line 4991
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 4992
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 4993
// line 4994
    dim3 blockDim, gridDim; // line 4995
    coefCompLowMimoKernelLaunchGeo<N_BS_ANTS, // line 4996
                                   N_LAYERS, // line 4997
                                   N_FREQ_BINS_PER_ITER>(nPrb, nUeGrps, gridDim, blockDim); // line 4998
// line 4999
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 5000
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 5001
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 5002
// line 5003
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 5004
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 5005
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 5006
// line 5007
    kernelNodeParamsDriver.extra          = nullptr; // line 5008
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 5009
} // line 5010
// line 5011
void puschRxChEq::softDemapKernelLaunchGeo(uint8_t  Nd, // line 5012
                                           uint16_t nPrb, // line 5013
                                           uint16_t nLayers, // line 5014
                                           uint16_t nUeGrps, // line 5015
                                           dim3&    gridDim, // line 5016
                                           dim3&    blockDim) // line 5017
{ // line 5018
    gridDim = dim3(nPrb, nLayers, nUeGrps); // line 5019
    blockDim = dim3(CUPHY_N_TONES_PER_PRB, Nd); // line 5020
// line 5021
#ifdef ENABLE_DEBUG // line 5022
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 5023
#endif // line 5024
} // line 5025
// line 5026
// line 5027
template <uint32_t N_SYMBS_PER_THRD_BLK> // line 5028
void puschRxChEq::softDemapAfterDftKernelLaunchGeo(uint8_t  Nd, // line 5029
                                           uint16_t nPrb, // line 5030
                                           uint16_t nUeGrps, // line 5031
                                           dim3&    gridDim, // line 5032
                                           dim3&    blockDim) // line 5033
{ // line 5034
    // Number of frequency bins processed by a thread block // line 5035
    constexpr uint32_t N_FREQ_BINS_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB; // line 5036
    // Ensure max(N_BS_ANTS, N_LAYERS) threads exist per PRB tone // line 5037
    constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_FREQ_BINS_PER_THRD_BLK; // line 5038
    // Ensure total number of threads remains less than/equal to 1024 // line 5039
    static_assert((N_SYMBS_PER_THRD_BLK * N_XTHRDS_PER_THRD_BLK) <= 1024,"invalid launch configuration for soft demapper kernel"); // line 5040
// line 5041
    gridDim  = dim3(nPrb, (Nd + N_SYMBS_PER_THRD_BLK - 1) / N_SYMBS_PER_THRD_BLK, nUeGrps); // line 5042
    blockDim = dim3(N_XTHRDS_PER_THRD_BLK, N_SYMBS_PER_THRD_BLK); // line 5043
// line 5044
#ifdef ENABLE_DEBUG // line 5045
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 5046
#endif // line 5047
} // puschRxChEq::softDemapAfterDftKernelLaunchGeo // line 5048
// line 5049
template <uint32_t N_SYMBS_PER_THRD_BLK> // line 5050
void puschRxChEq::softDemapKernelLaunchGeo_64R(uint8_t  Nd, // line 5051
                                           uint16_t nPrb, // line 5052
                                           uint16_t nUeGrps, // line 5053
                                           dim3&    gridDim, // line 5054
                                           dim3&    blockDim) // line 5055
{ // line 5056
    constexpr uint32_t N_BS_ANTS = 64; // line 5057
    // Number of frequency bins processed by a thread block // line 5058
    constexpr uint32_t N_FREQ_BINS_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB; // line 5059
    // Ensure max(N_BS_ANTS, N_LAYERS) threads exist per PRB tone // line 5060
    constexpr uint32_t N_XTHRDS_PER_THRD_BLK = (N_BS_ANTS / 2) * N_FREQ_BINS_PER_THRD_BLK; // line 5061
    // Ensure total number of threads remains less than/equal to 1024 // line 5062
    static_assert((N_SYMBS_PER_THRD_BLK * N_XTHRDS_PER_THRD_BLK) <= 1024,"invalid launch configuration for soft demapper kernel"); // line 5063
// line 5064
    gridDim  = dim3(nPrb, (Nd + N_SYMBS_PER_THRD_BLK - 1) / N_SYMBS_PER_THRD_BLK, nUeGrps); // line 5065
    blockDim = dim3(N_XTHRDS_PER_THRD_BLK, N_SYMBS_PER_THRD_BLK); // line 5066
// line 5067
#ifdef ENABLE_DEBUG // line 5068
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z); // line 5069
#endif // line 5070
} // line 5071
// line 5072
template <typename TStorageIn, // line 5073
          typename TDataRx, // line 5074
          typename TStorageOut, // line 5075
          typename TCompute, // line 5076
          uint32_t N_BS_ANTS> // line 5077
void // line 5078
puschRxChEq::eqMmseSoftDemap(uint8_t                      Nd, // line 5079
                             uint16_t                     nPrb, // line 5080
                             uint16_t                     nLayers, // line 5081
                             uint16_t                     nUeGrps, // line 5082
                             uint16_t                     symbolBitmask, // line 5083
                             cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 5084
{ // line 5085
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 5086
// line 5087
    if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 5088
    { // line 5089
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK; // line 5090
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel<TStorageIn, // line 5091
                                                                         TDataRx, // line 5092
                                                                         TStorageOut, // line 5093
                                                                         TCompute, // line 5094
                                                                         N_BS_ANTS, // line 5095
                                                                         SYMBOL_BITMASK>); //full-slot processing // line 5096
// line 5097
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5098
    } // line 5099
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) // line 5100
    { // line 5101
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK; // line 5102
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel<TStorageIn, // line 5103
                                                                         TDataRx, // line 5104
                                                                         TStorageOut, // line 5105
                                                                         TCompute, // line 5106
                                                                         N_BS_ANTS, // line 5107
                                                                         SYMBOL_BITMASK>); //early-HARQ processing // line 5108
// line 5109
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5110
    } // line 5111
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS) // line 5112
    { // line 5113
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS; // line 5114
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel<TStorageIn, // line 5115
                                                                         TDataRx, // line 5116
                                                                         TStorageOut, // line 5117
                                                                         TCompute, // line 5118
                                                                         N_BS_ANTS, // line 5119
                                                                         SYMBOL_BITMASK>); //early-HARQ processing // line 5120
// line 5121
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5122
    } // line 5123
// line 5124
    dim3 blockDim, gridDim; // line 5125
    softDemapKernelLaunchGeo(Nd, nPrb, nLayers, nUeGrps, gridDim, blockDim); // line 5126
// line 5127
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 5128
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 5129
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 5130
// line 5131
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 5132
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 5133
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 5134
// line 5135
    kernelNodeParamsDriver.extra          = nullptr; // line 5136
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 5137
} //eqMmseSoftDemap // line 5138
// line 5139
template <typename TStorageIn, // line 5140
          typename TDataRx, // line 5141
          typename TStorageOut, // line 5142
          typename TCompute, // line 5143
          unsigned int FftSize,  // line 5144
          uint Arch> // line 5145
void* getIdftFFT(uint16_t symbolBitmask, dim3& block_dim, uint& shared_memory_size) // line 5146
{ // line 5147
    using namespace cufftdx; // line 5148
// line 5149
    using FFT = decltype(Size<FftSize>() + Precision<float>() + Type<fft_type::c2c>() // line 5150
                        + Direction<fft_direction::inverse>() + FFTsPerBlock<1>() // line 5151
                        + ElementsPerThread<16>() + SM<Arch>() + Block()); // line 5152
// line 5153
    block_dim = FFT::block_dim; // line 5154
// line 5155
    shared_memory_size = FFT::shared_memory_size; // line 5156
// line 5157
#ifdef ENABLE_DEBUG // line 5158
    NVLOGI_FMT(NVLOG_PUSCH, "{}: workspace[{}]FFT::max_threads_per_block[{}][{} {} {}]FFT::storage_size[{}]FFT::elements_per_thread[{}]grid_dim[{} {} {}]", __FUNCTION__, (int)FFT::requires_workspace, FFT::max_threads_per_block, block_dim.x, block_dim.y, block_dim.z, FFT::storage_size, FFT::elements_per_thread, grid_dim.x, grid_dim.y, grid_dim.z); // line 5159
#endif // line 5160
    if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) // line 5161
    {    // line 5162
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK; // line 5163
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>); // line 5164
    } // line 5165
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS) // line 5166
    {    // line 5167
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS; // line 5168
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>); // line 5169
    } // line 5170
    else //if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 5171
    {    // line 5172
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK; // line 5173
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>); // line 5174
    } // line 5175
// line 5176
} // line 5177
// line 5178
template <typename TStorageIn, // line 5179
          typename TDataRx, // line 5180
          typename TStorageOut, // line 5181
          typename TCompute> // line 5182
void puschRxChEq::eqMmseSoftDemapIdft(uint8_t                      Nd, // line 5183
                                      uint16_t                     nPrb, // line 5184
                                      uint16_t                     nUeGrps, // line 5185
                                      uint16_t                     symbolBitmask,  // line 5186
                                      uint                         cudaDeviceArch, // line 5187
                                      cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 5188
{ // line 5189
    dim3  grid_dim = dim3(Nd, 1, nUeGrps); //Idft // line 5190
    dim3  block_dim; // line 5191
    uint  shared_memory_size; // line 5192
    void* kernelPtr = nullptr; // line 5193
// line 5194
    // Lambda to select FFT size and assign kernelPtr // line 5195
    auto selectFftAndKernel = [&](auto archConst) { // line 5196
        using ArchT = decltype(archConst); // line 5197
        constexpr uint arch = ArchT::value; // line 5198
        if(nPrb <= 5) { // line 5199
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT128, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5200
        } else if(nPrb <= 10) { // line 5201
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT256, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5202
        } else if(nPrb <= 21) { // line 5203
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT512, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5204
        } else if(nPrb <= 42) { // line 5205
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT1024, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5206
        } else if(nPrb <= 85) { // line 5207
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT2048, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5208
        } else if(nPrb <= 170) { // line 5209
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT4096, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5210
        } else { // line 5211
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT8192, arch>(symbolBitmask, block_dim, shared_memory_size); // line 5212
        } // line 5213
    }; // line 5214
// line 5215
    switch(cudaDeviceArch) // line 5216
    { // line 5217
        case 800: // line 5218
            selectFftAndKernel(std::integral_constant<uint, 800>{}); // line 5219
            break; // line 5220
        case 900:  // line 5221
            selectFftAndKernel(std::integral_constant<uint, 900>{}); // line 5222
            break; // line 5223
        case 1000: // line 5224
            selectFftAndKernel(std::integral_constant<uint, 1000>{}); // line 5225
            break; // line 5226
        case 1200: // line 5227
            selectFftAndKernel(std::integral_constant<uint, 1200>{}); // line 5228
            break; // line 5229
        case 1210: // line 5230
            selectFftAndKernel(std::integral_constant<uint, 1210>{}); // line 5231
            break; // line 5232
        default: // line 5233
        { // line 5234
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: cudaDeviceArch {} is not supported", __FUNCTION__, cudaDeviceArch); // line 5235
        } // line 5236
    } // line 5237
    if(kernelPtr) // line 5238
    { // line 5239
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&launchCfg.kernelNodeParamsDriver.func, kernelPtr));} // line 5240
        launchCfg.kernelNodeParamsDriver.blockDimX = block_dim.x; // line 5241
        launchCfg.kernelNodeParamsDriver.blockDimY = block_dim.y; // line 5242
        launchCfg.kernelNodeParamsDriver.blockDimZ = block_dim.z; // line 5243
        launchCfg.kernelNodeParamsDriver.gridDimX  = grid_dim.x; // line 5244
        launchCfg.kernelNodeParamsDriver.gridDimY  = grid_dim.y; // line 5245
        launchCfg.kernelNodeParamsDriver.gridDimZ  = grid_dim.z; // line 5246
        launchCfg.kernelNodeParamsDriver.sharedMemBytes = shared_memory_size; // line 5247
        launchCfg.kernelNodeParamsDriver.extra     = NULL; // line 5248
    } // line 5249
} //puschRxChEq::eqMmseSoftDemapIdft // line 5250
// line 5251
template <typename TStorageIn, // line 5252
          typename TDataRx, // line 5253
          typename TStorageOut, // line 5254
          typename TCompute, // line 5255
          uint32_t N_BS_ANTS, // # of BS antenna (# of cols of C matrix) // line 5256
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block // line 5257
void puschRxChEq::eqMmseSoftDemapAfterDft(uint8_t                      Nd, // line 5258
                                          uint16_t                     nPrb, // line 5259
                                          uint16_t                     nUeGrps, // line 5260
                                          uint16_t                     symbolBitmask, // line 5261
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 5262
{ // line 5263
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 5264
    if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 5265
    { // line 5266
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK; // line 5267
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn, // line 5268
                                                                                 TDataRx, // line 5269
                                                                                 TStorageOut, // line 5270
                                                                                 TCompute, // line 5271
                                                                                 N_BS_ANTS, // line 5272
                                                                                 N_SYMBS_PER_THRD_BLK, // line 5273
                                                                                 SYMBOL_BITMASK>); // line 5274
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5275
    } // line 5276
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) // line 5277
    { // line 5278
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK; // line 5279
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn, // line 5280
                                                                                 TDataRx, // line 5281
                                                                                 TStorageOut, // line 5282
                                                                                 TCompute, // line 5283
                                                                                 N_BS_ANTS, // line 5284
                                                                                 N_SYMBS_PER_THRD_BLK, // line 5285
                                                                                 SYMBOL_BITMASK>); // line 5286
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5287
    } // line 5288
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS) // line 5289
    { // line 5290
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS; // line 5291
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn, // line 5292
                                                                                 TDataRx, // line 5293
                                                                                 TStorageOut, // line 5294
                                                                                 TCompute, // line 5295
                                                                                 N_BS_ANTS, // line 5296
                                                                                 N_SYMBS_PER_THRD_BLK, // line 5297
                                                                                 SYMBOL_BITMASK>); // line 5298
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5299
    } // line 5300
// line 5301
    dim3 blockDim, gridDim; // line 5302
    softDemapAfterDftKernelLaunchGeo<N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, gridDim, blockDim); // line 5303
// line 5304
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 5305
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 5306
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 5307
// line 5308
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 5309
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 5310
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 5311
// line 5312
    kernelNodeParamsDriver.extra          = nullptr; // line 5313
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 5314
} //puschRxChEq::eqMmseSoftDemapAfterDft // line 5315
// line 5316
template <typename TStorageIn, // line 5317
          typename TDataRx, // line 5318
          typename TStorageOut, // line 5319
          typename TCompute, // line 5320
          uint32_t N_LAYERS,  // # of layers (# of rows of C matrix) // line 5321
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block // line 5322
void // line 5323
puschRxChEq::eqMmseSoftDemap_64R(uint8_t                      Nd, // line 5324
                                uint16_t                     nPrb, // line 5325
                                uint16_t                     nUeGrps, // line 5326
                                cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 5327
{ // line 5328
    // constexpr N_BS_ANTS = 64; // line 5329
    void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel_64R<TStorageIn, // line 5330
                                                                        TDataRx, // line 5331
                                                                        TStorageOut, // line 5332
                                                                        TCompute, // line 5333
                                                                        N_LAYERS, // line 5334
                                                                        N_SYMBS_PER_THRD_BLK>); // line 5335
// line 5336
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver; // line 5337
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} // line 5338
// line 5339
    dim3 blockDim, gridDim; // line 5340
    softDemapKernelLaunchGeo_64R<N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, gridDim, blockDim); // line 5341
// line 5342
    kernelNodeParamsDriver.blockDimX = blockDim.x; // line 5343
    kernelNodeParamsDriver.blockDimY = blockDim.y; // line 5344
    kernelNodeParamsDriver.blockDimZ = blockDim.z; // line 5345
// line 5346
    kernelNodeParamsDriver.gridDimX = gridDim.x; // line 5347
    kernelNodeParamsDriver.gridDimY = gridDim.y; // line 5348
    kernelNodeParamsDriver.gridDimZ = gridDim.z; // line 5349
// line 5350
    kernelNodeParamsDriver.extra          = nullptr; // line 5351
    kernelNodeParamsDriver.sharedMemBytes = 0; // line 5352
} // line 5353
// line 5354
template <typename TStorageIn, typename TStorageOut, typename TCompute> // line 5355
void puschRxChEq::coefCompKernelSelectL0(uint16_t                     nBSAnts, // line 5356
                                         uint8_t                      nLayers, // line 5357
                                         uint16_t                     nPrb, // line 5358
                                         uint16_t                     nUeGrps, // line 5359
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 5360
{ // line 5361
    // Low MIMO regime // line 5362
  if(((8 == nBSAnts) || (7 == nBSAnts) || (6 == nBSAnts) || (5 == nBSAnts) || (4 == nBSAnts) || (3 == nBSAnts) || (2 == nBSAnts) || (1 == nBSAnts) )) // line 5363
    { // line 5364
        switch(nBSAnts) // line 5365
        { // line 5366
        // nBSAnts == 8 // line 5367
        case 8: { // line 5368
            constexpr uint32_t N_BS_ANTS = 8; // # of BS antenna (# of rows in H matrix) // line 5369
// line 5370
            switch(nLayers) // line 5371
            { // line 5372
            // nLayers == 8 // line 5373
            case 8: { // line 5374
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix) // line 5375
		eqMmseCoefCompLowMimo<TStorageIn, // line 5376
				      TStorageOut, // line 5377
				      TCompute, // line 5378
				      N_BS_ANTS, // line 5379
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5380
                break; // line 5381
            } // line 5382
            // nLayers == 7 // line 5383
            case 7: { // line 5384
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix) // line 5385
		eqMmseCoefCompLowMimo<TStorageIn, // line 5386
				      TStorageOut, // line 5387
				      TCompute, // line 5388
				      N_BS_ANTS, // line 5389
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5390
                break; // line 5391
            } // line 5392
            // nLayers == 6 // line 5393
            case 6: { // line 5394
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix) // line 5395
		eqMmseCoefCompLowMimo<TStorageIn, // line 5396
				      TStorageOut, // line 5397
				      TCompute, // line 5398
				      N_BS_ANTS, // line 5399
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5400
                break; // line 5401
            } // line 5402
            // nLayers == 5 // line 5403
            case 5: { // line 5404
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix) // line 5405
		eqMmseCoefCompLowMimo<TStorageIn, // line 5406
				      TStorageOut, // line 5407
				      TCompute, // line 5408
				      N_BS_ANTS, // line 5409
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5410
                break; // line 5411
            } // line 5412
            // nLayers == 4 // line 5413
            case 4: { // line 5414
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5415
		eqMmseCoefCompLowMimo<TStorageIn, // line 5416
				      TStorageOut, // line 5417
				      TCompute, // line 5418
				      N_BS_ANTS, // line 5419
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5420
                break; // line 5421
            } // line 5422
            // nLayers == 3 // line 5423
            case 3: { // line 5424
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5425
		eqMmseCoefCompLowMimo<TStorageIn, // line 5426
				      TStorageOut, // line 5427
				      TCompute, // line 5428
				      N_BS_ANTS, // line 5429
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5430
                break; // line 5431
            } // line 5432
            // nLayers == 2 // line 5433
            case 2: { // line 5434
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5435
		eqMmseCoefCompLowMimo<TStorageIn, // line 5436
				      TStorageOut, // line 5437
				      TCompute, // line 5438
				      N_BS_ANTS, // line 5439
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5440
                break; // line 5441
            } // line 5442
	   // nLayers == 1 // line 5443
            case 1: { // line 5444
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5445
		eqMmseCoefCompLowMimo<TStorageIn, // line 5446
				      TStorageOut, // line 5447
				      TCompute, // line 5448
				      N_BS_ANTS, // line 5449
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5450
                break; // line 5451
            } // line 5452
            default: { // line 5453
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5454
                break; // line 5455
            } // line 5456
            } // line 5457
// line 5458
            break; // line 5459
        } // line 5460
        // nBSAnts == 7 // line 5461
        case 7: { // line 5462
            constexpr uint32_t N_BS_ANTS = 7; // # of BS antenna (# of rows in H matrix) // line 5463
// line 5464
            switch(nLayers) // line 5465
            { // line 5466
            // nLayers == 7 // line 5467
            case 7: { // line 5468
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix) // line 5469
		eqMmseCoefCompLowMimo<TStorageIn, // line 5470
				      TStorageOut, // line 5471
				      TCompute, // line 5472
				      N_BS_ANTS, // line 5473
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5474
                break; // line 5475
            } // line 5476
            // nLayers == 6 // line 5477
            case 6: { // line 5478
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix) // line 5479
		eqMmseCoefCompLowMimo<TStorageIn, // line 5480
				      TStorageOut, // line 5481
				      TCompute, // line 5482
				      N_BS_ANTS, // line 5483
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5484
                break; // line 5485
            } // line 5486
            // nLayers == 5 // line 5487
            case 5: { // line 5488
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix) // line 5489
		eqMmseCoefCompLowMimo<TStorageIn, // line 5490
				      TStorageOut, // line 5491
				      TCompute, // line 5492
				      N_BS_ANTS, // line 5493
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5494
                break; // line 5495
            } // line 5496
            // nLayers == 4 // line 5497
            case 4: { // line 5498
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5499
		eqMmseCoefCompLowMimo<TStorageIn, // line 5500
				      TStorageOut, // line 5501
				      TCompute, // line 5502
				      N_BS_ANTS, // line 5503
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5504
                break; // line 5505
            } // line 5506
            // nLayers == 3 // line 5507
            case 3: { // line 5508
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5509
		eqMmseCoefCompLowMimo<TStorageIn, // line 5510
				      TStorageOut, // line 5511
				      TCompute, // line 5512
				      N_BS_ANTS, // line 5513
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5514
                break; // line 5515
            } // line 5516
            // nLayers == 2 // line 5517
            case 2: { // line 5518
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5519
		eqMmseCoefCompLowMimo<TStorageIn, // line 5520
				      TStorageOut, // line 5521
				      TCompute, // line 5522
				      N_BS_ANTS, // line 5523
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5524
                break; // line 5525
            } // line 5526
	   // nLayers == 1 // line 5527
            case 1: { // line 5528
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5529
		eqMmseCoefCompLowMimo<TStorageIn, // line 5530
				      TStorageOut, // line 5531
				      TCompute, // line 5532
				      N_BS_ANTS, // line 5533
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5534
                break; // line 5535
            } // line 5536
            default: { // line 5537
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5538
                break; // line 5539
            } // line 5540
            } // line 5541
// line 5542
            break; // line 5543
        } // line 5544
// line 5545
        // nBSAnts == 6 // line 5546
        case 6: { // line 5547
            constexpr uint32_t N_BS_ANTS = 6; // # of BS antenna (# of rows in H matrix) // line 5548
// line 5549
            switch(nLayers) // line 5550
            { // line 5551
            // nLayers == 6 // line 5552
            case 6: { // line 5553
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix) // line 5554
		eqMmseCoefCompLowMimo<TStorageIn, // line 5555
				      TStorageOut, // line 5556
				      TCompute, // line 5557
				      N_BS_ANTS, // line 5558
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5559
                break; // line 5560
            } // line 5561
            // nLayers == 5 // line 5562
            case 5: { // line 5563
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix) // line 5564
		eqMmseCoefCompLowMimo<TStorageIn, // line 5565
				      TStorageOut, // line 5566
				      TCompute, // line 5567
				      N_BS_ANTS, // line 5568
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5569
                break; // line 5570
            } // line 5571
            // nLayers == 4 // line 5572
            case 4: { // line 5573
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5574
		eqMmseCoefCompLowMimo<TStorageIn, // line 5575
				      TStorageOut, // line 5576
				      TCompute, // line 5577
				      N_BS_ANTS, // line 5578
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5579
                break; // line 5580
            } // line 5581
            // nLayers == 3 // line 5582
            case 3: { // line 5583
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5584
		eqMmseCoefCompLowMimo<TStorageIn, // line 5585
				      TStorageOut, // line 5586
				      TCompute, // line 5587
				      N_BS_ANTS, // line 5588
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5589
                break; // line 5590
            } // line 5591
            // nLayers == 2 // line 5592
            case 2: { // line 5593
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5594
		eqMmseCoefCompLowMimo<TStorageIn, // line 5595
				      TStorageOut, // line 5596
				      TCompute, // line 5597
				      N_BS_ANTS, // line 5598
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5599
                break; // line 5600
            } // line 5601
	   // nLayers == 1 // line 5602
            case 1: { // line 5603
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5604
		eqMmseCoefCompLowMimo<TStorageIn, // line 5605
				      TStorageOut, // line 5606
				      TCompute, // line 5607
				      N_BS_ANTS, // line 5608
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5609
                break; // line 5610
            } // line 5611
            default: { // line 5612
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5613
                break; // line 5614
            } // line 5615
            } // line 5616
// line 5617
            break; // line 5618
        } // line 5619
// line 5620
        // nBSAnts == 5 // line 5621
        case 5: { // line 5622
            constexpr uint32_t N_BS_ANTS = 5; // # of BS antenna (# of rows in H matrix) // line 5623
// line 5624
            switch(nLayers) // line 5625
            { // line 5626
            // nLayers == 5 // line 5627
            case 5: { // line 5628
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix) // line 5629
		eqMmseCoefCompLowMimo<TStorageIn, // line 5630
				      TStorageOut, // line 5631
				      TCompute, // line 5632
				      N_BS_ANTS, // line 5633
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5634
                break; // line 5635
            } // line 5636
            // nLayers == 4 // line 5637
            case 4: { // line 5638
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5639
		eqMmseCoefCompLowMimo<TStorageIn, // line 5640
				      TStorageOut, // line 5641
				      TCompute, // line 5642
				      N_BS_ANTS, // line 5643
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5644
                break; // line 5645
            } // line 5646
            // nLayers == 3 // line 5647
            case 3: { // line 5648
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5649
		eqMmseCoefCompLowMimo<TStorageIn, // line 5650
				      TStorageOut, // line 5651
				      TCompute, // line 5652
				      N_BS_ANTS, // line 5653
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5654
                break; // line 5655
            } // line 5656
            // nLayers == 2 // line 5657
            case 2: { // line 5658
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5659
		eqMmseCoefCompLowMimo<TStorageIn, // line 5660
				      TStorageOut, // line 5661
				      TCompute, // line 5662
				      N_BS_ANTS, // line 5663
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5664
                break; // line 5665
            } // line 5666
	   // nLayers == 1 // line 5667
            case 1: { // line 5668
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5669
		eqMmseCoefCompLowMimo<TStorageIn, // line 5670
				      TStorageOut, // line 5671
				      TCompute, // line 5672
				      N_BS_ANTS, // line 5673
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5674
                break; // line 5675
            } // line 5676
            default: { // line 5677
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5678
                break; // line 5679
            } // line 5680
            } // line 5681
// line 5682
            break; // line 5683
        } // line 5684
// line 5685
// line 5686
        // nBSAnts == 4 // line 5687
        case 4: { // line 5688
            constexpr uint32_t N_BS_ANTS = 4; // # of BS antenna (# of rows in H matrix) // line 5689
// line 5690
            switch(nLayers) // line 5691
            { // line 5692
            // nLayers == 4 // line 5693
            case 4: { // line 5694
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5695
		eqMmseCoefCompLowMimo<TStorageIn, // line 5696
				      TStorageOut, // line 5697
				      TCompute, // line 5698
				      N_BS_ANTS, // line 5699
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5700
                break; // line 5701
            } // line 5702
// line 5703
            // nLayers == 3 // line 5704
            case 3: { // line 5705
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5706
		eqMmseCoefCompLowMimo<TStorageIn, // line 5707
				      TStorageOut, // line 5708
				      TCompute, // line 5709
				      N_BS_ANTS, // line 5710
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5711
                break; // line 5712
            } // line 5713
// line 5714
            // nLayers == 2 // line 5715
            case 2: { // line 5716
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5717
		eqMmseCoefCompLowMimo<TStorageIn, // line 5718
				      TStorageOut, // line 5719
				      TCompute, // line 5720
				      N_BS_ANTS, // line 5721
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5722
                break; // line 5723
            } // line 5724
// line 5725
            // nLayers == 1 // line 5726
            case 1: { // line 5727
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5728
		eqMmseCoefCompLowMimo<TStorageIn, // line 5729
				      TStorageOut, // line 5730
				      TCompute, // line 5731
				      N_BS_ANTS, // line 5732
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5733
                break; // line 5734
            } // line 5735
            default: { // line 5736
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5737
                break; // line 5738
            } // line 5739
            } // line 5740
// line 5741
            break; // line 5742
        } // line 5743
// line 5744
        // nBSAnts == 3 // line 5745
        case 3: { // line 5746
            constexpr uint32_t N_BS_ANTS = 3; // # of BS antenna (# of rows in H matrix) // line 5747
// line 5748
            switch(nLayers) // line 5749
            { // line 5750
            // nLayers == 3 // line 5751
            case 3: { // line 5752
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5753
		eqMmseCoefCompLowMimo<TStorageIn, // line 5754
				      TStorageOut, // line 5755
				      TCompute, // line 5756
				      N_BS_ANTS, // line 5757
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5758
                break; // line 5759
            } // line 5760
// line 5761
            // nLayers == 2 // line 5762
            case 2: { // line 5763
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5764
		eqMmseCoefCompLowMimo<TStorageIn, // line 5765
				      TStorageOut, // line 5766
				      TCompute, // line 5767
				      N_BS_ANTS, // line 5768
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5769
                break; // line 5770
            } // line 5771
// line 5772
            // nLayers == 1 // line 5773
            case 1: { // line 5774
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5775
		eqMmseCoefCompLowMimo<TStorageIn, // line 5776
				      TStorageOut, // line 5777
				      TCompute, // line 5778
				      N_BS_ANTS, // line 5779
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5780
                break; // line 5781
            } // line 5782
            default: { // line 5783
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5784
                break; // line 5785
            } // line 5786
            } // line 5787
// line 5788
            break; // line 5789
        } // line 5790
// line 5791
        // nBSAnts == 2 // line 5792
        case 2: { // line 5793
            constexpr uint32_t N_BS_ANTS = 2; // # of BS antenna (# of rows in H matrix) // line 5794
            switch(nLayers) // line 5795
            { // line 5796
            // nLayers == 2 // line 5797
            case 2: { // line 5798
	      constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5799
	      eqMmseCoefCompLowMimo<TStorageIn, // line 5800
				    TStorageOut, // line 5801
				    TCompute, // line 5802
				    N_BS_ANTS, // line 5803
				    N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5804
                break; // line 5805
            } // line 5806
// line 5807
            // nLayers == 1 // line 5808
            case 1: { // line 5809
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5810
		eqMmseCoefCompLowMimo<TStorageIn, // line 5811
				      TStorageOut, // line 5812
				      TCompute, // line 5813
				      N_BS_ANTS, // line 5814
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5815
                break; // line 5816
            } // line 5817
// line 5818
            default: { // line 5819
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5820
                break; // line 5821
            } // line 5822
            } // line 5823
            break; // line 5824
        } // line 5825
// line 5826
	// nBSAnts == 1 // line 5827
	case 1: { // line 5828
	  constexpr uint32_t N_BS_ANTS = 1; // # of BS antenna (# of rows in H matrix) // line 5829
	  switch(nLayers) // line 5830
            { // line 5831
// line 5832
	      // nLayers == 1 // line 5833
              case 1: { // line 5834
		constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5835
		eqMmseCoefCompLowMimo<TStorageIn, // line 5836
				      TStorageOut, // line 5837
				      TCompute, // line 5838
				      N_BS_ANTS, // line 5839
				      N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5840
		break; // line 5841
	      } // line 5842
// line 5843
              default: { // line 5844
		NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5845
		break; // line 5846
	      } // line 5847
            } // line 5848
	  break; // line 5849
	} // line 5850
// line 5851
        default: { // line 5852
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5853
            break; // line 5854
        } // line 5855
        } // line 5856
    } // line 5857
#ifndef FAST_COMPILE // line 5858
    // High MIMO regime // line 5859
    else if((16 == nBSAnts)) // line 5860
    { // line 5861
        switch(nBSAnts) // line 5862
        { // line 5863
        // nBSAnts == 16 // line 5864
        case 16: { // line 5865
            constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix) // line 5866
            switch(nLayers) // line 5867
            { // line 5868
            // nLayers == 1 // line 5869
            case 1: { // line 5870
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix) // line 5871
		eqMmseCoefCompHighMimo<TStorageIn, // line 5872
				       TStorageOut, // line 5873
				       TCompute, // line 5874
				       N_BS_ANTS, // line 5875
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5876
                break; // line 5877
            } // line 5878
            // nLayers == 2 // line 5879
            case 2: { // line 5880
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix) // line 5881
		eqMmseCoefCompHighMimo<TStorageIn, // line 5882
				       TStorageOut, // line 5883
				       TCompute, // line 5884
				       N_BS_ANTS, // line 5885
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5886
                break; // line 5887
            } // line 5888
            // nLayers == 3 // line 5889
            case 3: { // line 5890
	      constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix) // line 5891
	      eqMmseCoefCompHighMimo<TStorageIn, // line 5892
				     TStorageOut, // line 5893
				     TCompute, // line 5894
				     N_BS_ANTS, // line 5895
				     N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5896
                break; // line 5897
            } // line 5898
            // nLayers == 4 // line 5899
            case 4: { // line 5900
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix) // line 5901
		eqMmseCoefCompHighMimo<TStorageIn, // line 5902
				       TStorageOut, // line 5903
				       TCompute, // line 5904
				       N_BS_ANTS, // line 5905
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5906
                break; // line 5907
            } // line 5908
            // nLayers == 5 // line 5909
            case 5: { // line 5910
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix) // line 5911
		eqMmseCoefCompHighMimo<TStorageIn, // line 5912
				       TStorageOut, // line 5913
				       TCompute, // line 5914
				       N_BS_ANTS, // line 5915
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5916
                break; // line 5917
            } // line 5918
            // nLayers == 6 // line 5919
            case 6: { // line 5920
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix) // line 5921
		eqMmseCoefCompHighMimo<TStorageIn, // line 5922
				       TStorageOut, // line 5923
				       TCompute, // line 5924
				       N_BS_ANTS, // line 5925
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5926
                break; // line 5927
            } // line 5928
            // nLayers == 7 // line 5929
            case 7: { // line 5930
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix) // line 5931
		eqMmseCoefCompHighMimo<TStorageIn, // line 5932
				       TStorageOut, // line 5933
				       TCompute, // line 5934
				       N_BS_ANTS, // line 5935
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5936
                break; // line 5937
            } // line 5938
            // nLayers == 8 // line 5939
            case 8: { // line 5940
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix) // line 5941
		eqMmseCoefCompHighMimo<TStorageIn, // line 5942
				       TStorageOut, // line 5943
				       TCompute, // line 5944
				       N_BS_ANTS, // line 5945
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5946
                break; // line 5947
            } // line 5948
            // nLayers == 16 // line 5949
            case 16: { // line 5950
                constexpr uint32_t N_LAYERS = 16; // # of layers (# of cols in H matrix) // line 5951
		eqMmseCoefCompHighMimo<TStorageIn, // line 5952
				       TStorageOut, // line 5953
				       TCompute, // line 5954
				       N_BS_ANTS, // line 5955
				       N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5956
                break; // line 5957
            } // line 5958
            default: { // line 5959
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5960
                break; // line 5961
            } // line 5962
            } // line 5963
// line 5964
            break; // line 5965
        } // line 5966
// line 5967
        default: { // line 5968
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 5969
            break; // line 5970
        } // line 5971
        } // line 5972
    } // line 5973
    // Massive MIMO regime // line 5974
    else if((64 == nBSAnts)) // line 5975
    { // line 5976
        switch(nBSAnts) // line 5977
        { // line 5978
        // nBSAnts == 64 // line 5979
        case 64: { // line 5980
            constexpr uint32_t N_BS_ANTS = 64; // # of BS antenna (# of rows in H matrix) // line 5981
            switch(nLayers) // line 5982
            { // line 5983
            // nLayers == 16 // line 5984
            case 16: { // line 5985
                constexpr uint32_t N_LAYERS = 16; // # of layers (# of cols in H matrix) // line 5986
		eqMmseCoefCompMassiveMimo<TStorageIn, // line 5987
					  TStorageOut, // line 5988
					  TCompute, // line 5989
					  N_BS_ANTS, // line 5990
					  N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 5991
                break; // line 5992
            } // line 5993
            // 64R: add nLayers==8 and use highmimo, which out-performs massive mimo // line 5994
            case 8: { // line 5995
                using TComputeHalf          = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 5996
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix) // line 5997
		eqMmseCoefCompMassiveMimo<TStorageIn, // line 5998
					  TStorageOut, // line 5999
					  TComputeHalf, // line 6000
					  N_BS_ANTS, // line 6001
					  N_LAYERS>(nPrb, nUeGrps, launchCfg); // line 6002
                break; // line 6003
            } // line 6004
            default: { // line 6005
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 6006
                break; // line 6007
            } // line 6008
            } // line 6009
// line 6010
            break; // line 6011
        } // line 6012
        default: { // line 6013
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 6014
            break; // line 6015
        } // line 6016
        } // line 6017
    } // line 6018
#endif // line 6019
    else // line 6020
    { // line 6021
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers); // line 6022
    } // line 6023
} // line 6024
// line 6025
template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 6026
void puschRxChEq::softDemapKernelSelectL0(uint16_t                     nBSAnts, // line 6027
                                          uint8_t                      nLayers, // line 6028
                                          uint8_t                      Nd, // line 6029
                                          uint16_t                     nPrb, // line 6030
                                          uint16_t                     nUeGrps, // line 6031
                                          uint16_t                     symbolBitmask, // line 6032
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6033
{ // line 6034
    switch(nBSAnts) // line 6035
    { // line 6036
    case 64: { // line 6037
        constexpr uint32_t N_LAYERS             = 8; // # of layers (# of cols in H matrix) // line 6038
#ifndef ENABLE_MULTI_SYMBS_PER_THRD_BLK // line 6039
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // # of data symbols processed by a thread block // line 6040
#else // line 6041
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (32 * CUPHY_N_TONES_PER_PRB); // line 6042
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6043
#endif // line 6044
        eqMmseSoftDemap_64R<TStorageIn, // line 6045
                            TDataRx, // line 6046
                            TStorageOut, // line 6047
                            TCompute, // line 6048
                            N_LAYERS, // line 6049
                            N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, launchCfg); // line 6050
        break; // line 6051
    } // line 6052
// line 6053
    // nBSAnts == 16 // line 6054
    case 16: { // line 6055
        constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix) // line 6056
// line 6057
        eqMmseSoftDemap<TStorageIn, // line 6058
                        TDataRx, // line 6059
                        TStorageOut, // line 6060
                        TCompute, // line 6061
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6062
        break; // line 6063
    } // line 6064
// line 6065
    // nBSAnts == 8 // line 6066
    case 8: { // line 6067
        constexpr uint32_t N_BS_ANTS = 8;           // # of BS antenna (# of rows in H matrix) // line 6068
// line 6069
        eqMmseSoftDemap<TStorageIn, // line 6070
                        TDataRx, // line 6071
                        TStorageOut, // line 6072
                        TCompute, // line 6073
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6074
        break; // line 6075
    } // line 6076
// line 6077
    // nBsAnts == 7 // line 6078
    case 7: { // line 6079
        constexpr uint32_t N_BS_ANTS = 7; // # of BS antenna (# of rows in H matrix) // line 6080
// line 6081
        eqMmseSoftDemap<TStorageIn, // line 6082
                        TDataRx, // line 6083
                        TStorageOut, // line 6084
                        TCompute, // line 6085
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6086
        break; // line 6087
    } // line 6088
// line 6089
    // nBsAnts == 6 // line 6090
    case 6: { // line 6091
        constexpr uint32_t N_BS_ANTS = 6; // # of BS antenna (# of rows in H matrix) // line 6092
// line 6093
        eqMmseSoftDemap<TStorageIn, // line 6094
                        TDataRx, // line 6095
                        TStorageOut, // line 6096
                        TCompute, // line 6097
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6098
        break; // line 6099
    } // line 6100
// line 6101
    // nBsAnts == 5 // line 6102
    case 5: { // line 6103
        constexpr uint32_t N_BS_ANTS = 5; // # of BS antenna (# of rows in H matrix) // line 6104
// line 6105
        eqMmseSoftDemap<TStorageIn, // line 6106
                        TDataRx, // line 6107
                        TStorageOut, // line 6108
                        TCompute, // line 6109
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6110
        break; // line 6111
    } // line 6112
// line 6113
    // nBsAnts == 4 // line 6114
    case 4: { // line 6115
        constexpr uint32_t N_BS_ANTS = 4; // # of BS antenna (# of rows in H matrix) // line 6116
// line 6117
        eqMmseSoftDemap<TStorageIn, // line 6118
                        TDataRx, // line 6119
                        TStorageOut, // line 6120
                        TCompute, // line 6121
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6122
        break; // line 6123
    } // line 6124
// line 6125
    // nBsAnts == 3 // line 6126
    case 3: { // line 6127
        constexpr uint32_t N_BS_ANTS = 3; // # of BS antenna (# of rows in H matrix) // line 6128
// line 6129
        eqMmseSoftDemap<TStorageIn, // line 6130
                        TDataRx, // line 6131
                        TStorageOut, // line 6132
                        TCompute, // line 6133
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6134
        break; // line 6135
    } // line 6136
// line 6137
    // nBsAnts == 2 // line 6138
    case 2: { // line 6139
        constexpr uint32_t N_BS_ANTS = 2; // # of BS antenna (# of rows in H matrix) // line 6140
// line 6141
        eqMmseSoftDemap<TStorageIn, // line 6142
                    TDataRx, // line 6143
                    TStorageOut, // line 6144
                    TCompute, // line 6145
                    N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6146
        break; // line 6147
    } // line 6148
// line 6149
    // nBsAnts == 1 // line 6150
    case 1: { // line 6151
      constexpr uint32_t N_BS_ANTS = 1; // # of BS antenna (# of rows in H matrix) // line 6152
// line 6153
      eqMmseSoftDemap<TStorageIn, // line 6154
		      TDataRx, // line 6155
		      TStorageOut, // line 6156
		      TCompute, // line 6157
		      N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, symbolBitmask, launchCfg); // line 6158
      break; // line 6159
    } // line 6160
// line 6161
    default: { // line 6162
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ND {}", __FUNCTION__, nBSAnts, nLayers, Nd); // line 6163
        break; // line 6164
    } // line 6165
    } // line 6166
// line 6167
}  //puschRxChEq::softDemapKernelSelectL0 // line 6168
// line 6169
//#ifndef FAST_COMPILE // line 6170
template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 6171
void puschRxChEq::softDemapIdftKernelSelectL0( uint8_t                      Nd, // line 6172
                                               uint16_t                     nPrb, // line 6173
                                               uint16_t                     nUeGrps, // line 6174
                                               uint16_t                     symbolBitmask, // line 6175
                                               uint                         cudaDeviceArch,    // line 6176
                                               cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6177
{ // line 6178
    eqMmseSoftDemapIdft<TStorageIn, // line 6179
			 TDataRx, // line 6180
			 TStorageOut, // line 6181
			 TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6182
} //puschRxChEq::softDemapIdftKernelSelectL0 // line 6183
// line 6184
template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 6185
void puschRxChEq::softDemapAfterDftKernelSelectL0(uint16_t                     nBSAnts, // line 6186
                                                  uint8_t                      nLayers, // line 6187
                                                  uint8_t                      Nd, // line 6188
                                                  uint16_t                     nPrb, // line 6189
                                                  uint16_t                     nUeGrps, // line 6190
                                                  uint16_t                     symbolBitmask, // line 6191
                                                  cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6192
{ // line 6193
    switch(nBSAnts) // line 6194
    { // line 6195
    // nBSAnts == 64 // line 6196
    //TODO // line 6197
// line 6198
    // nBSAnts == 16 // line 6199
    case 16: { // line 6200
        constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix) // line 6201
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot // line 6202
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // line 6203
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot // line 6204
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB); // line 6205
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6206
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot // line 6207
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB; // line 6208
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT) // line 6209
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK; // line 6210
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6211
#endif // line 6212
        eqMmseSoftDemapAfterDft<TStorageIn, // line 6213
                                TDataRx, // line 6214
                                TStorageOut, // line 6215
                                TCompute, // line 6216
                                N_BS_ANTS, // line 6217
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg); // line 6218
    } // line 6219
// line 6220
    // nBSAnts == 8 // line 6221
    case 8: { // line 6222
        constexpr uint32_t N_BS_ANTS = 8;  // # of BS antenna (# of rows in H matrix) // line 6223
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot // line 6224
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // line 6225
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot // line 6226
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB); // line 6227
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6228
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot // line 6229
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB; // line 6230
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT) // line 6231
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK; // line 6232
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6233
#endif // line 6234
        eqMmseSoftDemapAfterDft<TStorageIn, // line 6235
                                TDataRx, // line 6236
                                TStorageOut, // line 6237
                                TCompute, // line 6238
                                N_BS_ANTS, // line 6239
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg); // line 6240
        break; // line 6241
    } // line 6242
// line 6243
    // nBsAnts == 4 // line 6244
    case 4: { // line 6245
        constexpr uint32_t N_BS_ANTS = 4;  // # of BS antenna (# of rows in H matrix) // line 6246
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot // line 6247
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // line 6248
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot // line 6249
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB); // line 6250
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6251
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot // line 6252
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB; // line 6253
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT) // line 6254
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK; // line 6255
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6256
#endif // line 6257
        eqMmseSoftDemapAfterDft<TStorageIn, // line 6258
                                TDataRx, // line 6259
                                TStorageOut, // line 6260
                                TCompute, // line 6261
                                N_BS_ANTS, // line 6262
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg); // line 6263
        break; // line 6264
    } // line 6265
// line 6266
    // nBsAnts == 2 // line 6267
    case 2: { // line 6268
        constexpr uint32_t N_BS_ANTS = 2;  // # of BS antenna (# of rows in H matrix) // line 6269
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot // line 6270
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // line 6271
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot // line 6272
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB); // line 6273
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6274
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot // line 6275
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB; // line 6276
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT) // line 6277
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK; // line 6278
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6279
#endif // line 6280
        eqMmseSoftDemapAfterDft<TStorageIn, // line 6281
                                TDataRx, // line 6282
                                TStorageOut, // line 6283
                                TCompute, // line 6284
                                N_BS_ANTS, // line 6285
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg); // line 6286
        break; // line 6287
    } // line 6288
// line 6289
    // nBsAnts == 1 // line 6290
    case 1: { // line 6291
        constexpr uint32_t N_BS_ANTS = 1;  // # of BS antenna (# of rows in H matrix) // line 6292
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot // line 6293
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // line 6294
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot // line 6295
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB); // line 6296
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6297
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot // line 6298
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB; // line 6299
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT) // line 6300
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK; // line 6301
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y; // line 6302
#endif // line 6303
        eqMmseSoftDemapAfterDft<TStorageIn, // line 6304
                                TDataRx, // line 6305
                                TStorageOut, // line 6306
                                TCompute, // line 6307
                                N_BS_ANTS, // line 6308
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg); // line 6309
        break; // line 6310
    } // line 6311
// line 6312
    default: { // line 6313
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ND {}", __FUNCTION__, nBSAnts, nLayers, Nd); // line 6314
        break; // line 6315
    } // line 6316
    } // line 6317
// line 6318
}//puschRxChEq::softDemapAfterDftKernelSelectL0 // line 6319
//#endif // line 6320
// line 6321
void puschRxChEq::coefCompKernelSelectL1(uint16_t                     nBSAnts, // line 6322
                                         uint8_t                      nLayers, // line 6323
                                         uint16_t                     nPrb, // line 6324
                                         uint16_t                     nUeGrps, // line 6325
                                         cuphyDataType_t              hEstType,                                          // line 6326
                                         cuphyDataType_t              coefType, // line 6327
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6328
{ // line 6329
    //printf("channel_eq::eqCoefCompute() begin()\n"); // line 6330
    using TCompute = float; // line 6331
    if(CUPHY_C_32F == hEstType) // line 6332
    { // line 6333
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6334
        if(CUPHY_C_32F == coefType) // line 6335
        { // line 6336
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6337
            coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts, // line 6338
                                                                      nLayers, // line 6339
                                                                      nPrb, // line 6340
                                                                      nUeGrps, // line 6341
                                                                      launchCfg); // line 6342
        } // line 6343
#if 0  // Disabling unused types to reduce compile time // line 6344
        else if(CUPHY_C_16F == coefType) // line 6345
        { // line 6346
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6347
            coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts, // line 6348
                                                                        nLayers, // line 6349
                                                                        nPrb, // line 6350
                                                                        nUeGrps, // line 6351
                                                                        launchCfg); // line 6352
        } // line 6353
#endif         // line 6354
        else // line 6355
        { // line 6356
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__); // line 6357
        } // line 6358
    } // line 6359
#if 0  // Disabling unused types to reduce compile time // line 6360
    else if((CUPHY_C_16F == hEstType) && (CUPHY_C_16F == coefType)) // line 6361
    { // line 6362
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6363
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6364
        coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts, // line 6365
                                                                  nLayers, // line 6366
                                                                  nPrb, // line 6367
                                                                  nUeGrps, // line 6368
                                                                  launchCfg); // line 6369
    } // line 6370
    else if((CUPHY_C_16F == hEstType) && (CUPHY_C_32F == coefType)) // line 6371
    { // line 6372
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6373
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6374
        coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts, // line 6375
                                                                  nLayers, // line 6376
                                                                  nPrb, // line 6377
                                                                  nUeGrps, // line 6378
                                                                  launchCfg); // line 6379
    } // line 6380
#endif     // line 6381
    else // line 6382
    { // line 6383
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__); // line 6384
    } // line 6385
    //printf("channel_eq::eqCoefCompute end()\n"); // line 6386
} // line 6387
// line 6388
void puschRxChEq::softDemapKernelSelectL1(uint16_t                     nBSAnts, // line 6389
                                          uint8_t                      nLayers, // line 6390
                                          uint8_t                      Nd, // line 6391
                                          uint16_t                     nPrb, // line 6392
                                          uint16_t                     nUeGrps, // line 6393
                                          uint16_t                     symbolBitmask, // line 6394
                                          cuphyDataType_t              coefType, // line 6395
                                          cuphyDataType_t              dataRxType, // line 6396
                                          cuphyDataType_t              llrType, // line 6397
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6398
{ // line 6399
    using TCompute = float; // line 6400
    if(CUPHY_C_32F == coefType) // line 6401
    { // line 6402
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6403
        // FP16 LLRs // line 6404
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType)) // line 6405
        { // line 6406
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6407
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6408
            softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6409
                                                                                nLayers, // line 6410
                                                                                Nd, // line 6411
                                                                                nPrb, // line 6412
                                                                                nUeGrps, // line 6413
                                                                                symbolBitmask, // line 6414
                                                                                launchCfg); // line 6415
        }         // line 6416
#ifdef ASIM_CUPHY_FP32 // line 6417
        else if(CUPHY_C_32F == dataRxType) // line 6418
        { // line 6419
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6420
            // FP16 LLRs // line 6421
            if(CUPHY_R_16F == llrType) // line 6422
            { // line 6423
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6424
                softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6425
                                                                                    nLayers, // line 6426
                                                                                    Nd, // line 6427
                                                                                    nPrb, // line 6428
                                                                                    nUeGrps, // line 6429
                                                                                    symbolBitmask, // line 6430
                                                                                    launchCfg); // line 6431
            } // line 6432
            else // line 6433
            { // line 6434
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__); // line 6435
            } // line 6436
        } // line 6437
#endif         // line 6438
        else // line 6439
        { // line 6440
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__); // line 6441
        } // line 6442
    } // line 6443
#if 0  // Disabling unused types to reduce compile time // line 6444
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) && // line 6445
            (CUPHY_R_16F == llrType)) // line 6446
    { // line 6447
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6448
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6449
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6450
// line 6451
        softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6452
                                                                            nLayers, // line 6453
                                                                            Nd, // line 6454
                                                                            nPrb, // line 6455
                                                                            nUeGrps, // line 6456
                                                                            symbolBitmask, // line 6457
                                                                            launchCfg); // line 6458
    } // line 6459
#endif     // line 6460
    else // line 6461
    { // line 6462
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__); // line 6463
    } // line 6464
    //printf("channel_eq::eqSoftDemap end()\n"); // line 6465
} //softDemapKernelSelectL1 // line 6466
// line 6467
//#ifndef FAST_COMPILE // line 6468
void puschRxChEq::softDemapIdftKernelSelectL1(uint8_t                      Nd, // line 6469
                                              uint16_t                     nPrb, // line 6470
                                              uint16_t                     nUeGrps, // line 6471
                                              uint16_t                     symbolBitmask, // line 6472
                                              uint                         cudaDeviceArch,    // line 6473
                                              cuphyDataType_t              coefType, // line 6474
                                              cuphyDataType_t              dataRxType, // line 6475
                                              cuphyDataType_t              llrType, // line 6476
                                              cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6477
{ // line 6478
// line 6479
    using TCompute = float; // line 6480
    if(CUPHY_C_32F == coefType) // line 6481
    { // line 6482
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6483
        // FP16 LLRs // line 6484
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType)) // line 6485
        { // line 6486
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6487
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6488
            softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6489
        }         // line 6490
#if 0  // Disabling unused types to reduce compile time // line 6491
        else if(CUPHY_C_32F == dataRxType) // line 6492
        { // line 6493
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6494
            if(CUPHY_R_32F == llrType) // line 6495
            { // line 6496
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6497
                softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6498
            } // line 6499
            // FP16 LLRs // line 6500
            else if(CUPHY_R_16F == llrType) // line 6501
            { // line 6502
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6503
                softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6504
            } // line 6505
            else // line 6506
            { // line 6507
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__); // line 6508
            } // line 6509
        } // line 6510
        // supporting this mode until de-rate matching needs FP32 LLRs // line 6511
        else if((CUPHY_C_16F == dataRxType) && (CUPHY_R_32F == llrType)) // line 6512
        { // line 6513
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6514
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6515
            softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6516
        } // line 6517
#endif         // line 6518
        else // line 6519
        { // line 6520
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__); // line 6521
        } // line 6522
    } // line 6523
#if 0  // Disabling unused types to reduce compile time // line 6524
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) && // line 6525
            (CUPHY_R_16F == llrType)) // line 6526
    { // line 6527
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6528
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6529
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6530
// line 6531
        softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg); // line 6532
    } // line 6533
#endif     // line 6534
    else // line 6535
    { // line 6536
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__); // line 6537
    } // line 6538
// line 6539
} //puschRxChEq::softDemapIdftKernelSelectL1 // line 6540
// line 6541
void puschRxChEq::softDemapAfterDftKernelSelectL1(uint16_t                     nBSAnts, // line 6542
                                                  uint8_t                      nLayers, // line 6543
                                                  uint8_t                      Nd, // line 6544
                                                  uint16_t                     nPrb, // line 6545
                                                  uint16_t                     nUeGrps, // line 6546
                                                  uint16_t                     symbolBitmask, // line 6547
                                                  cuphyDataType_t              coefType, // line 6548
                                                  cuphyDataType_t              dataRxType, // line 6549
                                                  cuphyDataType_t              llrType, // line 6550
                                                  cuphyPuschRxChEqLaunchCfg_t& launchCfg) // line 6551
{ // line 6552
    using TCompute = float; // line 6553
    if(CUPHY_C_32F == coefType) // line 6554
    { // line 6555
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6556
        // FP16 LLRs // line 6557
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType)) // line 6558
        { // line 6559
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6560
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6561
            softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6562
                                                                                nLayers, // line 6563
                                                                                Nd, // line 6564
                                                                                nPrb, // line 6565
                                                                                nUeGrps, // line 6566
                                                                                symbolBitmask, // line 6567
                                                                                launchCfg); // line 6568
        }         // line 6569
#if 0  // Disabling unused types to reduce compile time // line 6570
        else if(CUPHY_C_32F == dataRxType) // line 6571
        { // line 6572
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6573
            if(CUPHY_R_32F == llrType) // line 6574
            { // line 6575
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6576
                softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6577
                                                                                    nLayers, // line 6578
                                                                                    Nd, // line 6579
                                                                                    nPrb, // line 6580
                                                                                    nUeGrps, // line 6581
                                                                                    symbolBitmask, // line 6582
                                                                                    launchCfg); // line 6583
            } // line 6584
            // FP16 LLRs // line 6585
            else if(CUPHY_R_16F == llrType) // line 6586
            { // line 6587
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6588
                softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6589
                                                                                    nLayers, // line 6590
                                                                                    Nd, // line 6591
                                                                                    nPrb, // line 6592
                                                                                    nUeGrps, // line 6593
                                                                                    symbolBitmask, // line 6594
                                                                                    launchCfg); // line 6595
            } // line 6596
            else // line 6597
            { // line 6598
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__); // line 6599
            } // line 6600
        } // line 6601
        // supporting this mode until de-rate matching needs FP32 LLRs // line 6602
        else if((CUPHY_C_16F == dataRxType) && (CUPHY_R_32F == llrType)) // line 6603
        { // line 6604
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6605
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type; // line 6606
            softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6607
                                                                                nLayers, // line 6608
                                                                                Nd, // line 6609
                                                                                nPrb, // line 6610
                                                                                nUeGrps, // line 6611
                                                                                symbolBitmask, // line 6612
                                                                                launchCfg); // line 6613
        } // line 6614
#endif         // line 6615
        else // line 6616
        { // line 6617
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__); // line 6618
        } // line 6619
    } // line 6620
#if 0  // Disabling unused types to reduce compile time // line 6621
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) && // line 6622
            (CUPHY_R_16F == llrType)) // line 6623
    { // line 6624
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6625
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6626
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type; // line 6627
// line 6628
        softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts, // line 6629
                                                                            nLayers, // line 6630
                                                                            Nd, // line 6631
                                                                            nPrb, // line 6632
                                                                            nUeGrps, // line 6633
                                                                            symbolBitmask, // line 6634
                                                                            launchCfg); // line 6635
    } // line 6636
#endif     // line 6637
    else // line 6638
    { // line 6639
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__); // line 6640
    } // line 6641
} // puschRxChEq::softDemapAfterDftKernelSelectL1 // line 6642
//#endif // line 6643
// line 6644
template <class FFT, typename TCompute>  // line 6645
__global__ void bluestein_workspace_kernel(puschRxChEqIdftStatDescr_t* pIdftStatDescr) // line 6646
{ // line 6647
    using namespace cufftdx; // line 6648
    puschRxChEqIdftStatDescr_t& idftStatDescr = *(pIdftStatDescr); // line 6649
// line 6650
    // 1-D array of DFT sizes indexed by locBluesteinWorkspace // line 6651
    static constexpr uint16_t DFT_SIZES[] = { // line 6652
        // FFT128 // line 6653
        12, 24, 36, 48, 60, // line 6654
        // FFT256 // line 6655
        72, 96, 108, 120, // line 6656
        // FFT512 // line 6657
        144, 180, 192, 216, 240, // line 6658
        // FFT1024 // line 6659
        288, 300, 324, 360, 384, 432, 480, // line 6660
        // FFT2048 // line 6661
        540, 576, 600, 648, 720, 768, 864, 900, 960, 972, // line 6662
        // FFT4096 // line 6663
        1080, 1152, 1200, 1296, 1440, 1500, 1536, 1620, 1728, 1800, 1920, 1944, // line 6664
        // FFT8192 // line 6665
        2160, 2304, 2400, 2592, 2700, 2880, 2916, 3000, 3072, 3240 // line 6666
    }; // line 6667
    struct FftOffset { // line 6668
        uint8_t  offset; // line 6669
        uint8_t  count; // line 6670
    }; // line 6671
    static constexpr FftOffset FFT_OFFSETS[] = { // line 6672
        {0,  5}, // FFT128 // line 6673
        {5,  4}, // FFT256 // line 6674
        {9,  5}, // FFT512 // line 6675
        {14, 7}, // FFT1024 // line 6676
        {21, 10}, // FFT2048 // line 6677
        {31, 12}, // FFT4096 // line 6678
        {43, 10}  // FFT8192 // line 6679
    }; // line 6680
// line 6681
    uint16_t blue_fft_size = size_of<FFT>::value; // line 6682
    // Helper to get FFT offset index // line 6683
    auto get_fft_offset_index = [](uint16_t blue_fft_size) -> int { // line 6684
        if (blue_fft_size < 128 || blue_fft_size > 8192) return -1; // line 6685
        if (blue_fft_size & (blue_fft_size - 1)) return -1; // not a power of two // line 6686
        int idx = __ffs(blue_fft_size) - 8; // __ffs is 1-based // line 6687
        if (idx < 0 || idx > 6) return -1; // line 6688
        return idx; // line 6689
    }; // line 6690
    int fft_idx = get_fft_offset_index(blue_fft_size); // line 6691
    if (fft_idx < 0) return; // line 6692
    const auto& entry = FFT_OFFSETS[fft_idx]; // line 6693
    if (blockIdx.x >= entry.count) return; // line 6694
    uint8_t locBluesteinWorkspace = entry.offset + blockIdx.x; // line 6695
    uint16_t DFTSize = DFT_SIZES[locBluesteinWorkspace]; // line 6696
// line 6697
    // caches current size of tDftBluesteinWorkspaceTime/Freq.  Initialized to zero. // line 6698
    // static uint16_t dft_cache = 0; // line 6699
// line 6700
    // if the size of the cached tDftBluesteinWorkspaceTime/Freq is correct, then don't bother re-generating. // line 6701
    // if ( DFTSize != dft_cache )  // line 6702
    { // line 6703
// line 6704
      extern __shared__ unsigned char shared_mem[]; // line 6705
// line 6706
      typedef typename complex_from_scalar<TCompute>::type    TComplexCompute; // line 6707
      tensor_ref<TComplexCompute>         tDftBluesteinWorkspaceTime  (idftStatDescr.tInfoDftBluesteinWorkspaceTime.pAddr, idftStatDescr.tInfoDftBluesteinWorkspaceTime.strides);  // line 6708
      tensor_ref<TComplexCompute>         tDftBluesteinWorkspaceFreq  (idftStatDescr.tInfoDftBluesteinWorkspaceFreq.pAddr, idftStatDescr.tInfoDftBluesteinWorkspaceFreq.strides);  // line 6709
// line 6710
      /////////////////////////////blue workspace///////////////////////////////////////////////////////////////////////////// // line 6711
      using blue_complex_type = typename FFT::value_type; // line 6712
// line 6713
      blue_complex_type input[FFT::storage_size]; // line 6714
// line 6715
      // Generate w_time signal and store // line 6716
      const unsigned int stride        = blue_fft_size / FFT::elements_per_thread; // line 6717
      unsigned int       index         = threadIdx.x; // line 6718
      unsigned int       compute_index = index; // line 6719
// line 6720
      for (unsigned int i = 0; i < FFT::elements_per_thread; i++) { // line 6721
// line 6722
	if (index >= DFTSize) { // line 6723
	  compute_index = blue_fft_size - index; // line 6724
        } // line 6725
// line 6726
        blue_complex_type b_n = {0, 0}; // line 6727
// line 6728
        if (compute_index < DFTSize) { // line 6729
	  // SR - the only reason to perform modulus here is to prevent a very large theta from reducing the accuracy of the subsequent sin and cos. // line 6730
	  //      it doesn't seem to get THAT large - so removing since costly.  takes the kernel time (TVnr_7541) from 10us to 12us. // line 6731
// line 6732
	  const float theta = M_PI/DFTSize * ((compute_index * compute_index));  // % (2 * DFTSize)); // line 6733
	  b_n.x              = __cosf(theta); // SR - ensure that hardware intrinsics are being used. // line 6734
	  b_n.y              = __sinf(theta); //      switching from (double precision) to (single precision plus intrinsics) dropped time from 18 us to 10 us. // line 6735
        } // line 6736
        // Store conjugated value in w_time // line 6737
	input[i]      = b_n; // line 6738
        b_n.y         = -b_n.y; // line 6739
        tDftBluesteinWorkspaceTime(locBluesteinWorkspace, index) = (TComplexCompute){TCompute(b_n.x), TCompute(b_n.y)}; // line 6740
        index += stride; // line 6741
        compute_index = index; // line 6742
      } // line 6743
// line 6744
      // Calculate w_freq // line 6745
      FFT().execute(input, shared_mem); // line 6746
// line 6747
      // Store w_freq // line 6748
      index = threadIdx.x; // line 6749
      for (unsigned int i = 0; i < FFT::elements_per_thread; i++) { // line 6750
	tDftBluesteinWorkspaceFreq(locBluesteinWorkspace, index) = (TComplexCompute){TCompute(input[i].x), TCompute(input[i].y)};  // line 6751
	index += stride; // line 6752
      } // line 6753
// line 6754
      // dft_cache = DFTSize; // line 6755
// line 6756
    }  // if ( DFTSize != dft_cache ) { // line 6757
// line 6758
} // line 6759
// line 6760
template <typename TCompute, // line 6761
          unsigned int FftSize,  // line 6762
          uint Arch> // line 6763
void* getBluesteinWorkspaceFFT(dim3& block_dim, uint& shared_memory_size) // line 6764
{ // line 6765
    using namespace cufftdx; // line 6766
// line 6767
    using FFT = decltype(Size<FftSize>() + Precision<float>() + Type<fft_type::c2c>() // line 6768
                        + Direction<fft_direction::inverse>() + FFTsPerBlock<1>() // line 6769
                        + ElementsPerThread<16>() + SM<Arch>() + Block()); // line 6770
// line 6771
    block_dim = FFT::block_dim; // line 6772
// line 6773
    shared_memory_size = FFT::shared_memory_size; // line 6774
// line 6775
#ifdef ENABLE_DEBUG // line 6776
    NVLOGI_FMT(NVLOG_PUSCH, "{}: workspace[{}]FFT::max_threads_per_block[{}][{} {} {}]FFT::storage_size[{}]FFT::elements_per_thread[{}]grid_dim[{} {} {}]", __FUNCTION__, (int)FFT::requires_workspace, FFT::max_threads_per_block, block_dim.x, block_dim.y, block_dim.z, FFT::storage_size, FFT::elements_per_thread, grid_dim.x, grid_dim.y, grid_dim.z); // line 6777
#endif // line 6778
// line 6779
    return reinterpret_cast<void*>(bluestein_workspace_kernel<FFT, TCompute>); // line 6780
} // line 6781
// line 6782
cuphyStatus_t puschRxChEq::init(cuphyContext_t          hctx, // line 6783
                                cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceTime, // line 6784
                                cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceFreq, // line 6785
                                uint                    cudaDeviceArch, // line 6786
                                uint8_t                 enableDftSOfdm, // line 6787
                                uint8_t                 enableDebugEqOutput, // line 6788
                                bool                    enableCpuToGpuDescrAsyncCpy, // line 6789
                                void**                  ppStatDescrsCpu, // line 6790
                                void**                  ppStatDescrsGpu, // line 6791
                                void**                  ppIdftStatDescrsCpu, // line 6792
                                void**                  ppIdftStatDescrsGpu, // line 6793
                                cudaStream_t            strm) // line 6794
{ // line 6795
    for(int32_t chEqTimeInstIdx = 0; chEqTimeInstIdx < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ; ++chEqTimeInstIdx) // line 6796
    { // line 6797
        puschRxChEqStatDescr_t& statDescrCpu = *(static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsCpu[chEqTimeInstIdx])); // line 6798
// line 6799
        //------------------------------------------------------------------ // line 6800
        // Soft demapper texture object initialization (static descriptor) // line 6801
        cuphy_i::context& ctx     = static_cast<cuphy_i::context&>(*hctx); // line 6802
        statDescrCpu.demapper_tex = ctx.soft_demapper_ctx().QAM_tex().tex_obj().handle(); // line 6803
        statDescrCpu.enableDebugEqOutput = enableDebugEqOutput; // line 6804
// line 6805
        for(auto& kernelArgs : m_coefCompKernelArgsArr[chEqTimeInstIdx]) // line 6806
        { // line 6807
            kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[chEqTimeInstIdx]); // line 6808
        }         // line 6809
// line 6810
        if(enableCpuToGpuDescrAsyncCpy) // line 6811
        { // line 6812
            CUDA_CHECK(cudaMemcpyAsync(ppStatDescrsGpu[chEqTimeInstIdx], ppStatDescrsCpu[chEqTimeInstIdx], sizeof(puschRxChEqStatDescr_t), cudaMemcpyHostToDevice, strm)); // line 6813
        } // line 6814
        // m_coefCompHetCfgsVecArr[chEqTimeInstIdx].resize(CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0}); // line 6815
    } // line 6816
    m_coefCompHetCfgsVecArr.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0}}); // line 6817
// line 6818
    for(int32_t idx = 0; idx < 2; ++idx) // line 6819
    { // line 6820
        for(auto& kernelArgs : m_softDemapKernelArgsArr[idx]) // line 6821
        { // line 6822
            kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]); // line 6823
        } // line 6824
    } // line 6825
    m_softDemapHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}}); // line 6826
// line 6827
    if(enableDftSOfdm==1) // line 6828
    { // line 6829
// line 6830
        puschRxChEqIdftStatDescr_t& idftStatDescrCpu = *(static_cast<puschRxChEqIdftStatDescr_t*>(ppIdftStatDescrsCpu[0])); // line 6831
        idftStatDescrCpu.tInfoDftBluesteinWorkspaceTime = tInfoDftBluesteinWorkspaceTime; // line 6832
        idftStatDescrCpu.tInfoDftBluesteinWorkspaceFreq = tInfoDftBluesteinWorkspaceFreq; // line 6833
// line 6834
        for(int32_t idx = 0; idx < 2; ++idx) // line 6835
        {    // line 6836
            for(auto& kernelArgs : m_softDemapIdftKernelArgsArr[idx]) // line 6837
            { // line 6838
                kernelArgs.pStatDescr     = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]); // line 6839
                kernelArgs.pIdftStatDescr = static_cast<puschRxChEqIdftStatDescr_t*>(ppIdftStatDescrsGpu[0]); // line 6840
            } // line 6841
// line 6842
            for(auto& kernelArgs : m_softDemapAfterDftKernelArgsArr[idx]) // line 6843
            { // line 6844
                kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]); // line 6845
            } // line 6846
        } // line 6847
// line 6848
        CUDA_CHECK(cudaMemcpyAsync(ppIdftStatDescrsGpu[0], ppIdftStatDescrsCpu[0], sizeof(puschRxChEqIdftStatDescr_t), cudaMemcpyHostToDevice, strm)); // line 6849
        cudaStreamSynchronize(strm); // line 6850
// line 6851
        using TCompute = float; // line 6852
        void *kernelArgs[1] = {(void *)&(m_softDemapIdftKernelArgsArr[0][0].pIdftStatDescr)}; // line 6853
        dim3  block_dim; // line 6854
        uint  shared_memory_size; // line 6855
// line 6856
        std::map<int, dim3> fftConfigs = { // line 6857
            {FFT128,  dim3(5, 1, 1)}, // line 6858
            {FFT256,  dim3(4, 1, 1)}, // line 6859
            {FFT512,  dim3(5, 1, 1)}, // line 6860
            {FFT1024, dim3(7, 1, 1)}, // line 6861
            {FFT2048, dim3(10, 1, 1)}, // line 6862
            {FFT4096, dim3(12, 1, 1)}, // line 6863
            {FFT8192, dim3(10, 1, 1)} // line 6864
        }; // line 6865
// line 6866
        // Templated lambda for kernel selection and launch // line 6867
        auto launchFftKernel = [&](auto fftSizeC) -> cuphyStatus_t { // line 6868
            constexpr int fftSize = fftSizeC; // line 6869
            void* kernelPtr = nullptr; // line 6870
            switch(cudaDeviceArch) { // line 6871
                case 800: // line 6872
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 800>(block_dim, shared_memory_size); // line 6873
                    break; // line 6874
                case 900: // line 6875
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 900>(block_dim, shared_memory_size); // line 6876
                    break; // line 6877
                case 1000: // line 6878
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1000>(block_dim, shared_memory_size); // line 6879
                    break; // line 6880
                case 1200: // line 6881
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1200>(block_dim, shared_memory_size); // line 6882
                    break; // line 6883
                case 1210: // line 6884
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1210>(block_dim, shared_memory_size); // line 6885
                    break; // line 6886
                default: // line 6887
                    NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: cudaDeviceArch {} is not supported", __FUNCTION__, cudaDeviceArch); // line 6888
                    return CUPHY_STATUS_INTERNAL_ERROR; // line 6889
            } // line 6890
            cudaError_t err = cudaLaunchKernel(reinterpret_cast<void*>(kernelPtr),  // line 6891
                                            fftConfigs[fftSize], block_dim,  // line 6892
                                            (void**)(kernelArgs), shared_memory_size, strm); // line 6893
            if(cudaSuccess != err) { // line 6894
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: The failure of cudaLaunchKernel for bluestein_workspace_kernel() FFT{}", __FUNCTION__, fftSize); // line 6895
                return CUPHY_STATUS_INTERNAL_ERROR; // line 6896
            } // line 6897
            return CUPHY_STATUS_SUCCESS; // line 6898
        }; // line 6899
// line 6900
        // Call the lambda for each FFT size // line 6901
        if (launchFftKernel(std::integral_constant<int, FFT128>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6902
        if (launchFftKernel(std::integral_constant<int, FFT256>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6903
        if (launchFftKernel(std::integral_constant<int, FFT512>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6904
        if (launchFftKernel(std::integral_constant<int, FFT1024>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6905
        if (launchFftKernel(std::integral_constant<int, FFT2048>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6906
        if (launchFftKernel(std::integral_constant<int, FFT4096>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6907
        if (launchFftKernel(std::integral_constant<int, FFT8192>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR; // line 6908
// line 6909
        m_softDemapIdftHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}}); // line 6910
        m_softDemapAfterDftHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}});  // line 6911
    } // line 6912
// line 6913
    return CUPHY_STATUS_SUCCESS; // line 6914
} // line 6915
// line 6916
// line 6917
void puschRxChEq::getDescrInfo(size_t& statDescrSizeBytes, // line 6918
                               size_t& statDescrAlignBytes, // line 6919
                               size_t& idftStatDescrSizeBytes, // line 6920
                               size_t& idftStatDescrAlignBytes, // line 6921
                               size_t& coefCompDynDescrSizeBytes, // line 6922
                               size_t& coefCompDynDescrAlignBytes, // line 6923
                               size_t& softDemapDynDescrSizeBytes, // line 6924
                               size_t& softDemapDynDescrAlignBytes) // line 6925
{ // line 6926
    statDescrSizeBytes  = sizeof(puschRxChEqStatDescr_t); // line 6927
    statDescrAlignBytes = alignof(puschRxChEqStatDescr_t); // line 6928
// line 6929
    idftStatDescrSizeBytes  = sizeof(puschRxChEqIdftStatDescr_t); // line 6930
    idftStatDescrAlignBytes = alignof(puschRxChEqIdftStatDescr_t); // line 6931
// line 6932
    coefCompDynDescrSizeBytes  = sizeof(puschRxChEqCoefCompDynDescrVec_t); // line 6933
    coefCompDynDescrAlignBytes = alignof(puschRxChEqCoefCompDynDescrVec_t); // line 6934
// line 6935
    softDemapDynDescrSizeBytes  = sizeof(puschRxChEqSoftDemapDynDescrVec_t); // line 6936
    softDemapDynDescrAlignBytes = alignof(puschRxChEqSoftDemapDynDescrVec_t); // line 6937
} // line 6938
// line 6939
cuphyStatus_t puschRxChEq::batchEqCoefComp(uint32_t                          chEqTimeInstIdx, // line 6940
                                           cuphyPuschRxUeGrpPrms_t*          pDrvdUeGrpPrms, // line 6941
                                           uint16_t                          nUeGrps, // line 6942
                                           uint32_t&                         nHetCfgs, // line 6943
                                           puschRxChEqCoefCompDynDescrVec_t& dynDescrVecCpu) // line 6944
{ // line 6945
// line 6946
#ifdef DO_NOT_USE_HASH_TABLE // line 6947
    // Helper to find kernel function // line 6948
    auto findKernelFunc = [](puschRxChEqCoefCompHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) { // line 6949
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx) // line 6950
        { // line 6951
            // Check if kernel function is found // line 6952
            if(func == hetCfgs[hetCfgIdx].func) break; // line 6953
// line 6954
            // Check if no more kernel functions exist // line 6955
            if(nullptr == hetCfgs[hetCfgIdx].func) // line 6956
            { // line 6957
                hetCfgIdx = -1; // line 6958
                break; // line 6959
            } // line 6960
        } // line 6961
// line 6962
        // Exhausted all heterogenous configs possible  // line 6963
        if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1; // line 6964
    }; // line 6965
#else // line 6966
    m_chEqCoefCompHashTable.clear(); // line 6967
#endif // line 6968
// line 6969
    // Initialize the batch config data structure // line 6970
    puschRxChEqCoefCompHetCfgVec_t& hetCfgs = m_coefCompHetCfgsVecArr[chEqTimeInstIdx];         // line 6971
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0}); // line 6972
// line 6973
#ifdef ENABLE_DEBUG // line 6974
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps); // line 6975
#endif // line 6976
// line 6977
    nHetCfgs = 0; // line 6978
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx) // line 6979
    { // line 6980
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx]; // line 6981
// line 6982
        // Skip UE group if there aren't enough DMRS additional positions // line 6983
        // # of time domain channel estimates and equalizer coefficients is equal to the number of DMRS additional positions + 1 // line 6984
        if(chEqTimeInstIdx > drvdUeGrpPrms.dmrsAddlnPos)  continue; // line 6985
// line 6986
        uint16_t nPrb = drvdUeGrpPrms.nPrb; // line 6987
// line 6988
        if(drvdUeGrpPrms.nLayers > drvdUeGrpPrms.nRxAnt) // line 6989
        { // line 6990
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Number of layers are greater than number of receive antennas.", __FUNCTION__); // line 6991
            return CUPHY_STATUS_INTERNAL_ERROR; // line 6992
        } // line 6993
// line 6994
#ifdef DO_NOT_USE_HASH_TABLE // line 6995
        // @todo: extend kernelSelectL2 to support a mode which only determines the kernel function // line 6996
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 6997
        coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 6998
                               drvdUeGrpPrms.nLayers, // line 6999
                               nPrb, // line 7000
                               nUeGrps, // line 7001
                               drvdUeGrpPrms.tInfoHEst.elemType, // line 7002
                               drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7003
                               launchCfg); // line 7004
// line 7005
        // Check if the heterognous configuration already exists // line 7006
        int32_t hetCfgIdx = 0; // line 7007
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx); // line 7008
// line 7009
        // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7010
        if(-1 != hetCfgIdx) // line 7011
        { // line 7012
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7013
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7014
            { // line 7015
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7016
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7017
            } // line 7018
// line 7019
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7020
            hetCfg.nUeGrps++; // line 7021
#ifdef ENABLE_DEBUG // line 7022
            NVLOGI_FMT(NVLOG_PUSCH, "{}: chEqTimeInstIdx {} UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nRxAnt {} nLayers {})", __FUNCTION__, chEqTimeInstIdx, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7023
#endif // line 7024
        } // line 7025
        // New heterogenous configuration found // line 7026
        else // line 7027
        { // line 7028
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7029
            { // line 7030
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7031
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7032
            } // line 7033
// line 7034
            int32_t      newHetCfgIdx           = nHetCfgs++; // line 7035
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7036
            hetCfg.func                         = launchCfg.kernelNodeParamsDriver.func; // line 7037
            hetCfg.nMaxPrb                      = nPrb; // line 7038
// line 7039
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7040
            hetCfg.nUeGrps++; // line 7041
// line 7042
#ifdef ENABLE_DEBUG // line 7043
            NVLOGI_FMT(NVLOG_PUSCH, "{}: chEqTimeInstIdx {} UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nRxAnt {} nLayers {})", __FUNCTION__, chEqTimeInstIdx, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7044
#endif // line 7045
        } // line 7046
#else //USE_HASH // line 7047
        // FixMe: it is assumed all UE groups use the same element type for tInfoHEst and tInfoEqCoef, // line 7048
        // hence hash table is built only based on nRxAnt, nLayers // line 7049
        bool newHetCfgFound = false; // line 7050
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7051
        auto hashKey = std::make_tuple(drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7052
        auto hashItr = m_chEqCoefCompHashTable.find(hashKey); // line 7053
        if (hashItr == m_chEqCoefCompHashTable.end() ) // line 7054
        { // line 7055
            // key not found in the existing table // line 7056
            // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function // line 7057
            coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7058
                                   drvdUeGrpPrms.nLayers, // line 7059
                                   nPrb, // line 7060
                                   nUeGrps, // line 7061
                                   drvdUeGrpPrms.tInfoHEst.elemType, // line 7062
                                   drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7063
                                   launchCfg); // line 7064
            newHetCfgFound = true; // line 7065
            { // line 7066
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7067
                MemtraceDisableScope md; // line 7068
                // check to ensure the function pointer is indeed not available in the hash table // line 7069
                for (auto it = m_chEqCoefCompHashTable.begin(); it != m_chEqCoefCompHashTable.end(); it++) // line 7070
                { // line 7071
                    if (launchCfg.kernelNodeParamsDriver.func == it->second.func) // line 7072
                    { // line 7073
                        newHetCfgFound = false;  //despite a new key combination, this het config has been already registered // line 7074
                        hashItr = it;            //update hashItr to refer to the existing // line 7075
                        m_chEqCoefCompHashTable[hashKey] = it->second; //add the new key combination to the table // line 7076
                        break; // line 7077
                    } // line 7078
                } // line 7079
            } // line 7080
        } // line 7081
// line 7082
        if (newHetCfgFound) // line 7083
        { // line 7084
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7085
            { // line 7086
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7087
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7088
            } // line 7089
// line 7090
            int32_t      newHetCfgIdx           = nHetCfgs++; // line 7091
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7092
            hetCfg.func                         = launchCfg.kernelNodeParamsDriver.func; // line 7093
            hetCfg.nMaxPrb                      = nPrb; // line 7094
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7095
            hetCfg.nUeGrps++; // line 7096
// line 7097
            // update the hash table // line 7098
            { // line 7099
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7100
                MemtraceDisableScope md; // line 7101
                m_chEqCoefCompHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // line 7102
            } // line 7103
        } // line 7104
        else // line 7105
        { // line 7106
            // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7107
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx; // line 7108
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7109
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7110
            { // line 7111
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7112
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7113
            } // line 7114
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb; // line 7115
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7116
            hetCfg.nUeGrps++; // line 7117
        } // line 7118
#endif //DO_NOT_USE_HASH_TABLE // line 7119
// line 7120
    } // line 7121
    return CUPHY_STATUS_SUCCESS; // line 7122
} // line 7123
// line 7124
cuphyStatus_t puschRxChEq::setupCoefCompute(cuphyPuschRxUeGrpPrms_t*      pDrvdUeGrpPrmsCpu, // line 7125
                                            cuphyPuschRxUeGrpPrms_t*      pDrvdUeGrpPrmsGpu, // line 7126
                                            uint16_t                      nUeGrps, // line 7127
                                            uint16_t                      nMaxPrb, // line 7128
                                            uint8_t                       enableCfoCorrection, // line 7129
                                            uint8_t                       enablePuschTdi, // line 7130
                                            bool                          enableCpuToGpuDescrAsyncCpy, // line 7131
                                            void**                        ppDynDescrsCpu, // line 7132
                                            void**                        ppDynDescrsGpu, // line 7133
                                            cuphyPuschRxChEqLaunchCfgs_t* pLaunchCfgs, // line 7134
                                            cudaStream_t                  strm) // line 7135
{ // line 7136
// line 7137
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !ppDynDescrsCpu || !ppDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT; // line 7138
// line 7139
    int32_t estimates = 1; // line 7140
    if (enablePuschTdi) { // line 7141
        estimates = CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ; // line 7142
    } // line 7143
// line 7144
    for(int32_t chEqTimeInstIdx = 0; chEqTimeInstIdx < estimates; ++chEqTimeInstIdx) // line 7145
    { // line 7146
        if(!ppDynDescrsCpu[chEqTimeInstIdx] || !ppDynDescrsGpu[chEqTimeInstIdx]) return CUPHY_STATUS_INVALID_ARGUMENT; // line 7147
// line 7148
        cuphyPuschRxChEqLaunchCfgs_t&     launchCfgs     = pLaunchCfgs[chEqTimeInstIdx]; // line 7149
        puschRxChEqCoefCompDynDescrVec_t& dynDescrVecCpu = *(static_cast<puschRxChEqCoefCompDynDescrVec_t*>(ppDynDescrsCpu[chEqTimeInstIdx])); // line 7150
        cuphyStatus_t status = batchEqCoefComp(chEqTimeInstIdx, // line 7151
                                               pDrvdUeGrpPrmsCpu, // line 7152
                                               nUeGrps, // line 7153
                                               launchCfgs.nCfgs, // line 7154
                                               dynDescrVecCpu); // line 7155
// line 7156
        if(CUPHY_STATUS_SUCCESS != status) // line 7157
        { // line 7158
            return status; // line 7159
        } // line 7160
// line 7161
// line 7162
        puschRxChEqCoefCompDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqCoefCompDynDescrVec_t*>(ppDynDescrsGpu[chEqTimeInstIdx])); // line 7163
        for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx) // line 7164
        { // line 7165
            // Skip rest of the setup if there are no UE groups corresponding to the channel equalizer instance and hetCfg // line 7166
            if(0 == m_coefCompHetCfgsVecArr[chEqTimeInstIdx][hetCfgIdx].nUeGrps) continue; // line 7167
// line 7168
            // Setup descriptor in CPU memory // line 7169
            puschRxChEqCoefCompDynDescr_t&  dynDescr    = dynDescrVecCpu[hetCfgIdx]; // line 7170
            puschRxChEqCoefCompHetCfg_t const& hetCfg   = m_coefCompHetCfgsVecArr[chEqTimeInstIdx][hetCfgIdx]; // line 7171
            puschRxChEqCoefCompKernelArgs_t& kernelArgs = m_coefCompKernelArgsArr[chEqTimeInstIdx][hetCfgIdx]; // line 7172
// line 7173
            dynDescr.chEqTimeInstIdx = chEqTimeInstIdx; // line 7174
            dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu; // line 7175
// line 7176
            // Optional descriptor copy to GPU memory // line 7177
            if(enableCpuToGpuDescrAsyncCpy) // line 7178
            { // line 7179
                CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqCoefCompDynDescr_t), cudaMemcpyHostToDevice, strm)); // line 7180
            } // line 7181
// line 7182
            // Select kernel // line 7183
            cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx]; // line 7184
// line 7185
            // TODO: Optimize function to determine kernel selection and launch geometry separately // line 7186
            int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0]; // line 7187
            cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx];                 // line 7188
            coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7189
                                   drvdUeGrpPrms.nLayers, // line 7190
                                   hetCfg.nMaxPrb, // line 7191
                                   hetCfg.nUeGrps, // line 7192
                                   drvdUeGrpPrms.tInfoHEst.elemType, // line 7193
                                   drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7194
                                   launchCfg); // line 7195
// line 7196
            if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func) // line 7197
            { // line 7198
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__); // line 7199
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7200
            }                                    // line 7201
// line 7202
            kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx];             // line 7203
            launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr; // line 7204
            launchCfg.kernelArgs[1] = &dynDescr; // line 7205
// line 7206
            launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]); // line 7207
        } // line 7208
    } // line 7209
    return CUPHY_STATUS_SUCCESS; // line 7210
} // line 7211
// line 7212
cuphyStatus_t puschRxChEq::batchEqSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 7213
                                            uint16_t                           nUeGrps, // line 7214
                                            uint16_t                           symbolBitmask, // line 7215
                                            uint32_t&                          nHetCfgs, // line 7216
                                            puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu) // line 7217
{ // line 7218
#ifdef DO_NOT_USE_HASH_TABLE // line 7219
    // Helper to find kernel function // line 7220
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) { // line 7221
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx) // line 7222
        { // line 7223
            // Check if kernel function is found // line 7224
            if(func == hetCfgs[hetCfgIdx].func) break; // line 7225
// line 7226
            // Check if no more kernel functions exist // line 7227
            if(nullptr == hetCfgs[hetCfgIdx].func) // line 7228
            { // line 7229
                hetCfgIdx = -1; // line 7230
                break; // line 7231
            } // line 7232
        } // line 7233
// line 7234
         // Exhausted all heterogenous configs possible  // line 7235
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1; // line 7236
    }; // line 7237
#else // line 7238
    m_chEqSoftDmpHashTable.clear(); // line 7239
#endif // line 7240
// line 7241
    // Initialize the batch config data structure     // line 7242
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapHetCfgVec[0]:m_softDemapHetCfgVec[1]; // line 7243
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}); // line 7244
// line 7245
#if 0 // line 7246
    // Debug code to initialize hetCfgUeGrpMap with -1s    // line 7247
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu) // line 7248
    { // line 7249
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1); // line 7250
    } // line 7251
#endif     // line 7252
// line 7253
// line 7254
#ifdef ENABLE_DEBUG // line 7255
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps); // line 7256
#endif // line 7257
// line 7258
    nHetCfgs = 0; // line 7259
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx) // line 7260
    { // line 7261
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx]; // line 7262
// line 7263
        uint16_t nPrb    = drvdUeGrpPrms.nPrb; // line 7264
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym; // line 7265
        if(drvdUeGrpPrms.nDmrsCdmGrpsNoData==1) // line 7266
        { // line 7267
            nDataSym += drvdUeGrpPrms.nDmrsSyms; // line 7268
        } // line 7269
// line 7270
#ifdef DO_NOT_USE_HASH_TABLE // line 7271
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function // line 7272
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7273
        softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7274
                                drvdUeGrpPrms.nLayers, // line 7275
                                nDataSym, // line 7276
                                nPrb, // line 7277
                                nUeGrps, // line 7278
                                symbolBitmask, // line 7279
                                drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7280
                                drvdUeGrpPrms.tInfoDataRx.elemType, // line 7281
                                drvdUeGrpPrms.tInfoLLR.elemType, // line 7282
                                launchCfg); // line 7283
// line 7284
        // Check if the heterognous configuration already exists // line 7285
        int32_t hetCfgIdx = 0; // line 7286
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx); // line 7287
// line 7288
        // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7289
        if(-1 != hetCfgIdx) // line 7290
        { // line 7291
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7292
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7293
            { // line 7294
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7295
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7296
            } // line 7297
// line 7298
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb; // line 7299
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7300
            if (drvdUeGrpPrms.nLayers > hetCfg.nMaxLayers) hetCfg.nMaxLayers = drvdUeGrpPrms.nLayers; // line 7301
// line 7302
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7303
            hetCfg.nUeGrps++; // line 7304
// line 7305
#ifdef ENABLE_DEBUG // line 7306
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7307
#endif // line 7308
        } // line 7309
        // New heterogenous configuration found // line 7310
        else // line 7311
        { // line 7312
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7313
            { // line 7314
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7315
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7316
            } // line 7317
// line 7318
            int32_t      newHetCfgIdx            = nHetCfgs++; // line 7319
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7320
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func; // line 7321
            hetCfg.nMaxPrb                       = nPrb; // line 7322
            hetCfg.nMaxDataSym                   = nDataSym; // line 7323
            hetCfg.nMaxLayers                    = drvdUeGrpPrms.nLayers; // line 7324
// line 7325
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7326
            hetCfg.nUeGrps++; // line 7327
// line 7328
#ifdef ENABLE_DEBUG // line 7329
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7330
#endif // line 7331
        } // line 7332
#else // using hash table // line 7333
        // FixMe: it is assumed all UE groups use the same element type for tInfoHEst and tInfoEqCoef, // line 7334
        // hence hash table is built only based on nRxAnt // line 7335
        bool newHetCfgFound = false; // line 7336
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7337
        auto hashKey = drvdUeGrpPrms.nRxAnt; // line 7338
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey); // line 7339
        if ( hashItr == m_chEqSoftDmpHashTable.end() ) // line 7340
        { // line 7341
            // key not found in the existing table // line 7342
            softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7343
                                    drvdUeGrpPrms.nLayers, // line 7344
                                    nDataSym, // line 7345
                                    nPrb, // line 7346
                                    nUeGrps, // line 7347
                                    symbolBitmask, // line 7348
                                    drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7349
                                    drvdUeGrpPrms.tInfoDataRx.elemType, // line 7350
                                    drvdUeGrpPrms.tInfoLLR.elemType, // line 7351
                                    launchCfg); // line 7352
            newHetCfgFound = true; // line 7353
            { // line 7354
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7355
                MemtraceDisableScope md; // line 7356
                // check to ensure the function pointer is indeed not available in the hash table // line 7357
                for(auto it = m_chEqSoftDmpHashTable.begin(); it != m_chEqSoftDmpHashTable.end(); it++) // line 7358
                { // line 7359
                    if(launchCfg.kernelNodeParamsDriver.func == it->second.func) // line 7360
                    { // line 7361
                        newHetCfgFound                  = false;      //despite a new key combination, this het config has been already registered // line 7362
                        hashItr                         = it;         //update hashItr to refer to the existing // line 7363
                        m_chEqSoftDmpHashTable[hashKey] = it->second; //add the new key combination to the table // line 7364
                        break; // line 7365
                    } // line 7366
                } // line 7367
            } // line 7368
        } // line 7369
// line 7370
        if (newHetCfgFound) // line 7371
        { // line 7372
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7373
            { // line 7374
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7375
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7376
            } // line 7377
// line 7378
            int32_t      newHetCfgIdx            = nHetCfgs++; // line 7379
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7380
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func; // line 7381
            hetCfg.nMaxPrb                       = nPrb; // line 7382
            hetCfg.nMaxDataSym                   = nDataSym; // line 7383
            hetCfg.nMaxLayers                    = drvdUeGrpPrms.nLayers; // line 7384
// line 7385
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7386
            hetCfg.nUeGrps++; // line 7387
// line 7388
            // update the hash table // line 7389
            { // line 7390
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7391
                MemtraceDisableScope md; // line 7392
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // line 7393
            } // line 7394
        } // line 7395
        else // line 7396
        { // line 7397
            // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7398
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx; // line 7399
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7400
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7401
            { // line 7402
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7403
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7404
            } // line 7405
// line 7406
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb; // line 7407
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7408
            if (drvdUeGrpPrms.nLayers > hetCfg.nMaxLayers) hetCfg.nMaxLayers = drvdUeGrpPrms.nLayers; // line 7409
// line 7410
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7411
            hetCfg.nUeGrps++; // line 7412
        } // line 7413
#endif // line 7414
    } // line 7415
    return CUPHY_STATUS_SUCCESS; // line 7416
} //batchEqSoftDemap // line 7417
// line 7418
//#ifndef FAST_COMPILE // line 7419
cuphyStatus_t puschRxChEq::batchEqSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 7420
                                                uint16_t                           nUeGrps, // line 7421
                                                uint16_t                           symbolBitmask, // line 7422
                                                uint                               cudaDeviceArch,    // line 7423
                                                uint32_t&                          nHetCfgs, // line 7424
                                                puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu) // line 7425
{ // line 7426
#ifdef DO_NOT_USE_HASH_TABLE_FOR_IDFT // line 7427
    // Helper to find kernel function // line 7428
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) { // line 7429
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx) // line 7430
        { // line 7431
            // Check if kernel function is found // line 7432
            if(func == hetCfgs[hetCfgIdx].func) break; // line 7433
// line 7434
            // Check if no more kernel functions exist // line 7435
            if(nullptr == hetCfgs[hetCfgIdx].func) // line 7436
            { // line 7437
                hetCfgIdx = -1; // line 7438
                break; // line 7439
            } // line 7440
        } // line 7441
// line 7442
         // Exhausted all heterogenous configs possible  // line 7443
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1; // line 7444
    }; // line 7445
#else // line 7446
    m_chEqSoftDmpHashTable.clear(); // line 7447
#endif // line 7448
// line 7449
    // Initialize the batch config data structure     // line 7450
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftHetCfgVec[0]:m_softDemapIdftHetCfgVec[1]; // line 7451
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}); // line 7452
// line 7453
#if 0 // line 7454
    // Debug code to initialize hetCfgUeGrpMap with -1s    // line 7455
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu) // line 7456
    { // line 7457
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1); // line 7458
    } // line 7459
#endif     // line 7460
// line 7461
// line 7462
#ifdef ENABLE_DEBUG // line 7463
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps); // line 7464
#endif // line 7465
    nHetCfgs = 0; // line 7466
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx) // line 7467
    { // line 7468
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx]; // line 7469
// line 7470
        uint16_t nPrb    = drvdUeGrpPrms.nPrb; // line 7471
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym; // line 7472
// line 7473
#ifdef DO_NOT_USE_HASH_TABLE_FOR_IDFT // line 7474
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function // line 7475
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7476
        softDemapIdftKernelSelectL1(nDataSym, // line 7477
                                    nPrb, // line 7478
                                    nUeGrps, // line 7479
                                    symbolBitmask, // line 7480
                                    cudaDeviceArch, // line 7481
                                    drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7482
                                    drvdUeGrpPrms.tInfoDataRx.elemType, // line 7483
                                    drvdUeGrpPrms.tInfoLLR.elemType, // line 7484
                                    launchCfg); // line 7485
// line 7486
        // Check if the heterognous configuration already exists // line 7487
        int32_t hetCfgIdx = 0; // line 7488
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx); // line 7489
// line 7490
        // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7491
        if(-1 != hetCfgIdx) // line 7492
        { // line 7493
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7494
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7495
            { // line 7496
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7497
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7498
            } // line 7499
// line 7500
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb; // line 7501
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7502
// line 7503
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7504
            hetCfg.nUeGrps++; // line 7505
// line 7506
#ifdef ENABLE_DEBUG // line 7507
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7508
#endif // line 7509
        } // line 7510
        // New heterogenous configuration found // line 7511
        else // line 7512
        { // line 7513
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7514
            { // line 7515
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7516
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7517
            } // line 7518
// line 7519
            int32_t                       newHetCfgIdx = nHetCfgs++; // line 7520
            puschRxChEqSoftDemapHetCfg_t& hetCfg       = hetCfgs[newHetCfgIdx]; // line 7521
            hetCfg.func                                = launchCfg.kernelNodeParamsDriver.func; // line 7522
            hetCfg.nMaxPrb                             = nPrb; // line 7523
            hetCfg.nMaxDataSym                         = nDataSym; // line 7524
// line 7525
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7526
            hetCfg.nUeGrps++; // line 7527
// line 7528
#ifdef ENABLE_DEBUG // line 7529
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7530
#endif // line 7531
        } // line 7532
#else   // using hash table TODO: there is a bug to support heterogenous configurations // line 7533
        // FixMe: it is assumed all UE groups use the same element type for tInfoEqCoef, tInfoDataRx, and tInfoLLR // line 7534
        // therefor use of hash table here is trivial and a fixed hash key is used here // line 7535
        int hashKey = 0; // line 7536
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey); // line 7537
        if ( hashItr == m_chEqSoftDmpHashTable.end() ) // line 7538
        { // line 7539
            // New heterogenous configuration found // line 7540
            cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7541
            softDemapIdftKernelSelectL1(nDataSym, // line 7542
                                        nPrb, // line 7543
                                        nUeGrps, // line 7544
                                        symbolBitmask, // line 7545
                                        cudaDeviceArch, // line 7546
                                        drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7547
                                        drvdUeGrpPrms.tInfoDataRx.elemType, // line 7548
                                        drvdUeGrpPrms.tInfoLLR.elemType, // line 7549
                                        launchCfg); // line 7550
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7551
            { // line 7552
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7553
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7554
            } // line 7555
// line 7556
            int32_t newHetCfgIdx                 = nHetCfgs++; // line 7557
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7558
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func; // line 7559
            hetCfg.nMaxPrb                       = nPrb; // line 7560
            hetCfg.nMaxDataSym                   = nDataSym; // line 7561
// line 7562
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7563
            hetCfg.nUeGrps++; // line 7564
// line 7565
            // update the hash table // line 7566
            { // line 7567
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7568
                MemtraceDisableScope md; // line 7569
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // key is constant // line 7570
            } // line 7571
        } // line 7572
        else // line 7573
        { // line 7574
            // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7575
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx; // line 7576
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7577
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7578
            { // line 7579
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7580
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7581
            } // line 7582
// line 7583
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb; // line 7584
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7585
// line 7586
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7587
            hetCfg.nUeGrps++; // line 7588
        } // line 7589
#endif //DO_NOT_USE_HASH_TABLE_FOR_IDFT // line 7590
    } // line 7591
    return CUPHY_STATUS_SUCCESS; // line 7592
} //puschRxChEq::batchEqSoftDemapIdft // line 7593
// line 7594
cuphyStatus_t puschRxChEq::batchEqSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 7595
                                                    uint16_t                           nUeGrps, // line 7596
                                                    uint16_t                           symbolBitmask, // line 7597
                                                    uint32_t&                          nHetCfgs, // line 7598
                                                    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu) // line 7599
{ // line 7600
#ifdef DO_NOT_USE_HASH_TABLE // line 7601
    // Helper to find kernel function // line 7602
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) { // line 7603
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx) // line 7604
        { // line 7605
            // Check if kernel function is found // line 7606
            if(func == hetCfgs[hetCfgIdx].func) break; // line 7607
// line 7608
            // Check if no more kernel functions exist // line 7609
            if(nullptr == hetCfgs[hetCfgIdx].func) // line 7610
            { // line 7611
                hetCfgIdx = -1; // line 7612
                break; // line 7613
            } // line 7614
        } // line 7615
// line 7616
         // Exhausted all heterogenous configs possible  // line 7617
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1; // line 7618
    }; // line 7619
#else // line 7620
    m_chEqSoftDmpHashTable.clear(); // line 7621
#endif // line 7622
// line 7623
    // Initialize the batch config data structure     // line 7624
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftHetCfgVec[0]:m_softDemapAfterDftHetCfgVec[1]; // line 7625
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}); // line 7626
// line 7627
#if 0 // line 7628
    // Debug code to initialize hetCfgUeGrpMap with -1s    // line 7629
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu) // line 7630
    { // line 7631
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1); // line 7632
    } // line 7633
#endif     // line 7634
// line 7635
// line 7636
#ifdef ENABLE_DEBUG // line 7637
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps); // line 7638
#endif // line 7639
// line 7640
    nHetCfgs = 0; // line 7641
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx) // line 7642
    { // line 7643
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx]; // line 7644
// line 7645
        uint16_t nPrb    = drvdUeGrpPrms.nPrb; // line 7646
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym; // line 7647
// line 7648
#ifdef DO_NOT_USE_HASH_TABLE // line 7649
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function // line 7650
        cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7651
        softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7652
                                        drvdUeGrpPrms.nLayers, // line 7653
                                        nDataSym, // line 7654
                                        nPrb, // line 7655
                                        nUeGrps, // line 7656
                                        symbolBitmask, // line 7657
                                        drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7658
                                        drvdUeGrpPrms.tInfoDataRx.elemType, // line 7659
                                        drvdUeGrpPrms.tInfoLLR.elemType, // line 7660
                                        launchCfg); // line 7661
// line 7662
        // Check if the heterognous configuration already exists // line 7663
        int32_t hetCfgIdx = 0; // line 7664
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx); // line 7665
// line 7666
        // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7667
        if(-1 != hetCfgIdx) // line 7668
        { // line 7669
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7670
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7671
            { // line 7672
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7673
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7674
            } // line 7675
// line 7676
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb; // line 7677
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7678
// line 7679
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7680
            hetCfg.nUeGrps++; // line 7681
// line 7682
#ifdef ENABLE_DEBUG // line 7683
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7684
#endif // line 7685
        } // line 7686
        // New heterogenous configuration found // line 7687
        else // line 7688
        { // line 7689
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7690
            { // line 7691
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7692
                return CUPHY_STATUS_INTERNAL_ERROR; // line 7693
            } // line 7694
// line 7695
            int32_t      newHetCfgIdx            = nHetCfgs++; // line 7696
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7697
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func; // line 7698
            hetCfg.nMaxPrb                       = nPrb; // line 7699
            hetCfg.nMaxDataSym                   = nDataSym; // line 7700
// line 7701
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7702
            hetCfg.nUeGrps++; // line 7703
// line 7704
#ifdef ENABLE_DEBUG // line 7705
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers); // line 7706
#endif // line 7707
        } // line 7708
#else // using hash table // line 7709
        // FixMe: it is assumed all UE groups use the same element type for tInfoEqCoef, tInfoDataRx, and tInfoLLR // line 7710
        // therefor use of hash table here is trivial and a fixed hash key is used here // line 7711
        int hashKey = 0; // line 7712
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey); // line 7713
        if ( hashItr == m_chEqSoftDmpHashTable.end() ) // line 7714
        { // line 7715
            // New heterogenous configuration found // line 7716
            cuphyPuschRxChEqLaunchCfg_t launchCfg; // line 7717
            softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7718
                                            drvdUeGrpPrms.nLayers, // line 7719
                                            nDataSym, // line 7720
                                            nPrb, // line 7721
                                            nUeGrps, // line 7722
                                            symbolBitmask, // line 7723
                                            drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7724
                                            drvdUeGrpPrms.tInfoDataRx.elemType, // line 7725
                                            drvdUeGrpPrms.tInfoLLR.elemType, // line 7726
                                            launchCfg); // line 7727
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS) // line 7728
            { // line 7729
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__); // line 7730
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7731
            } // line 7732
// line 7733
            int32_t      newHetCfgIdx            = nHetCfgs++; // line 7734
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx]; // line 7735
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func; // line 7736
            hetCfg.nMaxPrb                       = nPrb; // line 7737
            hetCfg.nMaxDataSym                   = nDataSym; // line 7738
// line 7739
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7740
            hetCfg.nUeGrps++; // line 7741
// line 7742
            // update the hash table // line 7743
            { // line 7744
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc // line 7745
                MemtraceDisableScope md; // line 7746
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // key is constant // line 7747
            } // line 7748
        } // line 7749
        else // line 7750
        { // line 7751
            // If a heterogenous configuration already exists then increment the # of UE groups for that config // line 7752
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx; // line 7753
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx]; // line 7754
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED) // line 7755
            { // line 7756
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__); // line 7757
               return CUPHY_STATUS_INTERNAL_ERROR; // line 7758
            } // line 7759
// line 7760
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb; // line 7761
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym; // line 7762
// line 7763
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx; // line 7764
            hetCfg.nUeGrps++; // line 7765
        } // line 7766
#endif //DO_NOT_USE_HASH_TABLE // line 7767
    } // line 7768
    return CUPHY_STATUS_SUCCESS; // line 7769
} //puschRxChEq::batchEqSoftDemapAfterDft // line 7770
//#endif // line 7771
// line 7772
cuphyStatus_t puschRxChEq::setupSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 7773
                                          cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 7774
                                          uint16_t                           nUeGrps, // line 7775
                                          uint16_t                           nMaxPrb, // line 7776
                                          uint8_t                            enableCfoCorrection, // line 7777
                                          uint8_t                            enablePuschTdi, // line 7778
                                          uint16_t                           symbolBitmask, // line 7779
                                          bool                               enableCpuToGpuDescrAsyncCpy, // line 7780
                                          puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 7781
                                          void*                              pDynDescrsGpu, // line 7782
                                          cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 7783
                                          cudaStream_t                       strm) // line 7784
{ // line 7785
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT; // line 7786
// line 7787
    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 7788
    { // line 7789
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask); // line 7790
        return CUPHY_STATUS_INVALID_ARGUMENT; // line 7791
    } // line 7792
// line 7793
    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs; // line 7794
    cuphyStatus_t status = batchEqSoftDemap(pDrvdUeGrpPrmsCpu, // line 7795
                                            nUeGrps, // line 7796
                                            symbolBitmask, // line 7797
                                            launchCfgs.nCfgs, // line 7798
                                            dynDescrVecCpu); // line 7799
// line 7800
    if(CUPHY_STATUS_SUCCESS != status) // line 7801
    { // line 7802
        return status; // line 7803
    } // line 7804
// line 7805
    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu)); // line 7806
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx) // line 7807
    { // line 7808
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg // line 7809
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 7810
        { // line 7811
          if(0 == m_softDemapHetCfgVec[0][hetCfgIdx].nUeGrps) continue; // line 7812
        } // line 7813
        else // line 7814
        { // line 7815
          if(0 == m_softDemapHetCfgVec[1][hetCfgIdx].nUeGrps) continue; // line 7816
        } // line 7817
        // Setup descriptor in CPU memory // line 7818
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx]; // line 7819
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   =  (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapHetCfgVec[0][hetCfgIdx]:m_softDemapHetCfgVec[1][hetCfgIdx]; // line 7820
        puschRxChEqSoftDemapKernelArgs_t& kernelArgs =  (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapKernelArgsArr[0][hetCfgIdx]:m_softDemapKernelArgsArr[1][hetCfgIdx]; // line 7821
// line 7822
        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu; // line 7823
// line 7824
        // Because the kernel is now grid constant, we do not need to copy the descriptor to GPU memory // line 7825
// line 7826
        // Select kernel // line 7827
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx]; // line 7828
// line 7829
        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0]; // line 7830
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx]; // line 7831
        softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 7832
                                hetCfg.nMaxLayers, // line 7833
                                hetCfg.nMaxDataSym, // line 7834
                                hetCfg.nMaxPrb, // line 7835
                                hetCfg.nUeGrps, // line 7836
                                symbolBitmask, // line 7837
                                drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7838
                                drvdUeGrpPrms.tInfoDataRx.elemType, // line 7839
                                drvdUeGrpPrms.tInfoLLR.elemType, // line 7840
                                launchCfg); // line 7841
// line 7842
        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func) // line 7843
        { // line 7844
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__); // line 7845
           return CUPHY_STATUS_INTERNAL_ERROR; // line 7846
        }           // line 7847
// line 7848
        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx]; // line 7849
        launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr; // line 7850
        launchCfg.kernelArgs[1] = &dynDescr; // line 7851
// line 7852
        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]); // line 7853
    } // line 7854
    return CUPHY_STATUS_SUCCESS; // line 7855
} //setupSoftDemap // line 7856
// line 7857
cuphyStatus_t puschRxChEq::setupSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 7858
                                              cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 7859
                                              uint16_t                           nUeGrps, // line 7860
                                              uint16_t                           nMaxPrb, // line 7861
                                              uint                               cudaDeviceArch,    // line 7862
                                              uint8_t                            enableCfoCorrection, // line 7863
                                              uint8_t                            enablePuschTdi, // line 7864
                                              uint16_t                           symbolBitmask, // line 7865
                                              bool                               enableCpuToGpuDescrAsyncCpy, // line 7866
                                              puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 7867
                                              void*                              pDynDescrsGpu, // line 7868
                                              cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 7869
                                              cudaStream_t                       strm) // line 7870
{ // line 7871
//#ifndef FAST_COMPILE // line 7872
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT; // line 7873
// line 7874
    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 7875
    { // line 7876
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask); // line 7877
        return CUPHY_STATUS_INVALID_ARGUMENT; // line 7878
    } // line 7879
// line 7880
    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs; // line 7881
    cuphyStatus_t status = batchEqSoftDemapIdft(pDrvdUeGrpPrmsCpu, // line 7882
                                                 nUeGrps, // line 7883
                                                 symbolBitmask, // line 7884
                                                 cudaDeviceArch,    // line 7885
                                                 launchCfgs.nCfgs, // line 7886
                                                 dynDescrVecCpu); // line 7887
    if(CUPHY_STATUS_SUCCESS != status) // line 7888
    { // line 7889
        return status; // line 7890
    } // line 7891
// line 7892
    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu)); // line 7893
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx) // line 7894
    { // line 7895
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg // line 7896
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 7897
        { // line 7898
            if(0 == m_softDemapIdftHetCfgVec[0][hetCfgIdx].nUeGrps) continue; // line 7899
        } // line 7900
        else // line 7901
        { // line 7902
            if(0 == m_softDemapIdftHetCfgVec[1][hetCfgIdx].nUeGrps) continue; // line 7903
        } // line 7904
// line 7905
        // Setup descriptor in CPU memory // line 7906
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx]; // line 7907
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftHetCfgVec[0][hetCfgIdx]:m_softDemapIdftHetCfgVec[1][hetCfgIdx]; // line 7908
        puschRxChEqSoftDemapIdftKernelArgs_t& kernelArgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftKernelArgsArr[0][hetCfgIdx]:m_softDemapIdftKernelArgsArr[1][hetCfgIdx]; // line 7909
// line 7910
        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu; // line 7911
// line 7912
        // Optional descriptor copy to GPU memory // line 7913
        if(enableCpuToGpuDescrAsyncCpy) // line 7914
        { // line 7915
            // Unchecked return value // line 7916
            CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqSoftDemapDynDescr_t), cudaMemcpyHostToDevice, strm)); // line 7917
        } // line 7918
// line 7919
        // Select kernel // line 7920
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx]; // line 7921
// line 7922
        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0]; // line 7923
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx]; // line 7924
        softDemapIdftKernelSelectL1(hetCfg.nMaxDataSym, // line 7925
                                     hetCfg.nMaxPrb, // line 7926
				                             hetCfg.nUeGrps, // line 7927
                                     symbolBitmask, // line 7928
                                     cudaDeviceArch,    // line 7929
			                               drvdUeGrpPrms.tInfoEqCoef.elemType, // line 7930
				                             drvdUeGrpPrms.tInfoDataRx.elemType, // line 7931
				                             drvdUeGrpPrms.tInfoLLR.elemType, // line 7932
				                             launchCfg); // line 7933
// line 7934
        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func) // line 7935
        { // line 7936
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__); // line 7937
           return CUPHY_STATUS_INTERNAL_ERROR; // line 7938
        }           // line 7939
// line 7940
        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx]; // line 7941
        launchCfg.kernelArgs[0] = &kernelArgs.pIdftStatDescr;; // line 7942
        launchCfg.kernelArgs[1] = &kernelArgs.pDynDescr; // line 7943
// line 7944
        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]); // line 7945
    } // line 7946
//#endif // line 7947
    return CUPHY_STATUS_SUCCESS; // line 7948
} //puschRxChEq::setupSoftDemapIdft // line 7949
// line 7950
cuphyStatus_t puschRxChEq::setupSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 7951
                                          cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 7952
                                          uint16_t                           nUeGrps, // line 7953
                                          uint16_t                           nMaxPrb, // line 7954
                                          uint8_t                            enableCfoCorrection, // line 7955
                                          uint8_t                            enablePuschTdi, // line 7956
                                          uint16_t                           symbolBitmask, // line 7957
                                          bool                               enableCpuToGpuDescrAsyncCpy, // line 7958
                                          puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 7959
                                          void*                              pDynDescrsGpu, // line 7960
                                          cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 7961
                                          cudaStream_t                       strm) // line 7962
{ // line 7963
//#ifndef FAST_COMPILE // line 7964
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT; // line 7965
// line 7966
    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)) // line 7967
    { // line 7968
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask); // line 7969
        return CUPHY_STATUS_INVALID_ARGUMENT; // line 7970
    } // line 7971
// line 7972
    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs; // line 7973
    cuphyStatus_t status = batchEqSoftDemapAfterDft(pDrvdUeGrpPrmsCpu, // line 7974
                                                    nUeGrps, // line 7975
                                                    symbolBitmask, // line 7976
                                                    launchCfgs.nCfgs, // line 7977
                                                    dynDescrVecCpu); // line 7978
// line 7979
    if(CUPHY_STATUS_SUCCESS != status) // line 7980
    { // line 7981
        return status; // line 7982
    } // line 7983
// line 7984
    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu)); // line 7985
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx) // line 7986
    { // line 7987
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg // line 7988
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) // line 7989
        { // line 7990
            if(0 == m_softDemapAfterDftHetCfgVec[0][hetCfgIdx].nUeGrps) continue; // line 7991
        } // line 7992
        else // line 7993
        { // line 7994
            if(0 == m_softDemapAfterDftHetCfgVec[1][hetCfgIdx].nUeGrps) continue; // line 7995
        } // line 7996
// line 7997
        // Setup descriptor in CPU memory // line 7998
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx]; // line 7999
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftHetCfgVec[0][hetCfgIdx]:m_softDemapAfterDftHetCfgVec[1][hetCfgIdx]; // line 8000
        puschRxChEqSoftDemapKernelArgs_t& kernelArgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftKernelArgsArr[0][hetCfgIdx]:m_softDemapAfterDftKernelArgsArr[1][hetCfgIdx]; // line 8001
// line 8002
        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu; // line 8003
// line 8004
        // Optional descriptor copy to GPU memory // line 8005
        if(enableCpuToGpuDescrAsyncCpy) // line 8006
        { // line 8007
            // Unchecked return value // line 8008
            CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqSoftDemapDynDescr_t), cudaMemcpyHostToDevice, strm)); // line 8009
        } // line 8010
// line 8011
        // Select kernel // line 8012
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx]; // line 8013
// line 8014
        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0]; // line 8015
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx]; // line 8016
        softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt, // line 8017
                                        drvdUeGrpPrms.nLayers, // line 8018
                                        hetCfg.nMaxDataSym, // line 8019
                                        hetCfg.nMaxPrb, // line 8020
                                        hetCfg.nUeGrps, // line 8021
                                        symbolBitmask, // line 8022
                                        drvdUeGrpPrms.tInfoEqCoef.elemType, // line 8023
                                        drvdUeGrpPrms.tInfoDataRx.elemType, // line 8024
                                        drvdUeGrpPrms.tInfoLLR.elemType, // line 8025
                                        launchCfg); // line 8026
// line 8027
        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func) // line 8028
        { // line 8029
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__); // line 8030
           return CUPHY_STATUS_INTERNAL_ERROR; // line 8031
        }           // line 8032
// line 8033
        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx]; // line 8034
        launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr; // line 8035
        launchCfg.kernelArgs[1] = &kernelArgs.pDynDescr; // line 8036
// line 8037
        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]); // line 8038
    } // line 8039
//#endif // line 8040
    return CUPHY_STATUS_SUCCESS; // line 8041
} //puschRxChEq::setupSoftDemapAfterDft // line 8042
// line 8043
// line 8044
// line 8045
// line 8046
} // namespace channel_eq // line 8047
