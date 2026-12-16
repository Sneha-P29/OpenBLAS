/***************************************************************************
Copyright (c) 2020,2025 The OpenBLAS Project
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in
the documentation and/or other materials provided with the
distribution.
3. Neither the name of the OpenBLAS project nor the names of
its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE OPENBLAS PROJECT OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "../common.h"
#include "test_helpers.h"

#define SGEMV   BLASFUNC(sgemv)
#define SHGEMV  BLASFUNC(shgemv)
#define SHGEMV_LARGEST 256

int main (int argc, char *argv[])
{
  blasint k;
  int i, j, l;
  blasint x, y;
  int ret = 0;
  int loop = SHGEMV_LARGEST;
  char transA = 'N';
  float alpha = 1.0, beta = 0.0;

  for (beta = 0; beta < 3; beta += 1) {
  for (alpha = 0; alpha < 3; alpha += 1) {
  for (l = 0; l < 2; l++) {
  for (x = 1; x <= loop; x++)
  {
    k = (x == 0) ? 0 : l + 1;
    float *A = (float *)malloc_safe(x * x * sizeof(float));
    float *B = (float *)malloc_safe(x * sizeof(float) << l);
    float *C = (float *)malloc_safe(x * sizeof(float) << l);
    hfloat16 *AA = (hfloat16 *)malloc_safe(x * x * sizeof(hfloat16));
    hfloat16 *BB = (hfloat16 *)malloc_safe(x * sizeof(hfloat16) << l);
    float *CC = (float *)malloc_safe(x * sizeof(float) << l);
    float *DD = (float *)malloc_safe(x * sizeof(float));
    if (!A || !B || !C || !AA || !BB || !DD || !CC) return 1;

    for (j = 0; j < x; j++) {
      for (i = 0; i < x; i++) {
        A[j * x + i] = ((float) rand () / (float) RAND_MAX) + 0.5f;
        AA[j * x + i] = float32to16(A[j * x + i]);
      }
      B[j << l] = ((float) rand () / (float) RAND_MAX) + 0.5f;
      BB[j << l]= float32to16(B[j << l]);
      CC[j << l] = C[j << l] = ((float) rand () / (float) RAND_MAX) + 0.5f;
    }

    for (y = 0; y < 2; y++) {
      transA = (y == 0) ? 'N' : 'T';

      memset(CC, 0, x * sizeof(float) << l);
      memset(DD, 0, x * sizeof(float));
      memset(C, 0, x * sizeof(float) << l);

      SGEMV (&transA, &x, &x, &alpha, A, &x, B, &k, &beta, C, &k);
      SHGEMV (&transA, &x, &x, &alpha, AA, &x, BB, &k, &beta, CC, &k);

      for (int idx = 0; idx < x; idx++) DD[idx] *= beta;

      for (j = 0; j < x; j++) {
        for (i = 0; i < x; i++) {
          if (transA == 'N') {
            DD[i] += alpha * float16to32(AA[j * x + i]) * float16to32(BB[j << l]);
          } else if (transA == 'T') {
            DD[j] += alpha * float16to32(AA[j * x + i]) * float16to32(BB[i << l]);
          }
        }
      }

      for (j = 0; j < x; j++) {
        if (!is_close(CC[j << l], C[j << l], 0.05f, 0.01f)) ret++;
        if (!is_close(CC[j << l], DD[j], 0.05f, 0.01f)) ret++;
      }
    }
    free(A); free(B); free(C); free(AA); free(BB); free(DD); free(CC);
  }
  }
  }
  }

  if (ret != 0) {
    fprintf (stderr, "SHGEMV FAILURES: %d\n", ret);
    return 1;
  }
  return 0;
}
