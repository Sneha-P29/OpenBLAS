/***************************************************************************
Copyright (c) 2025 The OpenBLAS Project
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
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/

#ifndef TEST_HELPERS_H
#define TEST_HELPERS_H
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

#ifdef IBFLOAT16
static float float16to32(bfloat16 value)
{
  blasint one = 1;
  float result;
  sbf16tos_(&one, &value, &one, &result, &one);
  return result;
}
#endif

#ifdef OBFLOAT16
static float truncate_float32_to_bfloat16(float value) {
  blasint one = 1;
  bfloat16 tmp;
  float result;
  sbstobf16_(&one, &value, &one, &tmp, &one);
  sbf16tos_(&one, &tmp, &one, &result, &one);
  return result;
}
#endif

#ifdef IHFLOAT16
/* hfloat16 is uint16_t on POWER and _Float16 elsewhere; move raw IEEE-754
   binary16 bits with memcpy so both representations work. */
static inline hfloat16 float32to16_bits(uint16_t bits)
{
  hfloat16 r;
  memcpy(&r, &bits, sizeof(r));
  return r;
}

static inline hfloat16 float32to16(float value)
{
  union { float f; uint32_t u; } val;
  val.f = value;
  uint32_t f = val.u;
  uint32_t sign = (f >> 16) & 0x8000;
  int32_t exp = ((f >> 23) & 0xff) - 127 + 15;
  uint32_t frac = f & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return float32to16_bits((uint16_t)sign);
    frac |= 0x800000;
    uint32_t shift = (uint32_t)(1 - exp);
    frac = frac >> (shift + 13);
    return float32to16_bits((uint16_t)(sign | frac));
  } else if (exp >= 31) {
    if (frac == 0) return float32to16_bits((uint16_t)(sign | 0x7c00));
    return float32to16_bits((uint16_t)(sign | 0x7c00 | ((frac >> 13) | 1)));
  }
  return float32to16_bits((uint16_t)(sign | ((uint32_t)exp << 10) | (frac >> 13)));
}

static inline float float16to32(hfloat16 value)
{
  uint16_t bits;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t h = bits;
  uint32_t sign = (h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t frac = h & 0x3ff;
  union { uint32_t u; float f; } res;

  if (exp == 0) {
    if (frac == 0) {
      res.u = sign;
      return res.f;
    }
    while ((frac & 0x400) == 0) {
      frac <<= 1;
      exp--;
    }
    exp++;
    frac &= 0x3ff;
    res.u = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    return res.f;
  } else if (exp == 31) {
    res.u = sign | 0x7f800000 | (frac << 13);
    return res.f;
  }

  res.u = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
  return res.f;
}
#endif

static void *malloc_safe(size_t size) {
  if (size == 0)
    return malloc(1);
  else
    return malloc(size);
}

static bool is_close(float a, float b, float rtol, float atol) {
  return fabs(a - b) <= (atol + rtol*fabs(b));
}

#endif
