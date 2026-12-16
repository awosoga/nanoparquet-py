#pragma once

#include <cstdint>

#ifdef _MSC_VER
// MSVC does not have a 128 bit integer type, but its standard library has a
// class that works the same way. It is internal, so it might change.
#include <__msvc_int128.hpp>
typedef std::_Signed128 int128;
#else
typedef __int128 int128;
#endif

// Only explicit conversions from integers work everywhere, so this is for
// doubles. `x` must be a whole number, smaller than 2^127.
inline int128 int128_from_double(double x) {
  const double two64 = 18446744073709551616.0;
  const double a = x < 0 ? -x : x;
  const uint64_t high = (uint64_t) (a / two64);
  const uint64_t low = (uint64_t) (a - (double) high * two64);       // exact
  const int128 res = ((int128) high << 64) + (int128) low;
  return x < 0 ? -res : res;
}
