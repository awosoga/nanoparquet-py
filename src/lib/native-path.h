#pragma once

#include <string>

// File names are UTF-8, but the standard library of MSVC does not expect that

#ifdef _MSC_VER
#include <filesystem>
inline std::filesystem::path native_path(const std::string &path) {
  return std::filesystem::u8path(path);
}
#else
inline const std::string &native_path(const std::string &path) {
  return path;
}
#endif
