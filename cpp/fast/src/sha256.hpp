#pragma once

#include <string>
#include <string_view>

namespace dp::fast {

// The SHA-256 digest of these bytes, as 64 hexadecimal digits (FIPS 180-4).
[[nodiscard]] std::string sha256(std::string_view bytes);

}  // namespace dp::fast
