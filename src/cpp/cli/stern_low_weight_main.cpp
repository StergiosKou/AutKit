// Thin command-line adapter for the compiled Stern low-weight core.
#include "../core/low_weight/low_weight_native_types.hpp"
#include "../core/io/caller_lifeline.hpp"

int main(int argc, char **argv) {
  autkit_watch_inherited_lifeline(nullptr);  // exits once the caller is gone (caller_lifeline.hpp)
  return low_weight_native::stern_cli_main(argc, argv);
}
