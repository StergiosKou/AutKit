// Thin command-line adapter for the compiled CSS-logical commutator core.
#include "../core/css_logical/css_logical_native_types.hpp"
#include "../core/io/caller_lifeline.hpp"

int main(int argc, char **argv) {
  autkit_watch_inherited_lifeline(nullptr);  // exits once the caller is gone (caller_lifeline.hpp)
  return css_logical_native::comm_cli_main(argc, argv);
}
