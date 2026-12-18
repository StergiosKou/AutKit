// Thin command-line adapter for the compiled graph-automorphism core.
#include "../core/graph/graph_native_types.hpp"
#include "../core/io/caller_lifeline.hpp"

int main(int argc, char **argv) {
  autkit_watch_inherited_lifeline(nullptr);  // exits once the caller is gone (caller_lifeline.hpp)
  return graph_aut_cli_main(argc, argv);
}
