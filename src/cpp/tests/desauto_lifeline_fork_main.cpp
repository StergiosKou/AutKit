// A Desauto lifeline writer is closed in every process forked from the caller, through the private registry.
#include "../core/desauto/automorphisms.cpp"

#include <sys/wait.h>

// 0 when `fd` is closed in a forked child, 1 when it is open there.
static int open_in_child(int fd) {
  const pid_t child = ::fork();
  if (child == 0) {
    _exit(::fcntl(fd, F_GETFD) == -1 && errno == EBADF ? 0 : 1);
  }
  int status = 0;
  ::waitpid(child, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 2;
}

int main() {
  int lifeline[2];
  if (::pipe(lifeline) != 0) return 10;
  register_desauto_lifeline(lifeline[1]);
  if (open_in_child(lifeline[1]) != 0) return 1;
  if (::fcntl(lifeline[1], F_GETFD) == -1) return 2;
  // A forked child stays alive, yet the reader sees end-of-file once this process closes its writer.
  const pid_t keeper = ::fork();
  if (keeper == 0) {
    ::sleep(30);
    _exit(0);
  }
  unregister_desauto_lifeline(lifeline[1]);
  ::close(lifeline[1]);
  char byte = 0;
  const ssize_t got = ::read(lifeline[0], &byte, 1);
  ::kill(keeper, SIGKILL);
  ::waitpid(keeper, nullptr, 0);
  if (got != 0) return 3;
  // An unregistered descriptor is left to the child.
  int other[2];
  if (::pipe(other) != 0) return 11;
  if (open_in_child(other[1]) != 1) return 4;
  std::cout << "desauto lifeline writers are closed in forked children\n";
  return 0;
}
