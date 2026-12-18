/* The caller lifeline every autkit helper watches, in C and C++ alike (Leon's desauto includes it too).
 *
 * The helper runner (`run_captured_process` in bindings/_transport.py) starts each helper with the read end of a pipe
 * whose write end only the calling process holds, and names that descriptor in AUTKIT_LIFELINE_FD. The helper runs in
 * a session of its own, so a caller killed outright (SIGKILL, the OOM killer) sends it no signal, and with no timer
 * nothing else would stop it. End-of-file on the pipe is that death: the kernel closes the write end as the caller
 * dies, whatever killed it, and the watch thread then runs the helper's hook and exits at once.
 *
 * A helper takes the descriptor once, at the start of main while it has one thread, and removes the variable, so a
 * process it starts never reads a stale number naming some other descriptor of its own. A helper the runner named a
 * lifeline for never runs unwatched: when the variable does not name an open pipe, or the watch thread cannot start,
 * it says so on stderr and exits with AUTKIT_LIFELINE_FAILURE_STATUS before doing any work.
 */
#ifndef AUTKIT_CALLER_LIFELINE_HPP
#define AUTKIT_CALLER_LIFELINE_HPP

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#define AUTKIT_LIFELINE_ENV "AUTKIT_LIFELINE_FD"
/* The status a helper exits with once its caller is gone (128 + SIGKILL, as if it had been killed with it). */
#define AUTKIT_LIFELINE_EXIT_STATUS 137
/* The status a helper exits with at start when it cannot watch the lifeline the runner named. */
#define AUTKIT_LIFELINE_FAILURE_STATUS 2

#ifdef __cplusplus
extern "C" {
#endif

/* Runs on the watch thread once the caller is gone, before the helper exits; it must not throw. */
typedef void (*autkit_lifeline_hook)(void);

struct autkit_lifeline_watch_args {
  int fd;
  autkit_lifeline_hook on_caller_death;
};

static inline void *autkit_lifeline_watch(void *raw) {
  struct autkit_lifeline_watch_args args = *(struct autkit_lifeline_watch_args *)raw;
  free(raw);
  char byte = 0;
  for (;;) {
    const ssize_t got = read(args.fd, &byte, 1);
    if (got == 0 || (got < 0 && errno != EINTR)) {
      break;
    }
  }
  if (args.on_caller_death != NULL) {
    args.on_caller_death();
  }
  _exit(AUTKIT_LIFELINE_EXIT_STATUS);
  return NULL;
}

/* Watches `fd` on a detached thread: at end-of-file runs `on_caller_death` (may be NULL) and exits with
 * AUTKIT_LIFELINE_EXIT_STATUS. Returns 0, or -1 when `fd` is not an open descriptor or the thread cannot start. */
static inline int autkit_watch_caller_lifeline(int fd, autkit_lifeline_hook on_caller_death) {
  if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
    return -1;
  }
  struct autkit_lifeline_watch_args *args =
      (struct autkit_lifeline_watch_args *)malloc(sizeof(struct autkit_lifeline_watch_args));
  if (args == NULL) {
    return -1;
  }
  args->fd = fd;
  args->on_caller_death = on_caller_death;
  pthread_t thread;
  if (pthread_create(&thread, NULL, autkit_lifeline_watch, args) != 0) {
    free(args);
    return -1;
  }
  pthread_detach(thread);
  return 0;
}

/* Says on stderr that the named lifeline cannot be watched and exits with AUTKIT_LIFELINE_FAILURE_STATUS. */
static inline void autkit_lifeline_failure(const char *text, const char *reason) {
  fprintf(stderr, "autkit helper: cannot watch the caller lifeline %s=%s: %s\n", AUTKIT_LIFELINE_ENV, text, reason);
  fflush(stderr);
  _exit(AUTKIT_LIFELINE_FAILURE_STATUS);
}

/* The lifeline the runner named in AUTKIT_LIFELINE_FD, removing the variable: the descriptor, or -1 when none is
 * named. A named value that is not an open pipe exits (`autkit_lifeline_failure`). Call it at the start of main,
 * before any thread starts. */
static inline int autkit_take_inherited_lifeline(void) {
  const char *text = getenv(AUTKIT_LIFELINE_ENV);
  if (text == NULL) {
    return -1;
  }
  char *end = NULL;
  errno = 0;
  const long value = strtol(text, &end, 10);
  const int parsed = errno == 0 && end != text && *end == '\0' && value >= 0 && value <= 1048576;
  struct stat info;
  if (!parsed) {
    autkit_lifeline_failure(text, "not a descriptor number");
  }
  if (fstat((int)value, &info) != 0 || !S_ISFIFO(info.st_mode)) {
    autkit_lifeline_failure(text, "not an open pipe");
  }
  unsetenv(AUTKIT_LIFELINE_ENV);
  return (int)value;
}

/* Takes the inherited lifeline, if any, and watches it with `on_caller_death`. Returns whether a watch started; a
 * named lifeline whose watch cannot start exits (`autkit_lifeline_failure`). */
static inline int autkit_watch_inherited_lifeline(autkit_lifeline_hook on_caller_death) {
  const int fd = autkit_take_inherited_lifeline();
  if (fd < 0) {
    return 0;
  }
  if (autkit_watch_caller_lifeline(fd, on_caller_death) != 0) {
    char named[16];
    snprintf(named, sizeof(named), "%d", fd);
    autkit_lifeline_failure(named, "the watch thread cannot start");
  }
  return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* AUTKIT_CALLER_LIFELINE_HPP */
