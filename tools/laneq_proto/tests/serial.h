// Test-only forced pthread_create failure exercises the codecs' synchronous worker paths.
#include <errno.h>
#include <pthread.h>
static inline int lq_serial_create(pthread_t* th, const pthread_attr_t* attr, void* (*worker)(void*), void* arg) {
  (void)th;
  (void)attr;
  (void)worker;
  (void)arg;
  return EAGAIN;
}
#define pthread_create lq_serial_create
