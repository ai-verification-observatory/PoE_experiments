#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Serialized access to the persistent GPU probe. Index counts 32-byte blocks.
int probe_init(const char *mode, uint64_t bytes, uint64_t seed);
int probe_run(uint64_t index, uint8_t *result32);
int probe_close(void);

#ifdef __cplusplus
}
#endif
