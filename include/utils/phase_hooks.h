#pragma once
#if defined(PIPEANN_PHASES) && defined(FRUGALANN)
#include "utils/phases.h"
#define PHASE_T0_IF(v, cond) const uint64_t v = (cond) ? ::pipeann::phases::tsc() : 0
#define PHASE_COUNT(c, n) ::pipeann::phases::count(::pipeann::phases::c, (n))
#define PHASE_DONE() ::pipeann::phases::insert_done()
#define PHASE_STMT(...) __VA_ARGS__
#else
#define PHASE_T0_IF(v, cond)
#define PHASE_COUNT(c, n)
#define PHASE_DONE()
#define PHASE_STMT(...)
#endif
