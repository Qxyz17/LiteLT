// litelt/rng.cpp
#include "rng.h"

namespace litelt {

static Rng g_rng(1337);

Rng& global_rng() { return g_rng; }
void set_global_seed(uint32_t seed) { g_rng = Rng(seed); }

}
