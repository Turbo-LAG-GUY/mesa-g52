/*
 * Copyright 2025 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <stdatomic.h>
#include <stdint.h>
#include "compiler/libcl/libcl.h"
#include "compiler/shader_enums.h"
#include "genxml/gen_macros.h"

#pragma once

#if (PAN_ARCH == 6 || PAN_ARCH == 7)
/* Keep in sync with panvk_varying_buf_id */
enum panlib_varying_buf_id {
   PANLIB_VARY_BUF_GENERAL,
   PANLIB_VARY_BUF_POSITION,
   PANLIB_VARY_BUF_PSIZ,

   /* Keep last */
   PANLIB_VARY_BUF_MAX,
};

/* Counts and vertex numbers within one restart-delimited segment. */
static inline uint32_t
pan_adjacency_vertex_count(enum mesa_prim prim, uint32_t count)
{
   switch (prim) {
   case MESA_PRIM_LINES_ADJACENCY: return count / 4 * 2;
   case MESA_PRIM_LINE_STRIP_ADJACENCY: return count >= 4 ? count - 2 : 0;
   case MESA_PRIM_TRIANGLES_ADJACENCY: return count / 6 * 3;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: return count >= 6 ? count / 2 : 0;
   default: UNREACHABLE("expected adjacency primitive");
   }
}

static inline uint32_t
pan_adjacency_vertex(enum mesa_prim prim, uint32_t vertex)
{
   if (prim == MESA_PRIM_LINES_ADJACENCY)
      return (vertex / 2) * 4 + 1 + vertex % 2;
   if (prim == MESA_PRIM_LINE_STRIP_ADJACENCY)
      return vertex + 1;
   return vertex * 2;
}

struct libpan_draw_helper_index_min_max_result {
    uint32_t min;
    uint32_t max;
};

struct libpan_draw_helper_attrib_buf_info {
    uint32_t divisor;
    uint32_t stride;
    bool per_instance;
};

struct libpan_draw_helper_attrib_info {
    uint32_t base_offset;

    /* When the attribute is per instance, the stride otherwise 0 */
    uint32_t stride;
};
#endif
