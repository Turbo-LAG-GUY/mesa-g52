/* SPDX-License-Identifier: MIT */

#include "compiler/libcl/libcl_vk.h"
#include "lib/pan_encoder.h"
#include "poly/cl/tessellator.h"

KERNEL(8)
panlib_tess_isoline(constant struct poly_tess_params *params,
                    enum poly_tess_mode mode__2)
{
   uint patch = cl_global_id.x;
   if (patch < params->nr_patches)
      poly_tess_isoline_process(params, patch, mode__2);
}

KERNEL(8)
panlib_tess_tri(constant struct poly_tess_params *params,
                enum poly_tess_mode mode__2)
{
   uint patch = cl_global_id.x;
   if (patch < params->nr_patches)
      poly_tess_tri_process(params, patch, mode__2);
}

KERNEL(8)
panlib_tess_quad(constant struct poly_tess_params *params,
                 enum poly_tess_mode mode__2)
{
   uint patch = cl_global_id.x;
   if (patch < params->nr_patches)
      poly_tess_quad_process(params, patch, mode__2);
}

/* Count kernels write per-patch counts. Convert them in-place to inclusive
 * offsets, and reserve enough heap space for the indices and domain points.
 */
KERNEL(1)
panlib_tess_prefix_sum(global struct poly_tess_params *p,
                        uint32_t varying_stride, uint32_t layers)
{
   ulong total = 0;
   for (uint patch = 0; patch < p->nr_patches; ++patch)
      total += p->counts[patch];

   /* Every written domain point is referenced by at least one index. Allow
    * 16 extra bytes for each possible point allocation's alignment.
    */
   ulong capacity = total * (sizeof(uint32_t) + sizeof(struct poly_tess_point)) +
                    ((ulong)p->nr_patches + 1) * 16;
   capacity += (total * varying_stride + 4 * 64) * layers;
   uint available = sub_sat(p->heap->size, p->heap->bottom);
   if (!total || capacity >= available) {
      p->nr_patches = 0;
      p->out_draws[0] = 0;
      return;
   }

   uint offset = 0;
   for (uint patch = 0; patch < p->nr_patches; ++patch) {
      offset += p->counts[patch];
      p->counts[patch] = offset;
   }

   uint index_offset = poly_heap_alloc_offs(p->heap, offset * sizeof(uint32_t), 16);
   p->index_buffer = (global uint32_t *)(p->heap->base + index_offset);
   p->out_draws[0] = offset;
   p->out_draws[1] = 1;
   p->out_draws[2] = 0;
   p->out_draws[3] = 0;
   p->out_draws[4] = 0;
}

/* The packed grids are indexed by the corresponding job. Each grid contains
 * the group counts in X and Y. The last two entries both use the tess grid.
 */
KERNEL(1)
panlib_tess_setup(constant uint32_t *cmd,
                   global struct poly_tess_params *p,
                   global struct poly_vertex_params *vp, global uint32_t *grids,
                   uint64_t source_indices, uint32_t index_range,
                   uint32_t index_size, uint64_t vertex_outputs,
                   global uint32_t *first_vertex, global uint32_t *base_instance)
{
   for (uint i = 0; i < 6; ++i)
      grids[i] = 0;

   p->out_draws[0] = 0;
   p->out_draws[1] = 0;
   p->out_draws[2] = 0;
   p->out_draws[3] = 0;
   p->out_draws[4] = 0;
   p->nr_patches = 0;

   uint instances = cmd[1];
   uint patches_per_instance = cmd[0] / p->input_patch_size;
   uint vertices = patches_per_instance * p->input_patch_size;
   ulong patches = (ulong)patches_per_instance * instances;
   if (!patches || patches > UINT32_MAX / POLY_TES_PATCH_ID_STRIDE ||
       util_logbase2_ceil(vertices) + util_logbase2_ceil(instances) >= 32)
      return;

   ulong vs_bytes = (ulong)vertices * instances * poly_tcs_in_size(1, vertex_outputs);
   ulong tcs_bytes = patches * p->tcs_stride_el * sizeof(uint32_t);
   ulong bookkeeping_bytes = patches * 2 * sizeof(uint32_t);
   ulong total_bytes = vs_bytes + tcs_bytes + bookkeeping_bytes + 3 * 16;
   if (total_bytes >= sub_sat(p->heap->size, p->heap->bottom))
      return;

   vp->index_buffer = index_size ?
      poly_index_buffer(source_indices, index_range, cmd[2], index_size) : 0;
   vp->index_buffer_range_el = index_size ?
      poly_index_buffer_range_el(index_range, cmd[2]) : 0;
   vp->index_size_B = index_size;
   vp->output_buffer = (uintptr_t)poly_heap_alloc(p->heap, vs_bytes, 16);
   vp->outputs = vertex_outputs;
   poly_vertex_params_set_draw(vp, vertices, instances);
   p->patches_per_instance = patches_per_instance;
   p->nr_patches = patches;
   p->tcs_buffer = (global float *)poly_heap_alloc(p->heap, tcs_bytes, 16);
   p->coord_allocs = (global uint32_t *)poly_heap_alloc(p->heap, bookkeeping_bytes, 16);
   p->counts = p->coord_allocs + patches;
   p->patch_coord_buffer = (global struct poly_tess_point *)p->heap->base;

   if (first_vertex)
      *first_vertex = cmd[index_size ? 3 : 2];
   if (base_instance)
      *base_instance = cmd[index_size ? 4 : 3];

   grids[0] = vertices;
   grids[1] = instances;
   grids[2] = patches_per_instance;
   grids[3] = instances;
   grids[4] = (patches + 7) / 8;
   grids[5] = 1;
}

KERNEL(1)
panlib_tess_patch_compute(constant uint *grid, global uint8_t *job, uint32_t local_size)
{
   global struct mali_job_header_packed *header =
      (global struct mali_job_header_packed *)job;
   pan_unpack(header, JOB_HEADER, old_header);
   pan_pack(header, JOB_HEADER, cfg) {
      cfg = old_header;
      cfg.type = grid[0] ? MALI_JOB_TYPE_COMPUTE : MALI_JOB_TYPE_NULL;
   }
   if (grid[0]) {
      global struct mali_invocation_packed *inv =
         (global struct mali_invocation_packed *)(job + pan_section_offset(COMPUTE_JOB, INVOCATION));
      pan_pack_work_groups_compute(inv, grid[0], grid[1], 1, local_size, 1, 1,
                                   false, false);
   }
}
