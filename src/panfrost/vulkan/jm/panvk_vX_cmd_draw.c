/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2026 NXP
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_meta.h"
#include "panvk_priv_bo.h"
#include "panvk_shader.h"
#if PAN_ARCH == 7
#include "poly/tessellator.h"
#endif

#include "draw_helper.h"
#include "pan_desc.h"
#include "pan_earlyzs.h"
#include "pan_encoder.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_props.h"
#include "pan_shader.h"

#include "poly/geometry.h"

#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline_layout.h"

struct panvk_draw_data {
   struct panvk_draw_info info;
   unsigned vertex_range;
   unsigned padded_vertex_count;
   struct mali_invocation_packed invocation;
   struct {
      uint64_t varyings;
      uint64_t attributes;
      uint64_t attribute_bufs;
   } vs;
   struct {
      uint64_t rsd;
      uint64_t varyings;
   } fs;
#if PAN_ARCH == 7
   uint16_t tess_dep;
#endif
   uint64_t varying_bufs;
   uint64_t position;
   union {
      uint64_t psiz;
      float line_width;
   };
   uint64_t tls;
   uint64_t fb;
   const struct pan_tiler_context *tiler_ctx;
   uint64_t viewport;
   struct {
      struct pan_ptr vertex_copy_desc;
      struct pan_ptr geom_copy_desc;
      struct pan_ptr frag_copy_desc;
      union {
         struct {
            struct pan_ptr vertex;
            struct pan_ptr tiler;
         };
         struct pan_ptr idvs;
      };
   } jobs;
   struct {
      uint64_t attribs;
      uint64_t attrib_bufs;
   } indirect_info;
   struct {
      bool active;
      bool indirect;
      struct panlib_gs_setup_indirect_args setup;
      struct panlib_gs_unroll_indirect_args unroll;
      struct pan_ptr bounds;
      struct panlib_gs_unroll_restart_args restart;
      struct pan_ptr vertex_params;
      struct pan_ptr geometry_params;
   } gs;

   /* Input draw parameters; indirect GS jobs start with placeholder counts. */
   struct {
      uint32_t vertex_count;   /* vertexCount, or indexCount */
      uint32_t instance_count;
      int32_t first_vertex;    /* firstVertex, or vertexOffset */
      uint32_t base_instance;
      uint32_t first_index;
   } sw;
};

static bool
is_indirect_draw(const struct panvk_draw_data *draw)
{
   return draw->info.indirect.buffer_dev_addr != 0;
}

static bool
has_depth_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_DEPTH_BIT) != 0;
}

static bool
has_stencil_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_STENCIL_BIT) != 0;
}

static bool
writes_depth(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_depth_att(cmdbuf) && ds->depth.test_enable &&
          ds->depth.write_enable && ds->depth.compare_op != VK_COMPARE_OP_NEVER;
}

static bool
writes_stencil(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_stencil_att(cmdbuf) && ds->stencil.test_enable &&
          ((ds->stencil.front.write_mask &&
            (ds->stencil.front.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.depth_fail != VK_STENCIL_OP_KEEP)) ||
           (ds->stencil.back.write_mask &&
            (ds->stencil.back.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.depth_fail != VK_STENCIL_OP_KEEP)));
}

static bool
ds_test_always_passes(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   if (!has_depth_att(cmdbuf))
      return true;

   if (ds->depth.test_enable && ds->depth.compare_op != VK_COMPARE_OP_ALWAYS)
      return false;

   if (ds->stencil.test_enable &&
       (ds->stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
        ds->stencil.back.op.compare != VK_COMPARE_OP_ALWAYS))
      return false;

   return true;
}

static enum mesa_prim
panvk_draw_raster_prim(const struct panvk_cmd_buffer *cmdbuf,
                       const struct panvk_draw_data *draw)
{
#if PAN_ARCH == 7
   if (cmdbuf->state.gfx.tes && !cmdbuf->state.gfx.gs.shader)
      return draw->info.prim;
#endif
   return panvk_get_raster_prim(cmdbuf);
}

static inline enum mali_func
translate_compare_func(VkCompareOp comp)
{
   STATIC_ASSERT(VK_COMPARE_OP_NEVER == (VkCompareOp)MALI_FUNC_NEVER);
   STATIC_ASSERT(VK_COMPARE_OP_LESS == (VkCompareOp)MALI_FUNC_LESS);
   STATIC_ASSERT(VK_COMPARE_OP_EQUAL == (VkCompareOp)MALI_FUNC_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_LESS_OR_EQUAL == (VkCompareOp)MALI_FUNC_LEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER == (VkCompareOp)MALI_FUNC_GREATER);
   STATIC_ASSERT(VK_COMPARE_OP_NOT_EQUAL == (VkCompareOp)MALI_FUNC_NOT_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER_OR_EQUAL ==
                 (VkCompareOp)MALI_FUNC_GEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_ALWAYS == (VkCompareOp)MALI_FUNC_ALWAYS);

   return (enum mali_func)comp;
}

static enum mali_stencil_op
translate_stencil_op(VkStencilOp in)
{
   switch (in) {
   case VK_STENCIL_OP_KEEP:
      return MALI_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO:
      return MALI_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE:
      return MALI_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_INCR_SAT;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_DECR_SAT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return MALI_STENCIL_OP_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return MALI_STENCIL_OP_DECR_WRAP;
   case VK_STENCIL_OP_INVERT:
      return MALI_STENCIL_OP_INVERT;
   default:
      UNREACHABLE("Invalid stencil op");
   }
}

static VkResult
panvk_draw_prepare_fs_rsd(struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_draw_data *draw)
{
   bool dirty = dyn_gfx_state_dirty(cmdbuf, RS_RASTERIZER_DISCARD_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_FACTORS) ||
                dyn_gfx_state_dirty(cmdbuf, RS_LINE_MODE) ||
                /* line mode needs primitive topology */
                dyn_gfx_state_dirty(cmdbuf, IA_PRIMITIVE_TOPOLOGY) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP) ||
                dyn_gfx_state_dirty(cmdbuf, CB_ATTACHMENT_COUNT) ||
                dyn_gfx_state_dirty(cmdbuf, CB_COLOR_WRITE_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_EQUATIONS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_WRITE_MASKS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_CONSTANTS) ||
                dyn_gfx_state_dirty(cmdbuf, COLOR_ATTACHMENT_MAP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_WRITE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_COMPARE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_WRITE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_REFERENCE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_RASTERIZATION_SAMPLES) ||
                dyn_gfx_state_dirty(cmdbuf, MS_SAMPLE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_COVERAGE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_ONE_ENABLE) ||
                gfx_state_dirty(cmdbuf, GS) ||
                gfx_state_dirty(cmdbuf, FS) || gfx_state_dirty(cmdbuf, OQ) ||
                gfx_state_dirty(cmdbuf, RENDER_STATE);

   if (!dirty) {
      draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
      return VK_SUCCESS;
   }

   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   const struct vk_depth_stencil_state *ds = &dyns->ds;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct pan_shader_info *fs_info = fs ? &fs->info : NULL;
   uint32_t bd_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   bool test_s = has_stencil_att(cmdbuf) && ds->stencil.test_enable;
   bool test_z = has_depth_att(cmdbuf) && ds->depth.test_enable;
   bool writes_z = writes_depth(cmdbuf);
   bool writes_s = writes_stencil(cmdbuf);

   bool msaa = dyns->ms.rasterization_samples > 1;
   enum mesa_prim raster_prim = panvk_draw_raster_prim(cmdbuf, draw);
   if (u_reduced_prim(raster_prim) == MESA_PRIM_LINES &&
       rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) {
      /* we need to disable MSAA when rendering bresenham lines.
       *
       * From the Vulkan spec:
       *   "When Bresenham lines are being rasterized, sample locations may
       *    all be treated as being at the pixel center (this may affect
       *    attribute and depth interpolation).""
       */
      msaa = false;
   }

   struct pan_ptr ptr = panvk_cmd_alloc_desc_aggregate(
      cmdbuf, PAN_DESC(RENDERER_STATE), PAN_DESC_ARRAY(bd_count, BLEND));
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_renderer_state_packed *rsd = ptr.cpu;
   struct mali_blend_packed *bds = ptr.cpu + pan_size(RENDERER_STATE);
   struct panvk_blend_info *binfo = &cmdbuf->state.gfx.cb.info;

   uint64_t fs_code = panvk_shader_variant_get_dev_addr(fs);

   if (fs_info != NULL) {
      panvk_per_arch(blend_emit_descs)(cmdbuf, bds);
   } else {
      for (unsigned i = 0; i < bd_count; i++) {
         pan_pack(&bds[i], BLEND, cfg) {
            cfg.enable = false;
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
         }
      }
   }

   pan_pack(rsd, RENDERER_STATE, cfg) {
      bool alpha_to_coverage = dyns->ms.alpha_to_coverage_enable;

      if (fs) {
         pan_shader_prepare_rsd(fs_info, fs_code, &cfg);

         uint8_t rt_mask = cmdbuf->state.gfx.render.bound_attachments &
                           MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
         uint8_t rt_written = color_attachment_written_mask(
            fs, &cmdbuf->vk.dynamic_graphics_state.cal);
         uint8_t rt_read = color_attachment_read_mask(fs, &dyns->ial, rt_mask);
         enum pan_earlyzs_zs_tilebuf_read zs_read =
            (z_attachment_read(fs, &dyns->ial) ||
             s_attachment_read(fs, &dyns->ial))
               ? PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT
               : PAN_EARLYZS_ZS_TILEBUF_NOT_READ;

         cfg.properties.allow_forward_pixel_to_kill =
            fs_info->fs.can_fpk && !(rt_mask & ~rt_written) &&
            !(rt_read & rt_written) && !alpha_to_coverage &&
            !binfo->any_dest_read;

         bool writes_zs = writes_z || writes_s;
         bool zs_always_passes = ds_test_always_passes(cmdbuf);
         bool oq = cmdbuf->state.gfx.occlusion_query.mode !=
                   MALI_OCCLUSION_MODE_DISABLED;

         struct pan_earlyzs_state earlyzs =
            pan_earlyzs_get(fs->fs.earlyzs_lut, writes_zs || oq,
                            alpha_to_coverage, zs_always_passes, zs_read);

         /* early ZS check for FPK is performed by HW on v7+ */
         cfg.properties.allow_forward_pixel_to_be_killed =
            !fs->info.writes_global &&
            ((PAN_ARCH > 6) || earlyzs.kill != MALI_PIXEL_KILL_FORCE_LATE);

         cfg.properties.pixel_kill_operation = earlyzs.kill;
         cfg.properties.zs_update_operation = earlyzs.update;
         cfg.multisample_misc.evaluate_per_sample =
            (fs->info.fs.sample_shading && dyns->ms.rasterization_samples > 1);
      } else {
         cfg.properties.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
         cfg.properties.allow_forward_pixel_to_kill = true;
         cfg.properties.allow_forward_pixel_to_be_killed = true;
         cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
      }

      cfg.multisample_misc.multisample_enable = msaa;
      cfg.multisample_misc.sample_mask = dyns->ms.sample_mask;

      cfg.multisample_misc.depth_function =
         test_z ? translate_compare_func(ds->depth.compare_op)
                : MALI_FUNC_ALWAYS;

      cfg.multisample_misc.depth_write_mask = writes_z;
      cfg.multisample_misc.fixed_function_near_discard =
      cfg.multisample_misc.fixed_function_far_discard =
         vk_rasterization_state_depth_clip_enable(rs);
      cfg.multisample_misc.fixed_function_depth_range_fixed =
         !rs->depth_clamp_enable;
      cfg.multisample_misc.shader_depth_range_fixed = true;

      cfg.stencil_mask_misc.stencil_enable = test_s;
      cfg.stencil_mask_misc.alpha_to_coverage = alpha_to_coverage;
      cfg.stencil_mask_misc.alpha_test_compare_function = MALI_FUNC_ALWAYS;
      cfg.stencil_mask_misc.front_facing_depth_bias = rs->depth_bias.enable;
      cfg.stencil_mask_misc.back_facing_depth_bias = rs->depth_bias.enable;

      if (rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM)
         cfg.stencil_mask_misc.aligned_line_ends = true;

      cfg.depth_units = rs->depth_bias.constant_factor;
      cfg.depth_factor = rs->depth_bias.slope_factor;
      cfg.depth_bias_clamp = rs->depth_bias.clamp;

      cfg.stencil_front.mask = ds->stencil.front.compare_mask;
      cfg.stencil_back.mask = ds->stencil.back.compare_mask;

      cfg.stencil_mask_misc.stencil_mask_front = ds->stencil.front.write_mask;
      cfg.stencil_mask_misc.stencil_mask_back = ds->stencil.back.write_mask;

      cfg.stencil_front.reference_value = ds->stencil.front.reference;
      cfg.stencil_back.reference_value = ds->stencil.back.reference;

      if (test_s) {
         cfg.stencil_front.compare_function =
            translate_compare_func(ds->stencil.front.op.compare);
         cfg.stencil_front.stencil_fail =
            translate_stencil_op(ds->stencil.front.op.fail);
         cfg.stencil_front.depth_fail =
            translate_stencil_op(ds->stencil.front.op.depth_fail);
         cfg.stencil_front.depth_pass =
            translate_stencil_op(ds->stencil.front.op.pass);
         cfg.stencil_back.compare_function =
            translate_compare_func(ds->stencil.back.op.compare);
         cfg.stencil_back.stencil_fail =
            translate_stencil_op(ds->stencil.back.op.fail);
         cfg.stencil_back.depth_fail =
            translate_stencil_op(ds->stencil.back.op.depth_fail);
         cfg.stencil_back.depth_pass =
            translate_stencil_op(ds->stencil.back.op.pass);
      }
   }

   cmdbuf->state.gfx.fs.rsd = ptr.gpu;
   draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_tiler_context(struct panvk_cmd_buffer *cmdbuf,
                                 struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   VkResult result =
      panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, draw->info.layer_id);
   if (result != VK_SUCCESS)
      return result;

   draw->tiler_ctx = &batch->tiler.ctx;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_varyings(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   const struct panvk_shader_link *link = &cmdbuf->state.gfx.link;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, PANVK_VARY_BUF_MAX + 1, ATTRIBUTE_BUFFER);
   if (!bufs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_attribute_buffer_packed *buf_descs = bufs.cpu;
   enum mesa_prim raster_prim = panvk_draw_raster_prim(cmdbuf, draw);
   bool writes_point_size =
      vs->info.vs.writes_point_size &&
      raster_prim == MESA_PRIM_POINTS;
   uint64_t psiz_buf = 0;

   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++) {
      uint32_t buf_size;
      uint64_t buf_addr;
      if (is_indirect_draw(draw)) {
         buf_addr = dev->poly_heap.buffer->addr.dev;
         buf_size = 0;
      } else {
         buf_size = draw->padded_vertex_count * draw->info.instance.count *
                    link->buf_strides[i];
         buf_addr =
            buf_size
               ? panvk_cmd_alloc_dev_mem(cmdbuf, varying, buf_size, 64).gpu
               : 0;

         if (buf_size && !buf_addr)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      pan_pack(&buf_descs[i], ATTRIBUTE_BUFFER, cfg) {
         cfg.stride = link->buf_strides[i];
         cfg.size = buf_size;
         cfg.pointer = buf_addr;
      }

      if (i == PANVK_VARY_BUF_POSITION)
         draw->position = buf_addr;

      if (i == PANVK_VARY_BUF_PSIZ)
         psiz_buf = buf_addr;
   }

   /* We need an empty entry to stop prefetching on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * PANVK_VARY_BUF_MAX), 0,
          pan_size(ATTRIBUTE_BUFFER));

   if (writes_point_size)
      draw->psiz = psiz_buf;
   else if (u_reduced_prim(raster_prim) == MESA_PRIM_LINES)
      draw->line_width = cmdbuf->vk.dynamic_graphics_state.rs.line.width;
   else
      draw->line_width = 1.0f;

   draw->varying_bufs = bufs.gpu;
   draw->vs.varyings = panvk_priv_mem_dev_addr(link->vs.attribs);
   draw->fs.varyings = panvk_priv_mem_dev_addr(link->fs.attribs);
   return VK_SUCCESS;
}

static void
panvk_draw_emit_attrib_buf(
   const struct panvk_draw_data *draw,
   const struct vk_vertex_binding_state *buf_info, uint32_t stride,
   const struct panvk_attrib_buf *buf,
   struct mali_attribute_buffer_packed *desc,
   struct libpan_draw_helper_attrib_buf_info *helper_buf_info)
{
   uint64_t addr = buf->address & ~63ULL;
   unsigned size = buf->size + (buf->address & 63);
   unsigned divisor = draw->padded_vertex_count * buf_info->divisor;
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   struct mali_attribute_buffer_packed *buf_ext = &desc[1];

   /* In case of indirect draw, the descriptor will be patched at runtime */
   if (helper_buf_info != NULL) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.pointer = addr;
         cfg.size = size;
      }

      helper_buf_info->divisor = buf_info->divisor;
      helper_buf_info->stride = stride;
      helper_buf_info->per_instance = per_instance;
   } else if (draw->info.instance.count <= 1) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = per_instance ? 0 : stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!per_instance) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
         cfg.divisor = draw->padded_vertex_count;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!divisor) {
      /* instance_divisor == 0 means all instances share the same value.
       * Make it a 1D array with a zero stride.
       */
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = 0;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (util_is_power_of_two_or_zero(divisor)) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = __builtin_ctz(divisor);
      }
   } else {
      unsigned divisor_r = 0, divisor_e = 0;
      unsigned divisor_d =
         pan_compute_npot_divisor(divisor, &divisor_r, &divisor_e);
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = divisor_r;
         cfg.divisor_e = divisor_e;
      }

      pan_cast_and_pack(buf_ext, ATTRIBUTE_BUFFER_CONTINUATION_NPOT, cfg) {
         cfg.divisor_numerator = divisor_d;
         cfg.divisor = buf_info->divisor;
      }

      buf_ext = NULL;
   }

   /* If the buffer extension wasn't used, memset(0) */
   if (buf_ext)
      memset(buf_ext, 0, pan_size(ATTRIBUTE_BUFFER));
}

static void
panvk_draw_emit_attrib(const struct panvk_draw_data *draw,
                       const struct vk_vertex_attribute_state *attrib_info,
                       const struct vk_vertex_binding_state *buf_info,
                       const struct panvk_attrib_buf *buf,
                       struct mali_attribute_packed *desc,
                       struct libpan_draw_helper_attrib_info *helper_attrib_info)
{
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   enum pipe_format f = vk_format_to_pipe_format(attrib_info->format);
   unsigned buf_idx = attrib_info->binding;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.buffer_index = buf_idx * 2;
      cfg.offset_enable = true;
      cfg.format = GENX(pan_format_from_pipe_format)(f)->hw;

      uint32_t offset = attrib_info->offset + (buf->address & 63);

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (helper_attrib_info != NULL) {
         helper_attrib_info->base_offset = offset;
         helper_attrib_info->stride = per_instance ? buf_info->stride : 0;
      } else {
         cfg.offset = offset;
         if (per_instance)
            cfg.offset += draw->info.instance.base * buf_info->stride;
      }
   }
}

/* Don't re-use vertex attributes, always re-emit them.  Descriptors depend on
 * per-draw parameters (e.g. vertex_count, instancing), which are likely to
 * change every draw, so don't bother trying to save an attribute[_buffer]
 * re-emission.
 */
static VkResult
panvk_draw_prepare_vs_attribs(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct panvk_shader_variant *vs_variant =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   unsigned num_imgs = vs->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG];
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   unsigned num_vs_attribs = vs->vk.stage == MESA_SHADER_TESS_EVAL ? 0 :
      num_imgs ? MAX_VS_ATTRIBS :
      MAX2(util_last_bit(vi->attributes_valid), vs_variant->info.attribute_count);
   unsigned attrib_count = num_vs_attribs + num_imgs;

   unsigned attrib_buf_count = (num_vbs + num_imgs) * 2;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, attrib_buf_count + 1, ATTRIBUTE_BUFFER);
   struct mali_attribute_buffer_packed *attrib_buf_descs = bufs.cpu;
   struct pan_ptr attribs =
      panvk_cmd_alloc_desc_array(cmdbuf, attrib_count, ATTRIBUTE);
   struct mali_attribute_packed *attrib_descs = attribs.cpu;

   if (!bufs.gpu || (attrib_count && !attribs.gpu))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct libpan_draw_helper_attrib_buf_info *bufs_infos = NULL;
   struct libpan_draw_helper_attrib_info *attribs_infos = NULL;

   if (is_indirect_draw(draw)) {
      struct pan_ptr bufs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vbs * sizeof(struct libpan_draw_helper_attrib_buf_info), 8);
      struct pan_ptr attribs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vs_attribs * sizeof(struct libpan_draw_helper_attrib_info), 8);

      if ((num_vbs && !bufs_infos_storage.gpu) ||
          (num_vs_attribs && !attribs_infos_storage.gpu))
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos = bufs_infos_storage.gpu;
      cmdbuf->state.gfx.vs.indirect_attribs_infos = attribs_infos_storage.gpu;
      bufs_infos = bufs_infos_storage.cpu;
      attribs_infos = attribs_infos_storage.cpu;
   }

   for (unsigned i = 0; i < num_vbs; i++) {
      if (vi->bindings_valid & BITFIELD_BIT(i)) {
         struct libpan_draw_helper_attrib_buf_info *helper_buf_info =
            bufs_infos ? &bufs_infos[i] : NULL;
         panvk_draw_emit_attrib_buf(draw, &vi->bindings[i],
                                    dyns->vi_binding_strides[i],
                                    &cmdbuf->state.gfx.vb.bufs[i],
                                    &attrib_buf_descs[i * 2], helper_buf_info);
      } else {
         memset(&attrib_buf_descs[i * 2], 0, sizeof(*attrib_buf_descs) * 2);
      }
   }

   for (unsigned i = 0; i < num_vs_attribs; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         unsigned buf_idx = vi->attributes[i].binding;
         struct libpan_draw_helper_attrib_info *helper_attrib_info =
            attribs_infos ? &attribs_infos[i] : NULL;
         panvk_draw_emit_attrib(draw, &vi->attributes[i],
                                &vi->bindings[buf_idx],
                                &cmdbuf->state.gfx.vb.bufs[buf_idx],
                                &attrib_descs[i], helper_attrib_info);
      } else {
         /* Unbound attributes read the zero default */
         pan_pack(&attrib_descs[i], ATTRIBUTE, cfg)
            cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
      }
   }

   /* A NULL entry is needed to stop prefecting on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * attrib_buf_count), 0,
          pan_size(ATTRIBUTE_BUFFER));

   cmdbuf->state.gfx.vs.attrib_bufs = bufs.gpu;
   cmdbuf->state.gfx.vs.attribs = attribs.gpu;

   if (num_imgs) {
      cmdbuf->state.gfx.vs.desc.img_attrib_table =
         attribs.gpu + (num_vs_attribs * pan_size(ATTRIBUTE));
      cmdbuf->state.gfx.vs.desc.tables[PANVK_BIFROST_DESC_TABLE_IMG] =
         bufs.gpu + (num_vbs * pan_size(ATTRIBUTE_BUFFER) * 2);
   }

   return VK_SUCCESS;
}

static void
panvk_draw_prepare_attributes(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   panvk_draw_prepare_vs_attribs(cmdbuf, draw);
   draw->vs.attributes = cmdbuf->state.gfx.vs.attribs;
   draw->vs.attribute_bufs = cmdbuf->state.gfx.vs.attrib_bufs;
   draw->indirect_info.attribs = cmdbuf->state.gfx.vs.indirect_attribs_infos;
   draw->indirect_info.attrib_bufs =
      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos;
}

static VkResult
panvk_draw_prepare_sw_attribs(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw,
                              const struct panvk_shader_variant *sw,
                              uint64_t *attrib_bufs_gpu,
                              uint64_t *attribs_gpu,
                              uint64_t *rates_gpu)
{
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   unsigned num_imgs = gfx->vs.shader->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG];
   unsigned attrib_buf_count = 2 * (num_vbs + num_imgs) + 1;
   unsigned num_vs_attribs = num_imgs ? MAX_VS_ATTRIBS :
      MAX2(util_last_bit(vi->attributes_valid), sw->info.attribute_count);
   unsigned attrib_count = num_vs_attribs + num_imgs;

   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, attrib_buf_count, ATTRIBUTE_BUFFER);
   struct pan_ptr attribs =
      panvk_cmd_alloc_desc_array(cmdbuf, attrib_count, ATTRIBUTE);
   struct pan_ptr rates = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panvk_sw_vs_attrib_rates), 4);

   if (!bufs.gpu || (attrib_count && !attribs.gpu) || !rates.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   memset(rates.cpu, 0, sizeof(struct panvk_sw_vs_attrib_rates));

   struct mali_attribute_buffer_packed *attrib_buf_descs = bufs.cpu;
   for (unsigned i = 0; i < num_vbs; i++) {
      struct mali_attribute_buffer_packed *desc = &attrib_buf_descs[i * 2];

      if (vi->bindings_valid & BITFIELD_BIT(i)) {
         const struct panvk_attrib_buf *buf = &cmdbuf->state.gfx.vb.bufs[i];
         uint64_t addr = buf->address & ~63ULL;
         unsigned size = buf->size + (buf->address & 63);

         pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
            cfg.type = MALI_ATTRIBUTE_TYPE_1D;
            cfg.stride = dyns->vi_binding_strides[i];
            cfg.pointer = addr;
            cfg.size = size;
         }

         memset(&desc[1], 0, pan_size(ATTRIBUTE_BUFFER));
      } else {
         memset(desc, 0, pan_size(ATTRIBUTE_BUFFER) * 2);
      }
   }

   memset(&attrib_buf_descs[attrib_buf_count - 1], 0,
          pan_size(ATTRIBUTE_BUFFER));

   struct mali_attribute_packed *attrib_descs = attribs.cpu;
   struct panvk_sw_vs_attrib_rates *rate_table = rates.cpu;
   for (unsigned i = 0; i < num_vs_attribs; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         const struct vk_vertex_attribute_state *attrib_info =
            &vi->attributes[i];
         unsigned binding_idx = attrib_info->binding;
         const struct vk_vertex_binding_state *binding =
            &vi->bindings[binding_idx];
         const struct panvk_attrib_buf *buf =
            &cmdbuf->state.gfx.vb.bufs[binding_idx];
         bool per_instance =
            binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
         enum pipe_format format =
            vk_format_to_pipe_format(attrib_info->format);
         uint32_t offset = attrib_info->offset + (buf->address & 63);

         if (per_instance) {
            rate_table->per_instance |= BITFIELD_BIT(i);
            rate_table->divisor[i] = binding->divisor;
         }

         pan_pack(&attrib_descs[i], ATTRIBUTE, cfg) {
            cfg.buffer_index = binding_idx * 2;
            cfg.offset_enable = true;
            cfg.format = GENX(pan_format_from_pipe_format)(format)->hw;
            cfg.offset = offset;
         }
      } else {
         pan_pack(&attrib_descs[i], ATTRIBUTE, cfg)
            cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
      }
   }

   if (num_imgs) {
      gfx->vs.desc.img_attrib_table =
         attribs.gpu + num_vs_attribs * pan_size(ATTRIBUTE);
      gfx->vs.desc.tables[PANVK_BIFROST_DESC_TABLE_IMG] =
         bufs.gpu + num_vbs * 2 * pan_size(ATTRIBUTE_BUFFER);
   }

   *attrib_bufs_gpu = bufs.gpu;
   *attribs_gpu = attribs.gpu;
   *rates_gpu = rates.gpu;

   return VK_SUCCESS;
}

static void
panvk_emit_viewport(struct panvk_cmd_buffer *cmdbuf,
                    struct mali_viewport_packed *vpd)
{
   const struct vk_viewport_state *vp = &cmdbuf->vk.dynamic_graphics_state.vp;

   if (vp->viewport_count < 1)
      return;

   const VkViewport *viewport = &vp->viewports[0];
   const VkRect2D *scissor = &vp->scissors[0];
   float minz, maxz;
   panvk_depth_range(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state.vp,
                     &minz, &maxz);

   /* The spec says "width must be greater than 0.0" */
   assert(viewport->width >= 0);
   int minx = (int)viewport->x;
   int maxx = (int)(viewport->x + viewport->width);

   /* Viewport height can be negative */
   int miny = MIN2((int)viewport->y, (int)(viewport->y + viewport->height));
   int maxy = MAX2((int)viewport->y, (int)(viewport->y + viewport->height));

   assert(scissor->offset.x >= 0 && scissor->offset.y >= 0);
   minx = MAX2(scissor->offset.x, minx);
   miny = MAX2(scissor->offset.y, miny);
   maxx = MIN2(scissor->offset.x + scissor->extent.width, maxx);
   maxy = MIN2(scissor->offset.y + scissor->extent.height, maxy);

   /* Make sure we don't end up with a max < min when width/height is 0 */
   maxx = maxx > minx ? maxx - 1 : maxx;
   maxy = maxy > miny ? maxy - 1 : maxy;

   /* Clamp viewport scissor to valid range */
   minx = CLAMP(minx, 0, UINT16_MAX);
   maxx = CLAMP(maxx, 0, UINT16_MAX);
   miny = CLAMP(miny, 0, UINT16_MAX);
   maxy = CLAMP(maxy, 0, UINT16_MAX);

   pan_pack(vpd, VIEWPORT, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;
      cfg.minimum_z = minz;
      cfg.maximum_z = maxz;
   }
}

static VkResult
panvk_draw_prepare_viewport(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   /* When rasterizerDiscardEnable is active, it is allowed to have viewport and
    * scissor disabled.
    * As a result, we define an empty one.
    */
   if (!cmdbuf->state.gfx.vpd || dyn_gfx_state_dirty(cmdbuf, VP_VIEWPORTS) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_SCISSORS) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLAMP_RANGE)) {
      struct pan_ptr vp = panvk_cmd_alloc_desc(cmdbuf, VIEWPORT);
      if (!vp.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      panvk_emit_viewport(cmdbuf, vp.cpu);
      cmdbuf->state.gfx.vpd = vp.gpu;
   }

   draw->viewport = cmdbuf->state.gfx.vpd;
   return VK_SUCCESS;
}

static void
panvk_emit_vertex_dcd(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_draw_data *draw,
                      struct mali_draw_packed *dcd)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   const struct panvk_shader_desc_state *desc_state =
      cmdbuf->state.gfx.gs.shader ? &cmdbuf->state.gfx.gs.desc
                                  : &cmdbuf->state.gfx.vs.desc;

   pan_pack(dcd, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(vs->rsd);
      cfg.attributes = draw->gs.active ? desc_state->img_attrib_table
                                       : draw->vs.attributes;
      cfg.attribute_buffers = draw->gs.active
         ? desc_state->tables[PANVK_BIFROST_DESC_TABLE_IMG]
         : draw->vs.attribute_bufs;
      cfg.varyings = draw->vs.varyings;
      cfg.varying_buffers = draw->varying_bufs;
      cfg.thread_storage = draw->tls;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
      }

      cfg.uniform_buffers = desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.vs.push_uniforms;
      cfg.textures = desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }
}

static VkResult
panvk_draw_prepare_vertex_job(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.vertex = ptr;

   memcpy(pan_section_ptr(ptr.cpu, COMPUTE_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   pan_section_pack(ptr.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 5;
   }

   panvk_emit_vertex_dcd(cmdbuf, draw,
                         pan_section_ptr(ptr.cpu, COMPUTE_JOB, DRAW));
   return VK_SUCCESS;
}

static enum mali_draw_mode
translate_prim(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MALI_DRAW_MODE_POINTS;
   case MESA_PRIM_LINES:
      return MALI_DRAW_MODE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return MALI_DRAW_MODE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MALI_DRAW_MODE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MALI_DRAW_MODE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return MALI_DRAW_MODE_TRIANGLE_FAN;
#if PAN_ARCH >= 9
   case MESA_PRIM_LINES_ADJACENCY:
      return MALI_DRAW_MODE_LINES_ADJACENCY;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_LINE_STRIP_ADJACENCY;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLES_ADJACENCY;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLE_STRIP_ADJACENCY;
#endif
   default:
      UNREACHABLE("Invalid primitive type");
   }
}

static void
panvk_emit_tiler_primitive(struct panvk_cmd_buffer *cmdbuf,
                           const struct panvk_draw_data *draw,
                           struct mali_primitive_packed *prim)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   bool writes_point_size =
      vs->info.vs.writes_point_size &&
      panvk_draw_raster_prim(cmdbuf, draw) == MESA_PRIM_POINTS;
   bool secondary_shader = vs->info.vs.secondary_enable && fs != NULL;
   bool fs_reads_primitive_id = fs ? fs->info.fs.reads_primitive_id : false;

   pan_pack(prim, PRIMITIVE, cfg) {
      cfg.draw_mode = translate_prim(draw->info.prim);
      if (writes_point_size)
         cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;
      cfg.primitive_index_enable = fs_reads_primitive_id;
      cfg.primitive_index_writeback = fs_reads_primitive_id;

      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO;

      if (draw->info.index.restart_enable)
         cfg.primitive_restart = MALI_PRIMITIVE_RESTART_IMPLICIT;
      cfg.job_task_split = 6;

      if (draw->info.index.index_size) {
         switch (draw->info.index.index_size) {
         case 4:
            cfg.index_type = MALI_INDEX_TYPE_UINT32;
            break;
         case 2:
            cfg.index_type = MALI_INDEX_TYPE_UINT16;
            break;
         case 1:
            cfg.index_type = MALI_INDEX_TYPE_UINT8;
            break;
         default:
            UNREACHABLE("Invalid index size");
         }
      }

      /* In case of indirect draw, the descriptor will be patched at runtime */
      cfg.index_count = is_indirect_draw(draw) ? 1 : draw->info.vertex.count;
      if (!is_indirect_draw(draw))
         cfg.indices = draw->info.index.buffer_dev_addr;

      cfg.low_depth_cull = cfg.high_depth_cull =
         vk_rasterization_state_depth_clip_enable(rs);

      cfg.secondary_shader = secondary_shader;
   }
}

static void
panvk_emit_tiler_primitive_size(struct panvk_cmd_buffer *cmdbuf,
                                const struct panvk_draw_data *draw,
                                struct mali_primitive_size_packed *primsz)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   const bool writes_point_size =
      vs->info.vs.writes_point_size && draw->info.prim == MESA_PRIM_POINTS;

   pan_pack(primsz, PRIMITIVE_SIZE, cfg) {
      if (writes_point_size) {
         cfg.size_array = draw->psiz;
      } else {
         cfg.fixed_sized = draw->line_width;
      }
   }
}

static void
panvk_emit_tiler_dcd(struct panvk_cmd_buffer *cmdbuf,
                     const struct panvk_draw_data *draw,
                     struct mali_draw_packed *dcd)
{
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;

   enum mesa_prim reduced_prim = u_reduced_prim(draw->info.prim);
   const bool non_polygon = reduced_prim != MESA_PRIM_TRIANGLES;

   pan_pack(dcd, DRAW, cfg) {
      cfg.front_face_ccw = rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      cfg.cull_front_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      cfg.cull_back_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;

      cfg.position = draw->position;
      cfg.state = draw->fs.rsd;
      cfg.attributes = fs_desc_state->img_attrib_table;
      cfg.attribute_buffers =
         fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_IMG];
      cfg.viewport = draw->viewport;
      cfg.varyings = draw->fs.varyings;
      cfg.varying_buffers = cfg.varyings ? draw->varying_bufs : 0;
      cfg.thread_storage = draw->tls;

      /* For all primitives but lines DRAW.flat_shading_vertex must
       * be set to 0 and the provoking vertex is selected with the
       * PRIMITIVE.first_provoking_vertex field.
       */
      if (reduced_prim == MESA_PRIM_LINES)
         cfg.flat_shading_vertex = true;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
         uint32_t primitives_per_instance =
            DIV_ROUND_UP(draw->padded_vertex_count,
                         mesa_vertices_per_prim(draw->info.prim));
         /* instance_primitive_size has the same restrictions as
          * padded_vertex_count, so we can use pan_padded_vertex_count here. */
         cfg.instance_primitive_size =
            pan_padded_vertex_count(primitives_per_instance);
      }

      cfg.uniform_buffers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.fs.push_uniforms;
      cfg.textures = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];

      cfg.occlusion_query = cmdbuf->state.gfx.occlusion_query.mode;
      cfg.occlusion = cmdbuf->state.gfx.occlusion_query.ptr;
#if PAN_ARCH == 9
      cfg.scissor_to_bounding_box = true;
#endif
   }
}

static void
set_provoking_vertex_mode(struct panvk_cmd_buffer *cmdbuf,
                          enum u_tristate first_provoking_vertex)
{
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;

   if (first_provoking_vertex != U_TRISTATE_UNSET) {
      /* If this is not the first draw, first_provoking_vertex should match
       * the one from the previous draws. Unfortunately, we can't check it
       * when the render pass is inherited. */
      assert(state->render.first_provoking_vertex == U_TRISTATE_UNSET ||
             state->render.first_provoking_vertex == first_provoking_vertex);
      state->render.first_provoking_vertex = first_provoking_vertex;
   }

   /* Once we emit the first FBDs/TDs, we need to commit to a state. If we
    * choose the wrong one, we will fail the assert when the next application
    * draw happens (with a different state). Use PROVOKING_VERTEX_MODE_FIRST
    * because it's the vulkan default, and so likely to be right more often.
    *
    * TODO: handle this case better */
   if (state->render.first_provoking_vertex == U_TRISTATE_UNSET)
      state->render.first_provoking_vertex = U_TRISTATE_YES;
}

static VkResult
panvk_draw_prepare_tiler_job(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, TILER_JOB);
   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.tiler = ptr;

   memcpy(pan_section_ptr(ptr.cpu, TILER_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   panvk_emit_tiler_primitive(cmdbuf, draw,
                              pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE_SIZE));

   panvk_emit_tiler_dcd(cmdbuf, draw,
                        pan_section_ptr(ptr.cpu, TILER_JOB, DRAW));

   pan_section_pack(ptr.cpu, TILER_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, TILER_JOB, PADDING, padding)
      ;

   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_idvs_job(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, INDEXED_VERTEX_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.idvs = ptr;

   memcpy(pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, INVOCATION),
          &draw->invocation, pan_size(INVOCATION));

   panvk_emit_tiler_primitive(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE_SIZE));

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, PADDING, _) {
   }

   panvk_emit_tiler_dcd(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, FRAGMENT_DRAW));

   panvk_emit_vertex_dcd(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, VERTEX_DRAW));
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_vs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   struct pan_ptr ptr;

   /* The copy shader adds this to an attribute-buffer index, not a byte
    * offset. Each vertex buffer occupies two attribute-buffer slots. */
   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, vs_desc_info, &cmdbuf->state.gfx.desc_state, vs_desc_state,
      num_vbs * 2, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.vertex_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_fs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   const struct panvk_shader_desc_info *fs_desc_info =
      &cmdbuf->state.gfx.fs.shader->desc_info;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, fs_desc_info, &cmdbuf->state.gfx.desc_state,
      fs_desc_state, 0, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.frag_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_geom_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                      struct panvk_draw_data *draw)
{
   const struct panvk_shader_desc_info *gs_desc_info =
      cmdbuf->state.gfx.gs.shader ?
         &cmdbuf->state.gfx.gs.shader->desc_info : NULL;
   if (!gs_desc_info)
      return VK_SUCCESS;

   struct panvk_shader_desc_state *gs_desc_state =
      &cmdbuf->state.gfx.gs.desc;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, gs_desc_info, &cmdbuf->state.gfx.desc_state,
      gs_desc_state, 0, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu)
      util_dynarray_append(&batch->jobs, ptr.cpu);

   draw->jobs.geom_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_cmd_prepare_draw_link_shaders(struct panvk_cmd_buffer *cmd)
{
   struct panvk_cmd_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx_state_dirty(cmd, VS) &&
       !gfx_state_dirty(cmd, GS) &&
       !gfx_state_dirty(cmd, FS))
      return VK_SUCCESS;

   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmd->state.gfx.vs.shader,
                                       cmd->state.gfx.gs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmd));

   VkResult result =
      panvk_per_arch(link_shaders)(&cmd->desc_pool, vs, fs, &gfx->link);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return result;
   }

   return VK_SUCCESS;
}

static unsigned padded_vertex_count(struct panvk_cmd_buffer *cmdbuf,
                                    uint32_t vertex_count,
                                    uint32_t instance_count);

/* The driver repeats a draw for each layer when the vertex shader writes to gl_Layer.
 * Otherwise everything goes to layer 0, so we only draw once. */
static uint32_t
draw_layer_count(struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *vs)
{
   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;

   if (view_mask) {
      return util_bitcount(view_mask);
   }

   if (shader_uses_sysval(vs, graphics, layer_id)) {
      return cmdbuf->state.gfx.render.layer_count;
   }

   return 1;
}

static void
panvk_set_sw_index_buffer(struct poly_vertex_params *vp,
                          const struct panvk_draw_data *draw)
{
   unsigned size = draw->info.index.index_size;
   if (!size)
      return;

   uint64_t offset = (uint64_t)draw->sw.first_index * size;
   uint64_t range = draw->info.index.buffer_size / size;
   range = range > draw->sw.first_index ? range - draw->sw.first_index : 0;
   vp->index_buffer = range ? draw->info.index.buffer_dev_addr + offset
                            : PAN_SHADER_OOB_ADDRESS;
   vp->index_size_B = size;
   vp->index_buffer_range_el = MIN2(range, UINT32_MAX);
}

static VkResult
panvk_draw_prepare_gs_indirect_params(struct panvk_cmd_buffer *cmdbuf,
                                      struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *info = &gs->gs_info;
   const struct panvk_shader_variant *sw = panvk_shader_sw_variant(vs);
   if ((vs->vk.stage != MESA_SHADER_TESS_EVAL &&
        vs->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG]) ||
       !info->max_indices)
      return VK_SUCCESS;

   uint64_t outputs = sw ? sw->info.outputs_written : 0;
   enum mesa_prim prim = panvk_get_client_prim(cmdbuf);
#if PAN_ARCH == 7
   if (draw->tess_dep)
      prim = draw->info.prim;
#endif
   unsigned size = draw->info.index.index_size;
   bool restart = size && draw->info.index.restart_enable;
   uint64_t cmd = draw->info.indirect.buffer_dev_addr;
   uint64_t index_buffer = draw->info.index.buffer_dev_addr;
   uint32_t range =
      size ? MIN2(UINT32_MAX, draw->info.index.buffer_size / size) : 0;
   uint64_t heap = panvk_priv_mem_dev_addr(dev->poly_heap.state);
   if (restart) {
      struct pan_ptr out = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 8);
      if (!out.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      draw->gs.unroll = (struct panlib_gs_unroll_indirect_args){
         .cmd = cmd, .out_draw = out.gpu, .heap = heap,
         .src = index_buffer, .range = range, .index_size = size,
         .topology = prim,
         .flatshade_first =
            cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
            VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      };
      cmd = out.gpu;
      index_buffer = dev->poly_heap.buffer->addr.dev;
      size = 4;
      range = PANVK_POLY_HEAP_SIZE / size;
      prim = u_decomposed_prim(prim);
   }

   const uint32_t wg_size[3] = {1, 1, 1};
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, outputs, wg_size);
   vp.index_size_B = size;
   struct poly_geometry_params params;
   poly_geometry_params_init(&params, prim, wg_size);
   /* Compute jobs must be valid before their GPU-side invocation patch. */
   vp.grid[0] = vp.grid[1] = params.grid[0] = params.grid[1] = 1;

   unsigned index_size = poly_gs_index_size(info->shape);
   struct pan_ptr indices = {0};
   uint32_t static_range = 0;
   if (index_size) {
      draw->gs.bounds = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         sizeof(struct libpan_draw_helper_index_min_max_result), 8);
      if (!draw->gs.bounds.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   if (info->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      for (unsigned i = 0; i < info->max_indices; ++i) {
         if (info->topology[i] != UINT8_MAX)
            static_range = MAX2(static_range, info->topology[i] + 1u);
      }
      if (!static_range)
         return VK_SUCCESS;
      indices = panvk_cmd_upload_dev_mem(cmdbuf, desc, info->topology,
                                         info->max_indices, 64);
      if (!indices.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      *(struct libpan_draw_helper_index_min_max_result *)draw->gs.bounds.cpu =
         (struct libpan_draw_helper_index_min_max_result){0, static_range - 1};
   } else if (info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      indices.gpu = dev->poly_heap.buffer->addr.dev;
   }

   draw->gs.vertex_params =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, &vp, sizeof(vp), 8);
   draw->gs.geometry_params =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, &params, sizeof(params), 8);
   if (!draw->gs.vertex_params.gpu || !draw->gs.geometry_params.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   unsigned stride = 0;
   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; ++i)
      stride += cmdbuf->state.gfx.link.buf_strides[i];
   draw->gs.setup = (struct panlib_gs_setup_indirect_args){
      .cmd = cmd, .vp = draw->gs.vertex_params.gpu,
      .gs = draw->gs.geometry_params.gpu, .heap = heap,
      .index_buffer = index_buffer,
      .bounds = info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED ?
                   draw->gs.bounds.gpu : 0,
      .vs_outputs = outputs, .index_range = range, .index_size = size,
      .prim = prim, .shape = info->shape, .max_indices = info->max_indices,
      .vertex_stride = info->vertex_id_stride, .static_range = static_range,
      .varying_stride = stride,
      .layers =
         draw_layer_count(cmdbuf, panvk_shader_last_vertex_variant(vs, gs)),
   };
   draw->gs.active = draw->gs.indirect = true;
   cmdbuf->state.gfx.sysvals.poly_vertex_params_addr =
      draw->gs.vertex_params.gpu;
   cmdbuf->state.gfx.sysvals.poly_geometry_params_addr =
      draw->gs.geometry_params.gpu;
   draw->sw.vertex_count = draw->sw.instance_count = 1;
   draw->info = (struct panvk_draw_info){
#if PAN_ARCH == 7
      .draw_id = draw->info.draw_id,
#endif
      .indirect.buffer_dev_addr = draw->gs.geometry_params.gpu +
                                  offsetof(struct poly_geometry_params, draw),
      .index.buffer_dev_addr = indices.gpu,
      .index.buffer_size = info->shape == POLY_GS_SHAPE_STATIC_INDEXED ?
                           info->max_indices : PANVK_POLY_HEAP_SIZE,
      .index.index_size = index_size,
      .index.restart_enable = index_size != 0,
      .prim = info->mode,
   };
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_gs_params(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_draw_data *draw)
{
   if (is_indirect_draw(draw))
      return panvk_draw_prepare_gs_indirect_params(cmdbuf, draw);

   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *info = &gs->gs_info;
   const struct panvk_shader_variant *sw = panvk_shader_sw_variant(vs);
   if (vs->vk.stage != MESA_SHADER_TESS_EVAL &&
       vs->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG])
      return VK_SUCCESS;
   /* An empty VS has no executable and writes no inputs for the GS. */
   uint64_t vs_outputs = sw ? sw->info.outputs_written : 0;

   uint32_t vertices = draw->sw.vertex_count;
   uint32_t instances = draw->sw.instance_count;
   enum mesa_prim prim = panvk_get_client_prim(cmdbuf);
   if (!instances || !info->max_indices)
      return VK_SUCCESS;

   /* The SW VS invocation dimensions share a 32-bit word. Check before
    * using Poly's 32-bit draw counts and sizes.
    */
   if (vertices > INT32_MAX ||
       util_logbase2_ceil(vertices) + util_logbase2_ceil(instances) >= 32)
      return vk_command_buffer_set_error(&cmdbuf->vk,
                                         VK_ERROR_OUT_OF_DEVICE_MEMORY);

   uint32_t prims = u_decomposed_prims_for_vertices(prim, vertices);
   if (!prims)
      return VK_SUCCESS;
   if ((uint64_t)prims * instances * info->max_indices > UINT32_MAX)
      return vk_command_buffer_set_error(&cmdbuf->vk,
                                         VK_ERROR_OUT_OF_DEVICE_MEMORY);

   bool restart = draw->info.index.index_size && draw->info.index.restart_enable;
   uint64_t unroll_bytes = 0;
   if (restart) {
      uint64_t max_vertices = (uint64_t)prims * mesa_vertices_per_prim(prim);
      unroll_bytes = max_vertices * sizeof(uint32_t);
      if (unroll_bytes > PANVK_POLY_HEAP_SIZE ||
          util_logbase2_ceil(max_vertices) + util_logbase2_ceil(instances) >= 32)
         return vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      vertices = max_vertices;
      prim = u_decomposed_prim(prim);
   }

   const uint32_t wg_size[3] = {1, 1, 1};
   struct poly_geometry_params params;
   poly_geometry_params_init(&params, prim, wg_size);
   poly_geometry_params_set_draw(&params, prim, info->shape, info->max_indices,
                                 vertices, instances);

   uint64_t vertex_range = params.draw.index_count;
   unsigned index_size = poly_gs_index_size(info->shape);
   uint64_t index_bytes = (uint64_t)params.draw.index_count * index_size;
   if (info->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      vertex_range = 0;
      for (unsigned i = 0; i < info->max_indices; ++i) {
         if (info->topology[i] != UINT8_MAX)
            vertex_range = MAX2(vertex_range, info->topology[i] + 1u);
      }
      if (!vertex_range)
         return VK_SUCCESS;
   } else if (info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      /* Match calc_unrolled_index_id()'s vertex and primitive strides. */
      vertex_range = ((uint64_t)info->vertex_id_stride << params.primitives_log2) *
                     instances;
   }

   /* Refuse large draws before allocating. Include SW VS outputs, indices,
    * and all layers of padded raster varyings in the scratch budget.
    */
   uint64_t output_bytes = (uint64_t)vertices * instances *
                           poly_tcs_in_size(1, vs_outputs);
   uint64_t scratch = output_bytes + index_bytes + unroll_bytes;
   if (scratch > PANVK_POLY_HEAP_SIZE || vertex_range > PANVK_POLY_HEAP_SIZE)
      return vk_command_buffer_set_error(&cmdbuf->vk,
                                         VK_ERROR_OUT_OF_DEVICE_MEMORY);

   unsigned padded =
      padded_vertex_count(cmdbuf, vertex_range, params.draw.instance_count);
   unsigned stride = 0;
   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++)
      stride += cmdbuf->state.gfx.link.buf_strides[i];
   unsigned layers =
      draw_layer_count(cmdbuf, panvk_shader_last_vertex_variant(vs, gs));
   uint64_t slots = (uint64_t)padded * params.draw.instance_count;
   uint64_t bytes_per_slot = (uint64_t)stride * layers;
   if (slots > (PANVK_POLY_HEAP_SIZE - scratch) / MAX2(bytes_per_slot, 1))
      return vk_command_buffer_set_error(&cmdbuf->vk,
                                         VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, vs_outputs, wg_size);
   poly_vertex_params_set_draw(&vp, vertices, instances);
   panvk_set_sw_index_buffer(&vp, draw);
   if (restart) {
      struct pan_ptr indices =
         panvk_cmd_alloc_dev_mem(cmdbuf, varying, unroll_bytes, 64);
      if (!indices.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      draw->gs.restart = (struct panlib_gs_unroll_restart_args){
         .src = vp.index_buffer,
         .dst = indices.gpu,
         .range = vp.index_buffer_range_el,
         .count = draw->sw.vertex_count,
         .index_size = vp.index_size_B,
         .topology = panvk_get_client_prim(cmdbuf),
         .flatshade_first = cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
                            VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
         .shape = info->shape,
         .max_indices = info->max_indices,
      };
      vp.index_buffer = indices.gpu;
      vp.index_buffer_range_el = vertices;
      vp.index_size_B = sizeof(uint32_t);
      draw->sw.vertex_count = vertices;
   }
   if (output_bytes) {
      vp.output_buffer =
         panvk_cmd_alloc_dev_mem(cmdbuf, varying, output_bytes, 64).gpu;
      if (!vp.output_buffer)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   struct pan_ptr indices = {0};
   if (info->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      indices = panvk_cmd_upload_dev_mem(cmdbuf, desc, info->topology,
                                         index_bytes, 64);
   } else if (info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      indices = panvk_cmd_alloc_dev_mem(cmdbuf, varying, index_bytes, 64);
      params.output_index_buffer = indices.gpu;
   }
   if (index_bytes && !indices.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   draw->gs.geometry_params =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, &params, sizeof(params), 8);
   draw->gs.vertex_params =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, &vp, sizeof(vp), 8);
   if (!draw->gs.geometry_params.gpu || !draw->gs.vertex_params.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   draw->gs.active = true;
   cmdbuf->state.gfx.sysvals.poly_vertex_params_addr =
      draw->gs.vertex_params.gpu;
   cmdbuf->state.gfx.sysvals.poly_geometry_params_addr =
      draw->gs.geometry_params.gpu;

   draw->info = (struct panvk_draw_info){
#if PAN_ARCH == 7
      .draw_id = draw->info.draw_id,
#endif
      .index.buffer_dev_addr = indices.gpu,
      .index.buffer_size = index_bytes,
      .index.index_size = index_size,
      .index.restart_enable = index_size != 0,
      .vertex.count = params.draw.index_count,
      .instance.count = params.draw.instance_count,
      .prim = info->mode,
   };
   draw->vertex_range = vertex_range;
   draw->padded_vertex_count = padded;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_compute_job(struct panvk_cmd_buffer *cmdbuf,
                               const struct panvk_shader_variant *shader,
                               const struct panvk_shader_desc_state *desc,
                               uint32_t count_x, uint32_t count_y,
                               uint64_t attribs_gpu, uint64_t attrib_bufs_gpu,
                               uint64_t push, uint64_t tls, struct pan_ptr *job)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   batch->tlsinfo.tls.size =
      MAX2(shader->info.tls_size, batch->tlsinfo.tls.size);

   struct pan_ptr job_ptr = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!job_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   uint32_t local_x = shader->cs.local_size.x;
   pan_pack_work_groups_compute(
      pan_section_ptr(job_ptr.cpu, COMPUTE_JOB, INVOCATION),
      count_x, count_y, 1, local_x, 1, 1, false, false);

   pan_section_pack(job_ptr.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = util_logbase2_ceil(local_x + 1) +
                           util_logbase2_ceil(1 + 1) +
                           util_logbase2_ceil(1 + 1);
   }

   pan_section_pack(job_ptr.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(shader->rsd);
      cfg.attributes = attribs_gpu;
      cfg.attribute_buffers = attrib_bufs_gpu;
      cfg.thread_storage = tls;
      cfg.uniform_buffers = desc->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = push;
      cfg.textures = desc->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = desc->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }

   util_dynarray_append(&batch->jobs, job_ptr.cpu);
   *job = job_ptr;

   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_sw_vs_job(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_draw_data *draw, struct pan_ptr *job,
                             uint64_t *push_addr)
{
   *job = (struct pan_ptr){0};

   if (!draw->sw.vertex_count || !draw->sw.instance_count)
      return VK_SUCCESS;

   /* Vertex and instance counts share the invocation's 32-bit packed word. */
   unsigned invocation_bits =
      util_logbase2_ceil(draw->sw.vertex_count) +
      util_logbase2_ceil(draw->sw.instance_count);
   if (invocation_bits >= 32) {
      /* TODO: split large draws so the SW VS job can still be dispatched. */
      return VK_SUCCESS;
   }

   const struct panvk_shader_variant *sw =
      panvk_shader_sw_variant(cmdbuf->state.gfx.vs.shader);
   assert(sw);

   uint64_t attrib_bufs_gpu = draw->vs.attribute_bufs;
   uint64_t attribs_gpu = draw->vs.attributes;
   uint64_t rates_gpu = 0;
   VkResult result;
   if (cmdbuf->state.gfx.vs.shader->vk.stage != MESA_SHADER_TESS_EVAL) {
      result = panvk_draw_prepare_sw_attribs(
         cmdbuf, draw, sw, &attrib_bufs_gpu, &attribs_gpu, &rates_gpu);
      if (result != VK_SUCCESS)
         return result;
   }

   int32_t first_vertex = cmdbuf->state.gfx.sysvals.vs.first_vertex;
   int32_t base_instance = cmdbuf->state.gfx.sysvals.vs.base_instance;
   cmdbuf->state.gfx.sysvals.poly_vertex_params_addr = draw->gs.vertex_params.gpu;
   cmdbuf->state.gfx.sysvals.attribute_rate_table_addr = rates_gpu;
   cmdbuf->state.gfx.sysvals.vs.first_vertex = draw->sw.first_vertex;
   cmdbuf->state.gfx.sysvals.vs.base_instance = draw->sw.base_instance;

   struct pan_ptr push;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, sw, &push, 1);
   cmdbuf->state.gfx.sysvals.vs.first_vertex = first_vertex;
   cmdbuf->state.gfx.sysvals.vs.base_instance = base_instance;
   if (result != VK_SUCCESS)
      return result;

   if (push_addr)
      *push_addr = push.gpu;

   return panvk_draw_prepare_compute_job(
      cmdbuf, sw, &cmdbuf->state.gfx.vs.desc, draw->sw.vertex_count,
      draw->sw.instance_count, attribs_gpu, attrib_bufs_gpu, push.gpu,
      draw->tls, job);
}

static VkResult
prepare_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   struct panvk_shader_desc_state *vs_desc_state = &cmdbuf->state.gfx.vs.desc;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_descriptor_state *desc_state = &cmdbuf->state.gfx.desc_state;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   VkResult result;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   /* There are only 16 bits in the descriptor for the job ID. Each job has a
    * pilot shader dealing with descriptor copies, and we need one
    * <vertex,tiler> pair per draw, plus GS descriptor copy, restart unroll,
    * SW VS and GS main jobs, two compute patches and a raster patch per layer.
    */
   unsigned gs_jobs = cmdbuf->state.gfx.gs.shader ? 6 + cmdbuf->state.gfx.render.layer_count : 0;
   if (batch->vtc_jc.job_index +
          (1 + gs_jobs + 4 * cmdbuf->state.gfx.render.layer_count) >=
       UINT16_MAX) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
   }

   if (fs_user_dirty(cmdbuf) || gfx_state_dirty(cmdbuf, GS) ||
       gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_cmd_prepare_draw_link_shaders(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   if (cmdbuf->state.gfx.gs.shader) {
      result = panvk_draw_prepare_gs_params(cmdbuf, draw);
      if (result != VK_SUCCESS || !draw->gs.active)
         return result;
   }

   if (cmdbuf->state.gfx.vk_meta) {
      /* vk_meta doesn't care about the provoking vertex mode, we should use
       * the same mode that the application uses. */
      set_provoking_vertex_mode(cmdbuf, U_TRISTATE_UNSET);
   } else {
      enum u_tristate first_provoking_vertex = u_tristate_make(
         cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
      set_provoking_vertex_mode(cmdbuf, first_provoking_vertex);
   }

   if (!rs->rasterizer_discard_enable) {
      ASSERTED const struct pan_fb_layout *fb =
         &cmdbuf->state.gfx.render.fb.layout;
      uint32_t *nr_samples = &cmdbuf->state.gfx.render.fb.nr_samples;
      uint32_t rasterization_samples =
         cmdbuf->vk.dynamic_graphics_state.ms.rasterization_samples;

      /* If there's no attachment, and the FB descriptor hasn't been allocated
       * yet, we patch nr_samples to match rasterization_samples, otherwise, we
       * make sure those two numbers match. */
      if (!batch->fb.desc.gpu && !cmdbuf->state.gfx.render.bound_attachments) {
         assert(rasterization_samples > 0);
         *nr_samples = rasterization_samples;
      } else {
         assert(rasterization_samples == *nr_samples);
      }

      /* In case we already emitted tiler/framebuffer descriptors, we ensure
       * that the sample count didn't change
       * XXX: This currently can happen in case we resume a render pass with no
       * attachements and without any draw as the FBD is emitted when suspending.
       */
      assert(fb->sample_count == 0 ||
             fb->sample_count == cmdbuf->state.gfx.render.fb.nr_samples);

      result = panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   panvk_per_arch(cmd_select_tile_size)(cmdbuf);

   result = panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;

   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_info *fs_desc_info =
      fs ? &cmdbuf->state.gfx.fs.shader->desc_info : NULL;
   const struct panvk_shader_desc_info *gs_desc_info =
      cmdbuf->state.gfx.gs.shader ?
         &cmdbuf->state.gfx.gs.shader->desc_info : NULL;

   uint32_t used_set_mask =
      vs_desc_info->used_set_mask |
      (gs_desc_info ? gs_desc_info->used_set_mask : 0) |
      (fs ? fs_desc_info->used_set_mask : 0);

   if (gfx_state_dirty(cmdbuf, DESC_STATE) ||
       gfx_state_dirty(cmdbuf, VS) || gfx_state_dirty(cmdbuf, GS) ||
       gfx_state_dirty(cmdbuf, FS)) {
      result = panvk_per_arch(cmd_prepare_push_descs)(cmdbuf, desc_state,
                                                      used_set_mask);
      if (result != VK_SUCCESS)
         return result;
   }

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
         cmdbuf, desc_state, vs_desc_info, false, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
         cmdbuf, desc_state, vs_desc_info, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;
   }

   if (gs_desc_info &&
       (gfx_state_dirty(cmdbuf, DESC_STATE) ||
        gfx_state_dirty(cmdbuf, GS))) {
      struct panvk_shader_desc_state *gs_desc_state =
         &cmdbuf->state.gfx.gs.desc;

      result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
         cmdbuf, desc_state, gs_desc_info, true, gs_desc_state);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
         cmdbuf, desc_state, gs_desc_info, gs_desc_state);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_draw_prepare_geom_copy_desc_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Attribute tables are allocated for each draw.  If the VS uses the image
    * table, copy its descriptor entries again on every draw, even when only
    * draw state such as push constants has changed.
    */
   panvk_draw_prepare_attributes(cmdbuf, draw);

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS) ||
       vs_desc_info->others.count[PANVK_BIFROST_DESC_TABLE_IMG]) {
      result = panvk_draw_prepare_vs_copy_desc_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   }

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, FS)) {
      if (fs == NULL) {
         /* No need to setup the FS desc tables if the FS is not executed. */
         memset(fs_desc_state, 0, sizeof(*fs_desc_state));
      } else {
         result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
            cmdbuf, desc_state, fs_desc_info, true, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
            cmdbuf, desc_state, fs_desc_info, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_draw_prepare_fs_copy_desc_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   draw->tls = batch->tls.gpu;
   draw->fb = batch->fb.desc.gpu;

   result = panvk_draw_prepare_fs_rsd(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   batch->tlsinfo.tls.size = MAX3(vs->info.tls_size, fs ? fs->info.tls_size : 0,
                                  batch->tlsinfo.tls.size);

   panvk_per_arch(cmd_prepare_draw_sysvals)(cmdbuf, &draw->info, fs);

   /* Viewport emission requires up-to-date {scale,offset}.z for min/max Z,
    * so we need to call it after calling cmd_prepare_draw_sysvals(), but
    * viewports are the same for all layers, so we only emit when layer_id=0.
    */
   result = panvk_draw_prepare_viewport(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   /* If the vertex shader uses gl_Layer, we need to set the flag so that the
    * fragment jobs will be emitted with the correct number of layers. */
   if (shader_uses_sysval(vs, graphics, layer_id)) {
      batch->fb.draws_use_layers = true;
   }
   return VK_SUCCESS;
}

static VkResult
prepare_draw_layer(struct panvk_cmd_buffer *cmdbuf,
                   struct panvk_draw_data *draw, uint32_t layer)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   VkResult result;

   result = panvk_draw_prepare_varyings(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   draw->info.layer_id = layer;
   if (draw->info.layer_id > 0) {
      cmdbuf->state.gfx.sysvals.layer_id = draw->info.layer_id;
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
   }

   struct pan_ptr vs_push_uniforms;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, vs, &vs_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;
   cmdbuf->state.gfx.vs.push_uniforms = vs_push_uniforms.gpu;

   if (fs) {
      struct pan_ptr fs_push_uniforms;
      result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
         cmdbuf, fs, &fs_push_uniforms, 1);
      if (result != VK_SUCCESS)
         return result;
      cmdbuf->state.gfx.fs.push_uniforms = fs_push_uniforms.gpu;
   }

   result = panvk_draw_prepare_tiler_context(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   if (vs->info.vs.idvs) {
      result = panvk_draw_prepare_idvs_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   } else {
      result = panvk_draw_prepare_vertex_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;

      bool needs_tiling =
         !cmdbuf->vk.dynamic_graphics_state.rs.rasterizer_discard_enable ||
         cmdbuf->state.gfx.occlusion_query.mode !=
            MALI_OCCLUSION_MODE_DISABLED;

      if (needs_tiling) {
         result = panvk_draw_prepare_tiler_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

static unsigned
panvk_add_vertex_desc_copy_jobs(struct panvk_batch *batch,
                                const struct panvk_draw_data *draw)
{
   unsigned dep = batch->vertex_desc_copy_dep;
   if (draw->jobs.vertex_copy_desc.gpu)
      dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                           0, dep, &draw->jobs.vertex_copy_desc, false);
   if (draw->jobs.geom_copy_desc.gpu)
      dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                           0, dep, &draw->jobs.geom_copy_desc, false);
   batch->vertex_desc_copy_dep = dep;
   return dep;
}

static unsigned
patch_gs_compute(struct panvk_cmd_buffer *cmdbuf, uint64_t grid, uint64_t job,
                 unsigned dep)
{
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panlib_gs_patch_compute_args args = {.grid = grid, .job = job};
   panlib_gs_patch_compute_struct(&ctx, panlib_1d_with_jm_deps(1, 0, dep),
                                  PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, args);
   return cmdbuf->cur_batch->vtc_jc.job_index;
}

static VkResult
panvk_add_gs_jobs(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw,
                  unsigned heap_dep, unsigned *dep)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct panvk_precomp_ctx precomp = panvk_per_arch(precomp_cs)(cmdbuf);
   unsigned vertex_dep = *dep;
   bool patch = draw->gs.restart.dst || draw->gs.indirect;
   VkResult result;
   struct pan_ptr sw_job = {0};
   uint64_t sw_push = 0;
   if (panvk_shader_sw_variant(cmdbuf->state.gfx.vs.shader)) {
      result = panvk_draw_prepare_sw_vs_job(cmdbuf, draw, &sw_job, &sw_push);
      if (result != VK_SUCCESS)
         return result;
      assert(sw_job.gpu);
   }
   if (draw->gs.restart.dst) {
      draw->gs.restart.vp = draw->gs.vertex_params.gpu;
      draw->gs.restart.gs = draw->gs.geometry_params.gpu;
      panlib_gs_unroll_restart_struct(
         &precomp, panlib_1d_with_jm_deps(1, 0, vertex_dep),
         PANLIB_BARRIER_NONE, draw->gs.restart);
      vertex_dep = batch->vtc_jc.job_index;
   }
   if (draw->gs.indirect) {
      const struct panvk_shader_variant *sw =
         panvk_shader_sw_variant(cmdbuf->state.gfx.vs.shader);
      if (sw && shader_uses_sysval(sw, graphics, vs.first_vertex))
         draw->gs.setup.sw_first_vertex =
            sw_push + shader_remapped_sysval_offset(
                         sw, sysval_offset(graphics, vs.first_vertex));
      if (sw && shader_uses_sysval(sw, graphics, vs.base_instance))
         draw->gs.setup.sw_base_instance =
            sw_push + shader_remapped_sysval_offset(
                         sw, sysval_offset(graphics, vs.base_instance));
      if (draw->gs.unroll.out_draw) {
         panlib_gs_unroll_indirect_struct(&precomp,
            panlib_1d_with_jm_deps(1, heap_dep, vertex_dep),
            PANLIB_BARRIER_NONE, draw->gs.unroll);
         vertex_dep = batch->vtc_jc.job_index;
      }
      panlib_gs_setup_indirect_struct(&precomp,
         panlib_1d_with_jm_deps(1, heap_dep, vertex_dep),
         PANLIB_BARRIER_NONE, draw->gs.setup);
      vertex_dep = batch->vtc_jc.job_index;
   }
   if (sw_job.gpu) {
      if (patch)
         vertex_dep = patch_gs_compute(cmdbuf, draw->gs.vertex_params.gpu +
            offsetof(struct poly_vertex_params, grid), sw_job.gpu, vertex_dep);
      vertex_dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                                  false, patch, 0, vertex_dep, &sw_job, false);
   }

   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   if (gs->gs_info.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      const struct panvk_shader_variant *main =
         panvk_shader_gs_main_variant(gs);
      const struct poly_geometry_params *params = draw->gs.geometry_params.cpu;
      const struct panvk_shader_desc_state *desc = &cmdbuf->state.gfx.gs.desc;
      struct pan_ptr push, job;
      result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
         cmdbuf, main, &push, 1);
      if (result != VK_SUCCESS)
         return result;
      result = panvk_draw_prepare_compute_job(
         cmdbuf, main, desc, params->grid[0], params->grid[1],
         desc->img_attrib_table, desc->tables[PANVK_BIFROST_DESC_TABLE_IMG],
         push.gpu, draw->tls, &job);
      if (result != VK_SUCCESS)
         return result;
      if (patch)
         vertex_dep = patch_gs_compute(cmdbuf, draw->gs.geometry_params.gpu +
            offsetof(struct poly_geometry_params, grid), job.gpu, vertex_dep);
      vertex_dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false,
                                  patch, 0, vertex_dep, &job, false);
   }
   *dep = vertex_dep;
   return VK_SUCCESS;
}

static void
panvk_cmd_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS ||
       (cmdbuf->state.gfx.gs.shader && !draw->gs.active))
      return;

   pan_pack_work_groups_compute(&draw->invocation, 1, draw->vertex_range,
                                draw->info.instance.count, 1, 1, 1, true,
                                false);

   struct panvk_batch *batch = cmdbuf->cur_batch;

   unsigned copy_desc_job_id = panvk_add_vertex_desc_copy_jobs(batch, draw);
   unsigned vertex_dep = copy_desc_job_id;
   bool restart = draw->gs.restart.dst != 0;
   struct panvk_precomp_ctx precomp = panvk_per_arch(precomp_cs)(cmdbuf);
   if (draw->gs.active) {
      result = panvk_add_gs_jobs(cmdbuf, draw, 0, &vertex_dep);
      if (result != VK_SUCCESS)
         return;
   }

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);

   uint32_t enabled_layer_count = draw_layer_count(cmdbuf, vs);

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      if (restart) {
         const struct poly_gs_info *gs = &cmdbuf->state.gfx.gs.shader->gs_info;
         const struct panlib_gs_patch_raster_args args = {
            .gs = draw->gs.geometry_params.gpu,
            .idvs = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex = vs->info.vs.idvs ? 0 : draw->jobs.vertex.gpu,
            .tiler = vs->info.vs.idvs ? 0 : draw->jobs.tiler.gpu,
            .shape = gs->shape,
            .vertex_stride = gs->vertex_id_stride,
            .static_range = draw->vertex_range,
         };
         panlib_gs_patch_raster_struct(&precomp, panlib_1d_with_jm_deps(1, 0, vertex_dep),
                                       PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, args);
         vertex_dep = batch->vtc_jc.job_index;
      }

      if (vs->info.vs.idvs) {
         /* The second dependency is reserved for the previous tiler job. */
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        restart, vertex_dep, 0, &draw->jobs.idvs, false);
      } else {
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, restart,
                           0, vertex_dep, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, restart,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
      }
   }

   clear_dirty_after_draw(cmdbuf);
}

static enum mesa_prim
without_adjacency(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_LINES_ADJACENCY: return MESA_PRIM_LINES;
   case MESA_PRIM_LINE_STRIP_ADJACENCY: return MESA_PRIM_LINE_STRIP;
   case MESA_PRIM_TRIANGLES_ADJACENCY: return MESA_PRIM_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: return MESA_PRIM_TRIANGLE_STRIP;
   default: UNREACHABLE("expected adjacency topology");
   }
}

static void
panvk_cmd_draw_indirect(struct panvk_cmd_buffer *cmdbuf,
                        struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   /* GS setup checks the remaining heap space before allocating. Give it
    * exclusive use so an earlier indirect helper cannot allocate afterwards.
    */
   if (cmdbuf->state.gfx.gs.shader && cmdbuf->state.uses_poly_heap
#if PAN_ARCH == 7
       && !draw->tess_dep
#endif
   ) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
      cmdbuf->state.uses_poly_heap = false;
   }

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS ||
       (cmdbuf->state.gfx.gs.shader && !draw->gs.active))
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;

   unsigned init_heap_job_id;
   result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &init_heap_job_id);
   if (result != VK_SUCCESS)
      return;

   unsigned copy_desc_job_id = panvk_add_vertex_desc_copy_jobs(batch, draw);
#if PAN_ARCH == 7
   if (draw->tess_dep)
      init_heap_job_id = draw->tess_dep;
#endif

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   const uint32_t enabled_layer_count = draw_layer_count(cmdbuf, vs);

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint64_t index_min_max_res_ptr = draw->gs.bounds.gpu;
   uint32_t job_before_indirect_helper = copy_desc_job_id;
   if (draw->gs.active) {
      result = panvk_add_gs_jobs(cmdbuf, draw, init_heap_job_id,
                                 &job_before_indirect_helper);
      if (result != VK_SUCCESS)
         return;
   } else if (mesa_prim_has_adjacency(draw->info.prim)) {
      struct pan_ptr cmd = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 8);
      struct pan_ptr bounds = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(struct libpan_draw_helper_index_min_max_result), 8);
      if (!cmd.gpu || !bounds.gpu)
         return;

      unsigned size = draw->info.index.index_size;
      const struct panlib_gather_adjacency_args args = {
         .cmd = draw->info.indirect.buffer_dev_addr,
         .out = cmd.gpu,
         .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
         .index_buffer = draw->info.index.buffer_dev_addr,
         .bounds = bounds.gpu,
         .range = size ? MIN2(UINT32_MAX, draw->info.index.buffer_size / size) : 0,
         .size = size,
         .restart = size && draw->info.index.restart_enable,
         .topology = draw->info.prim,
      };
      panlib_gather_adjacency_struct(
         &precomp_ctx, panlib_1d_with_jm_deps(1, init_heap_job_id, copy_desc_job_id),
         PANLIB_BARRIER_NONE, args);
      job_before_indirect_helper = batch->vtc_jc.job_index;
      index_min_max_res_ptr = bounds.gpu;
      draw->info.indirect.buffer_dev_addr = cmd.gpu;
      draw->info.index.buffer_dev_addr = dev->poly_heap.buffer->addr.dev;
      draw->info.index.index_size = sizeof(uint32_t);
      draw->info.prim = without_adjacency(draw->info.prim);
   } else if (draw->info.index.index_size) {
      index_min_max_res_ptr =
         panvk_cmd_alloc_dev_mem(
            cmdbuf, desc,
            sizeof(struct libpan_draw_helper_index_min_max_result), 8)
            .gpu;
      const struct panlib_draw_index_minmax_search_helper_args args = {
         .index_buffer_ptr = draw->info.index.buffer_dev_addr,
         .cmd = draw->info.indirect.buffer_dev_addr,
         .min_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, min),
         .max_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, max),
      };

      struct libpan_draw_helper_index_min_max_result val = {
         .min = ((uint64_t)1 << (draw->info.index.index_size * 8)) - 1,
         .max = 0,
      };
      uint64_t *raw_val = (uint64_t *)&val;

      struct pan_ptr write_job =
         pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);

      pan_section_pack(write_job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
         payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_64;
         payload.address = index_min_max_res_ptr;
         payload.immediate_value = *raw_val;
      };

      unsigned write_job_id =
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                        0, copy_desc_job_id, &write_job, false);
      util_dynarray_append(&batch->jobs, write_job.cpu);

      const uint32_t index_count =
         draw->info.index.buffer_size / draw->info.index.index_size;
      uint32_t wg_count = DIV_ROUND_UP(index_count, 65536);
      assert(wg_count <= 65536);

      panlib_draw_index_minmax_search_helper_struct(
         &precomp_ctx, panlib_1d_with_jm_deps(wg_count, 0, write_job_id),
         PANLIB_BARRIER_NONE, args, util_logbase2(draw->info.index.index_size),
         draw->info.index.restart_enable);
      job_before_indirect_helper = batch->vtc_jc.job_index;
   }

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;

      /* Force a new push uniform block to be allocated */
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      assert(draw->info.indirect.buffer_dev_addr != 0 ||
             draw->info.index.index_size);

      uint32_t attrib_bufs_valid = draw->gs.active ? 0 : vi->bindings_valid;
      uint32_t attribs_valid = draw->gs.active ? 0 : vi->attributes_valid;
      uint64_t first_vertex_sysval = 0x8ull << 60;
      uint64_t first_instance_sysval = 0x8ull << 60;
      uint64_t raw_vertex_offset_sysval = 0x8ull << 60;
      if (shader_uses_sysval(vs, graphics, vs.first_vertex)) {
         first_vertex_sysval = cmdbuf->state.gfx.vs.push_uniforms +
                               shader_remapped_sysval_offset(
                                  vs, sysval_offset(graphics, vs.first_vertex));
      }

      if (shader_uses_sysval(vs, graphics, vs.base_instance)) {
         first_instance_sysval =
            cmdbuf->state.gfx.vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.base_instance));
      }

      if (shader_uses_sysval(vs, graphics, vs.raw_vertex_offset)) {
         raw_vertex_offset_sysval =
            cmdbuf->state.gfx.vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.raw_vertex_offset));
      }

      enum panlib_barrier indirect_barrier =
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH;
      struct panlib_precomp_grid indirect_grid = panlib_1d_with_jm_deps(
         1, init_heap_job_id, job_before_indirect_helper);

      if (draw->info.indirect.buffer_dev_addr != 0 &&
          draw->info.index.index_size) {
         const struct panlib_draw_indexed_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
            .index_buffer_ptr = draw->info.index.buffer_dev_addr,
            .index_min_max_res = index_min_max_res_ptr,
            .index_size = draw->info.index.index_size,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .varying_bufs_descs = draw->varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indexed_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                                    indirect_barrier, args);
      } else if (draw->info.indirect.buffer_dev_addr != 0) {
         const struct panlib_draw_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
            .varying_bufs_descs = draw->varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                            indirect_barrier, args);
      } else {
         assert(false && "Invalid indirect draw");
      }

      /* Grab the index of the indirect helper job */
      uint32_t prev_job = batch->vtc_jc.job_index;

      if (vs->info.vs.idvs) {
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        true, prev_job, 0, &draw->jobs.idvs, false);
      } else {
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, true, 0,
                           prev_job, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
      }
   }

   /*
    * Split after each GS indirect draw: GPU-owned counts can consume the
    * entire heap. For other indirect draws, split every ~1024 draws.
    * This is here for multiple reasons:
    * - The heap offset need to be reset at some point to avoid going outside of
    * bounds.
    * - It is possible to always end up with timeouts for batches with 4k draws
    * (see "dEQP-VK.api.command_buffers.many_indirect_draws_on_secondary") At
    * the same time, because of how TLS works on Mali, we should not split too
    * much as this will cause the TLS budget to go crazy.
    */
   if (draw->gs.active || batch->vtc_jc.job_index > (5 * 1024)
#if PAN_ARCH == 7
       || draw->tess_dep
#endif
   ) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      cmdbuf->state.uses_poly_heap = false;
   }

   clear_dirty_after_draw(cmdbuf);
}

#if PAN_ARCH == 7
static VkResult
panvk_tess_copy_descs(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_shader *shader,
                      const struct panvk_shader_desc_state *desc,
                      unsigned attrib_buf_offset, unsigned *dep)
{
   struct pan_ptr copy;
   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, &shader->desc_info, &cmdbuf->state.gfx.desc_state,
      desc, attrib_buf_offset, &copy);
   if (result != VK_SUCCESS)
      return result;
   if (copy.gpu) {
      struct panvk_batch *batch = cmdbuf->cur_batch;
      util_dynarray_append(&batch->jobs, copy.cpu);
      *dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                            false, false, 0, *dep, &copy, false);
   }
   return VK_SUCCESS;
}

static VkResult
panvk_tess_prepare_tables(struct panvk_cmd_buffer *cmdbuf,
                          const struct panvk_shader *shader,
                          struct panvk_shader_desc_state *desc,
                          bool separate_images, unsigned *dep)
{
   struct panvk_descriptor_state *state = &cmdbuf->state.gfx.desc_state;
   VkResult result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
      cmdbuf, state, &shader->desc_info, separate_images, desc);
   if (result != VK_SUCCESS)
      return result;

   result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
      cmdbuf, state, &shader->desc_info, desc);
   if (result != VK_SUCCESS)
      return result;

   return separate_images ? panvk_tess_copy_descs(cmdbuf, shader, desc, 0, dep)
                          : VK_SUCCESS;
}

static unsigned
panvk_tess_patch_compute(struct panvk_cmd_buffer *cmdbuf, struct pan_ptr job,
                          uint64_t grid, uint32_t local_size, unsigned dep)
{
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panlib_tess_patch_compute_args args = {
      .job = job.gpu,
      .grid = grid,
      .local_size = local_size,
   };
   panlib_tess_patch_compute_struct(
      &ctx, panlib_1d_with_jm_deps(1, 0, dep),
      PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, args);

   struct panvk_batch *batch = cmdbuf->cur_batch;
   return pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                        false, true, 0, batch->vtc_jc.job_index, &job, false);
}

static unsigned
panvk_tess_dispatch_kernel(struct panvk_cmd_buffer *cmdbuf,
                           enum tess_primitive_mode primitive,
                           enum poly_tess_mode mode, uint64_t params,
                           uint64_t grid, unsigned dep)
{
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct panlib_precomp_grid dummy = panlib_1d_with_jm_deps(1, 0, dep);
   ctx.jm_indirect_grid = grid;
   switch (primitive) {
   case TESS_PRIMITIVE_ISOLINES:
      panlib_tess_isoline_struct(&ctx, dummy, PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                                 ((struct panlib_tess_isoline_args){.params = params}), mode);
      break;
   case TESS_PRIMITIVE_TRIANGLES:
      panlib_tess_tri_struct(&ctx, dummy, PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                             ((struct panlib_tess_tri_args){.params = params}), mode);
      break;
   case TESS_PRIMITIVE_QUADS:
      panlib_tess_quad_struct(&ctx, dummy, PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                              ((struct panlib_tess_quad_args){.params = params}), mode);
      break;
   default:
      UNREACHABLE("unspecified tessellation primitive");
   }
   return batch->vtc_jc.job_index;
}

static VkResult
panvk_tess_prepare_frontend(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw, struct panvk_draw_data *rast)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_tess_info *tcs_info = &gfx->tcs.shader->tess_info;
   const struct panvk_tess_info *tes_info = &gfx->tes->tess_info;
   const struct panvk_shader_variant *sw = panvk_shader_sw_variant(gfx->vs.shader);
   const struct panvk_shader_variant *tcs = panvk_shader_only_variant(gfx->tcs.shader);
   const struct vk_tessellation_state *ts = &cmdbuf->vk.dynamic_graphics_state.ts;
   uint64_t cmd = draw->info.indirect.buffer_dev_addr;
   if (!cmd) {
      uint32_t words[5] = {draw->sw.vertex_count, draw->sw.instance_count};
      if (draw->info.index.index_size) {
         words[2] = draw->sw.first_index;
         words[3] = draw->sw.first_vertex;
         words[4] = draw->sw.base_instance;
      } else {
         words[2] = draw->sw.first_vertex;
         words[3] = draw->sw.base_instance;
      }
      cmd = panvk_cmd_upload_dev_mem(cmdbuf, desc, words, sizeof(words), 8).gpu;
   }

   struct pan_ptr grids = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, 6 * sizeof(uint32_t), 8);
   struct pan_ptr vp = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct poly_vertex_params), 8);
   struct pan_ptr out = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 8);
   bool isolines = tes_info->primitive_mode == TESS_PRIMITIVE_ISOLINES;
   struct poly_tess_params params = {
      .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
      .out_draws = out.gpu,
      .tcs_per_vertex_outputs = tcs_info->tcs_per_vertex_outputs,
      .input_patch_size = ts->patch_control_points,
      .output_patch_size = tcs_info->tcs_output_patch_size,
      .tcs_patch_constants = tcs_info->tcs_patch_constants,
      .tcs_stride_el = tcs_info->tcs_output_stride / sizeof(uint32_t),
      .partitioning = tes_info->spacing == TESS_SPACING_EQUAL ?
         POLY_TESS_PARTITIONING_INTEGER : tes_info->spacing == TESS_SPACING_FRACTIONAL_ODD ?
         POLY_TESS_PARTITIONING_FRACTIONAL_ODD : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN,
      .points_mode = tes_info->point_mode,
      .isolines = isolines,
      .ccw = !isolines && !tes_info->point_mode &&
         (tes_info->ccw ^ (ts->domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT)),
   };
   struct pan_ptr tess = panvk_cmd_upload_dev_mem(
      cmdbuf, desc, &params, sizeof(params), 8);
   if (!cmd || !grids.gpu || !vp.gpu || !out.gpu || !tess.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   /* All tessellation passes and the raster draw share one heap batch. */
   if (cmdbuf->cur_batch->vtc_jc.job_index) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
      cmdbuf->state.uses_poly_heap = false;
   }
   struct panvk_batch *batch = cmdbuf->cur_batch;
   VkResult result = panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;
   unsigned heap_dep;
   result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &heap_dep);
   if (result != VK_SUCCESS)
      return result;

   uint32_t mask = gfx->vs.shader->desc_info.used_set_mask |
                   gfx->tcs.shader->desc_info.used_set_mask |
                   gfx->tes->desc_info.used_set_mask;
   result = panvk_per_arch(cmd_prepare_push_descs)(cmdbuf, &gfx->desc_state, mask);
   if (result != VK_SUCCESS)
      return result;
   for (unsigned i = 0; i < MAX_SETS; ++i) {
      if (mask & BITFIELD_BIT(i))
         gfx->sysvals.desc.sets[i] = gfx->desc_state.sets[i]->descs.dev;
   }

   gfx->sysvals.poly_tess_params_addr = tess.gpu;
   gfx->sysvals.draw_id = draw->info.draw_id;
   draw->tls = batch->tls.gpu;
   unsigned desc_dep = 0;
   result = panvk_tess_prepare_tables(cmdbuf, gfx->tcs.shader, &gfx->tcs.desc,
                                      true, &desc_dep);
   if (result != VK_SUCCESS)
      return result;
   gfx->sysvals.desc.sets[PANVK_DESC_TABLE_TCS_DYN_SSBOS] = gfx->tcs.desc.dyn_ssbos;

   struct pan_ptr vs_job = {0}, tcs_job;
   uint64_t vs_push = 0;
   if (sw) {
      result = panvk_tess_prepare_tables(cmdbuf, gfx->vs.shader, &gfx->vs.desc,
                                         false, &desc_dep);
      if (result != VK_SUCCESS)
         return result;
      gfx->sysvals.desc.sets[PANVK_DESC_TABLE_VS_DYN_SSBOS] = gfx->vs.desc.dyn_ssbos;
      draw->gs.vertex_params = vp;
      draw->sw.vertex_count = draw->sw.instance_count = 1;
      result = panvk_draw_prepare_sw_vs_job(cmdbuf, draw, &vs_job, &vs_push);
      if (result != VK_SUCCESS)
         return result;
      const struct vk_vertex_input_state *vi = cmdbuf->vk.dynamic_graphics_state.vi;
      result = panvk_tess_copy_descs(cmdbuf, gfx->vs.shader, &gfx->vs.desc,
                                     util_last_bit(vi->bindings_valid) * 2, &desc_dep);
      if (result != VK_SUCCESS)
         return result;
   }
   gfx->sysvals.poly_vertex_params_addr = vp.gpu;
   struct pan_ptr tcs_push;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(cmdbuf, tcs, &tcs_push, 1);
   if (result != VK_SUCCESS)
      return result;
   result = panvk_draw_prepare_compute_job(
      cmdbuf, tcs, &gfx->tcs.desc, 1, 1, gfx->tcs.desc.img_attrib_table,
      gfx->tcs.desc.tables[PANVK_BIFROST_DESC_TABLE_IMG], tcs_push.gpu,
      batch->tls.gpu, &tcs_job);
   if (result != VK_SUCCESS)
      return result;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint32_t index_size = draw->info.index.index_size;
   struct panlib_tess_setup_args setup = {
      .cmd = cmd, .p = tess.gpu, .vp = vp.gpu, .grids = grids.gpu,
      .source_indices = draw->info.index.buffer_dev_addr,
      .index_range = index_size ? MIN2(UINT32_MAX, draw->info.index.buffer_size / index_size) : 0,
      .index_size = index_size,
      .vertex_outputs = sw ? sw->info.outputs_written : 0,
   };
   if (sw && shader_uses_sysval(sw, graphics, vs.first_vertex))
      setup.first_vertex = vs_push + shader_remapped_sysval_offset(
         sw, sysval_offset(graphics, vs.first_vertex));
   if (sw && shader_uses_sysval(sw, graphics, vs.base_instance))
      setup.base_instance = vs_push + shader_remapped_sysval_offset(
         sw, sysval_offset(graphics, vs.base_instance));

   panlib_tess_setup_struct(&ctx, panlib_1d_with_jm_deps(1, heap_dep, desc_dep),
                            PANLIB_BARRIER_NONE, setup);
   unsigned dep = batch->vtc_jc.job_index;
   if (vs_job.gpu)
      dep = panvk_tess_patch_compute(cmdbuf, vs_job, grids.gpu, 1, dep);
   dep = panvk_tess_patch_compute(cmdbuf, tcs_job, grids.gpu + 8,
                                  tcs->cs.local_size.x, dep);

   dep = panvk_tess_dispatch_kernel(cmdbuf, tes_info->primitive_mode,
                                    POLY_TESS_MODE_COUNT, tess.gpu, grids.gpu + 16, dep);
   const struct panvk_shader_variant *raster =
      panvk_shader_last_vertex_variant(gfx->tes, gfx->gs.shader);
   struct panlib_tess_prefix_sum_args prefix = {
      .p = tess.gpu,
      .varying_stride = raster->info.varyings.formats.count * 16 + 32,
      .layers = draw_layer_count(cmdbuf, raster),
   };
   panlib_tess_prefix_sum_struct(&ctx, panlib_1d_with_jm_deps(1, 0, dep),
                                PANLIB_BARRIER_NONE, prefix);
   dep = panvk_tess_dispatch_kernel(cmdbuf, tes_info->primitive_mode,
                                    POLY_TESS_MODE_WITH_COUNTS, tess.gpu, grids.gpu + 16,
                                    batch->vtc_jc.job_index);
   rast->tess_dep = dep;
   rast->info.draw_id = draw->info.draw_id;
   rast->info.indirect.buffer_dev_addr = out.gpu;
   rast->info.indirect.draw_count = 1;
   rast->info.prim = params.points_mode ? MESA_PRIM_POINTS :
                    isolines ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   return VK_SUCCESS;
}

static void
panvk_cmd_draw_tess(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   struct panvk_draw_data rast = {0};
   VkResult result = panvk_tess_prepare_frontend(cmdbuf, draw, &rast);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmdbuf->vk, result);
      return;
   }

   /* Rasterize using the TES as the vertex-producing stage. */
   __typeof__(gfx->vs) vs = gfx->vs;
   struct vk_dynamic_graphics_state *dyn = &cmdbuf->vk.dynamic_graphics_state;
   struct vk_vertex_input_state *vi = dyn->vi;
   struct vk_vertex_input_state empty_vi = {0};
   dyn->vi = &empty_vi;
   gfx->vs.shader = gfx->tes;
   memset(&gfx->vs.desc, 0, sizeof(gfx->vs.desc));
   gfx_state_set_dirty(cmdbuf, VS);
   panvk_cmd_draw_indirect(cmdbuf, &rast);
   gfx->vs = vs;
   dyn->vi = vi;
   gfx_state_set_dirty(cmdbuf, VS);
}
#endif

static unsigned
padded_vertex_count(struct panvk_cmd_buffer *cmdbuf, uint32_t vertex_count,
                    uint32_t instance_count)
{
   if (instance_count == 1)
      return vertex_count;

   const struct panvk_shader_variant *vs =
      panvk_shader_last_vertex_variant(cmdbuf->state.gfx.vs.shader,
                                       cmdbuf->state.gfx.gs.shader);
   bool idvs = vs->info.vs.idvs;

   /* Index-Driven Vertex Shading requires different instances to
    * have different cache lines for position results. Each vertex
    * position is 16 bytes and the Mali cache line is 64 bytes, so
    * the instance count must be aligned to 4 vertices.
    */
   if (idvs)
      vertex_count = ALIGN_POT(vertex_count, 4);

   return pan_padded_vertex_count(vertex_count);
}

/* v7 has no adjacency draw modes. Keep the input vertex numbering for
 * attribute fetch and shader draw parameters, and select the raster vertices.
 */
static bool
lower_direct_adjacency(struct panvk_cmd_buffer *cmdbuf,
                       struct panvk_draw_data *draw)
{
   enum mesa_prim prim = draw->info.prim;
   uint32_t count = pan_adjacency_vertex_count(prim, draw->info.vertex.count);
   if (!count)
      return false;
   draw->info.prim = without_adjacency(prim);
   draw->info.vertex.count = count;
   if (prim == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      draw->info.vertex.raw_offset++;
      draw->vertex_range = count;
      return true;
   }

   size_t bytes = (size_t)count * sizeof(uint32_t);
   struct pan_ptr indices = panvk_cmd_alloc_dev_mem(cmdbuf, desc, bytes, 64);
   if (!indices.gpu)
      return false;

   uint32_t *dst = indices.cpu;
   for (uint32_t i = 0; i < count; i++)
      dst[i] = pan_adjacency_vertex(prim, i);

   draw->info.index.index_size = sizeof(uint32_t);
   draw->info.index.buffer_dev_addr = indices.gpu;
   draw->info.index.buffer_size = bytes;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDraw)(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                        uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || vertexCount == 0)
      return;

   /* gl_BaseVertexARB is a signed integer, and it should expose the value of
    * firstVertex in a non-indexed draw. */
   assert(firstVertex < INT32_MAX);

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

   struct panvk_draw_data draw = {
      .sw = {
         .base_instance = firstInstance,
         .first_vertex = firstVertex,
         .vertex_count = vertexCount,
         .instance_count = instanceCount,
      },
      .info = {
         .vertex.base = firstVertex,
         .vertex.raw_offset = firstVertex,
         .vertex.count = vertexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_raster_prim(cmdbuf),
      },
      .vertex_range = vertexCount,
   };

#if PAN_ARCH == 7
   if (cmdbuf->state.gfx.tes) {
      panvk_cmd_draw_tess(cmdbuf, &draw);
      return;
   }
#endif

   if (!cmdbuf->state.gfx.gs.shader) {
      if (mesa_prim_has_adjacency(draw.info.prim) &&
          !lower_direct_adjacency(cmdbuf, &draw))
         return;
      draw.padded_vertex_count =
         padded_vertex_count(cmdbuf, draw.vertex_range, instanceCount);
   }

   panvk_cmd_draw(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                               uint32_t indexCount, uint32_t instanceCount,
                               uint32_t firstIndex, int32_t vertexOffset,
                               uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || indexCount == 0)
      return;

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

   struct panvk_draw_data draw = {
      .sw = {
         .base_instance = firstInstance,
         .first_vertex = vertexOffset,
         .first_index = firstIndex,
         .vertex_count = indexCount,
         .instance_count = instanceCount,
      },
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .prim = panvk_get_raster_prim(cmdbuf),
      },
   };

#if PAN_ARCH == 7
   if (cmdbuf->state.gfx.tes) {
      panvk_cmd_draw_tess(cmdbuf, &draw);
      return;
   }
#endif

   if (cmdbuf->state.gfx.gs.shader) {
      panvk_cmd_draw(cmdbuf, &draw);
      return;
   }

   struct pan_ptr indirect_index_alloc = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct VkDrawIndexedIndirectCommand), 8);

   if (!indirect_index_alloc.gpu)
      return;

   struct VkDrawIndexedIndirectCommand *indirect_index_alloc_ptr =
      indirect_index_alloc.cpu;

   *indirect_index_alloc_ptr = (struct VkDrawIndexedIndirectCommand){
      .indexCount = indexCount,
      .instanceCount = instanceCount,
      .firstIndex = firstIndex,
      .vertexOffset = vertexOffset,
      .firstInstance = firstInstance,
   };

   draw.info.indirect.buffer_dev_addr = indirect_index_alloc.gpu;
   draw.info.indirect.draw_count = 1;
   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

static void
panvk_cmd_draw_indirect_array(struct panvk_cmd_buffer *cmdbuf,
                              const struct panvk_draw_info *info)
{
   for (uint32_t i = 0; i < info->indirect.draw_count; i++) {
      struct panvk_draw_data draw = {.info = *info};

      draw.info.indirect.buffer_dev_addr += (uint64_t)i * info->indirect.stride;
      draw.info.indirect.draw_count = 1;
#if PAN_ARCH == 7
      draw.info.draw_id = i;
      if (cmdbuf->state.gfx.tes)
         panvk_cmd_draw_tess(cmdbuf, &draw);
      else
#endif
         panvk_cmd_draw_indirect(cmdbuf, &draw);
      if (vk_command_buffer_has_error(&cmdbuf->vk))
         return;
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirect)(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                                VkDeviceSize offset, uint32_t drawCount,
                                uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   if (drawCount == 0)
      return;

   const struct panvk_draw_info info = {
      .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
      .indirect.draw_count = drawCount,
      .indirect.stride = stride,
      .prim = panvk_get_raster_prim(cmdbuf),
   };

   panvk_cmd_draw_indirect_array(cmdbuf, &info);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer, VkDeviceSize offset,
                                       uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   /* Because we don't currently advertise nullDescriptor for JM, it is only
    * valid to draw with a null index buffer if the draw accesses 0 indices.
    * For direct draws, this is covered by checks on instancedCount and
    * indexCount. For indirect draws we need to add an additional check, under
    * the assumption that if the index buffer is null, the draw must be empty.
    */
   if (drawCount == 0 || cmdbuf->state.gfx.ib.size == 0)
      return;

   const struct panvk_draw_info info = {
      .index = panvk_draw_info_index(cmdbuf, 0),
      .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
      .indirect.draw_count = drawCount,
      .indirect.stride = stride,
      .prim = panvk_get_raster_prim(cmdbuf),
   };

   panvk_cmd_draw_indirect_array(cmdbuf, &info);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                  const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;
   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;

   /* When resuming from a suspended pass, the state should be unchanged. */
   if (resuming && cmdbuf->cur_batch) {
      state->render.flags = pRenderingInfo->flags;
   } else {
      /* If we're not resuming, cur_batch should be NULL.  However, this
       * currently isn't true because of how events are implemented.
       *
       * XXX: Rewrite events to not close and open batch and add an assert here.
       */
      if (cmdbuf->cur_batch)
         panvk_per_arch(cmd_close_batch)(cmdbuf);

      panvk_per_arch(cmd_init_render_state)(cmdbuf, pRenderingInfo);
      cmdbuf->state.gfx.render.fb.needs_load = !resuming;
   }

   if (!cmdbuf->cur_batch)
      panvk_per_arch(cmd_open_batch)(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndRendering2KHR)(
   VkCommandBuffer commandBuffer,
   UNUSED const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (!(cmdbuf->state.gfx.render.flags & VK_RENDERING_SUSPENDING_BIT)) {
      const struct pan_fb_load *fb_load = &cmdbuf->state.gfx.render.fb.load;
      bool always_load = fb_load->z.always || fb_load->s.always;
      for (unsigned rt = 0; rt < PAN_MAX_RTS; rt++) {
         if (fb_load->rts[rt].always)
            always_load = true;
      }

      if (always_load)
         panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);

      cmdbuf->state.gfx.render.fb.needs_store = true;

      panvk_per_arch(cmd_close_batch)(cmdbuf);
      cmdbuf->cur_batch = NULL;
      panvk_per_arch(cmd_meta_resolve_attachments)(cmdbuf);
   }
}
