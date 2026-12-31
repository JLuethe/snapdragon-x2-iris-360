// Per-row Iris INT8 is compatible with Q8_0 by repeating its scale every 32
// bytes. Pack once at upload. The Hexagon backend owns the final DSP-specific
// layout.
#include <arm_neon.h>
#include <cmath>
// Keep FastRPC mappings under the per-session descriptor budget.
extern "C" int iris_reserve(Device *d, int k, int n, int count) {
  if (k <= 0 || k % 32 || n <= 0 || n > 16384 || count <= 0 || count > 4)
    return -1;
  auto s = std::make_unique<Store>();
  for (int i = 0; i < count; i++)
    s->tensors.push_back(ggml_new_tensor_2d(s->ctx, GGML_TYPE_Q8_0, k, n));
  s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, d->backend);
  if (!s->buf)
    return -1;
  ggml_backend_buffer_set_usage(s->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  int first = d->weights.size();
  d->weights.insert(d->weights.end(), s->tensors.begin(), s->tensors.end());
  d->stores.push_back(std::move(s));
  return first;
}
extern "C" int iris_upload(Device *d, int k, int n, const int8_t *w,
                           const float *scales, int slot) {
  if (k <= 0 || k % 32 || n <= 0 || n > 16384)
    return -1;
  std::unique_ptr<Store> s;
  ggml_tensor *t;
  if (slot >= 0) {
    t = d->weights.at(slot);
    if (t->ne[0] != k || t->ne[1] != n || t->type != GGML_TYPE_Q8_0)
      return -1;
  } else {
    s = std::make_unique<Store>();
    t = ggml_new_tensor_2d(s->ctx, GGML_TYPE_Q8_0, k, n);
    s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, d->backend);
    if (!s->buf)
      return -1;
    ggml_backend_buffer_set_usage(s->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  std::vector<uint8_t> packed(ggml_nbytes(t));
  if (packed.size() != size_t(n) * k / 32 * 34)
    return -1;
  for (int i = 0; i < n; i++) {
    auto scale = ggml_fp32_to_fp16(scales[i]);
    for (int j = 0; j < k; j += 32) {
      auto dst = packed.data() + (size_t(i) * k + j) / 32 * 34;
      memcpy(dst, &scale, 2);
      auto src = w + size_t(i) * k + j;
      vst1q_s8((int8_t *)dst + 2, vld1q_s8(src));
      vst1q_s8((int8_t *)dst + 18, vld1q_s8(src + 16));
    }
  }
  ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
  if (slot >= 0)
    return slot;
  int index = d->weights.size();
  d->weights.push_back(t);
  d->stores.push_back(std::move(s));
  return index;
}
static Graph *finish_iris(std::unique_ptr<Graph> g, Scratch *arena) {
  auto c = g->ctx;
  g->graph = ggml_new_graph_custom(c, 64, false);
  ggml_build_forward_expand(g->graph, g->y);
  for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++) {
    auto t = ggml_graph_node(g->graph, i);
    if (!ggml_backend_supports_op(g->device->backend, t)) {
      fprintf(stderr, "Unsupported %s\n", ggml_op_desc(t));
      return nullptr;
    }
  }
  auto a = ggml_tallocr_new(arena->buf);
  for (auto t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
    if (t->view_src) {
      if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS)
        return nullptr;
      continue;
    }
    if (a.offset + ggml_backend_buffer_get_alloc_size(arena->buf, t) +
            a.alignment >
        ggml_backend_buffer_get_size(arena->buf))
      return nullptr;
    if (ggml_tallocr_alloc(&a, t) != GGML_STATUS_SUCCESS)
      return nullptr;
  }
  return g.release();
}
extern "C" Graph *iris_mm(Device *d, Scratch *a, int idx, int rows) {
  auto g = std::make_unique<Graph>();
  g->device = d;
  auto w = d->weights.at(idx);
  g->x = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, w->ne[0], rows);
  g->y = ggml_mul_mat(g->ctx, w, g->x);
  return finish_iris(std::move(g), a);
}
extern "C" Graph *iris_attention(Device *d, Scratch *a, int seq, int heads,
                                 int dim) {
  auto g = std::make_unique<Graph>();
  g->device = d;
  auto c = g->ctx;
  g->x = ggml_new_tensor_3d(c, GGML_TYPE_F32, dim, seq, heads);
  g->k = ggml_new_tensor_3d(c, GGML_TYPE_F16, dim, seq, heads);
  g->v = ggml_dup_tensor(c, g->k);
  g->y =
      ggml_flash_attn_ext(c, g->x, g->k, g->v, nullptr, 1.f / sqrtf(dim), 0, 0);
  ggml_flash_attn_ext_set_prec(g->y, GGML_PREC_F32);
  return finish_iris(std::move(g), a);
}
extern "C" int iris_attend(Graph *g, void *q, void *k, void *v, void *out) {
  ggml_backend_tensor_set(g->k, k, 0, ggml_nbytes(g->k));
  ggml_backend_tensor_set(g->v, v, 0, ggml_nbytes(g->v));
  return compute_group(g, q, out);
}
extern "C" Graph *iris_ff(Device *d, Scratch *a, int gate, int up, int down,
                          int rows) {
  auto g = std::make_unique<Graph>();
  g->device = d;
  auto c = g->ctx;
  auto w = d->weights.at(gate);
  g->x = ggml_new_tensor_2d(c, GGML_TYPE_F32, w->ne[0], rows);
  auto x = ggml_mul_mat(c, w, g->x);
  auto y = ggml_mul_mat(c, d->weights.at(up), g->x);
  auto hidden = ggml_swiglu_split(c, x, y);
  g->y = ggml_mul_mat(c, d->weights.at(down), hidden);
  return finish_iris(std::move(g), a);
}
// The decoder uses same-size 3x3 or 1x1 convolutions. Halo exchange is
// handled by the host when tiling. Keep im2col, matmul and bias on device.
extern "C" int iris_kernel(Device *d, int in, int out, int size, const void *w,
                           const void *b) {
  auto s = std::make_unique<Store>();
  auto kernel = ggml_new_tensor_4d(s->ctx, GGML_TYPE_F16, size, size, in, out);
  auto bias = ggml_new_tensor_3d(s->ctx, GGML_TYPE_F32, 1, 1, out);
  s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, d->backend);
  if (!s->buf)
    return -1;
  ggml_backend_buffer_set_usage(s->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_backend_tensor_set(kernel, w, 0, ggml_nbytes(kernel));
  ggml_backend_tensor_set(bias, b, 0, ggml_nbytes(bias));
  int index = d->weights.size();
  d->weights.push_back(kernel);
  d->weights.push_back(bias);
  d->stores.push_back(std::move(s));
  return index;
}
extern "C" Graph *iris_conv(Device *d, Scratch *a, int idx, int height,
                            int width) {
  auto g = std::make_unique<Graph>();
  g->device = d;
  auto c = g->ctx;
  auto w = d->weights.at(idx);
  g->x = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, height, w->ne[2], 1);
  int pad = w->ne[0] / 2;
  auto col = ggml_im2col(c, w, g->x, 1, 1, pad, pad, 1, 1, true, GGML_TYPE_F32);
  auto product =
      ggml_mul_mat(c, ggml_reshape_2d(c, w, col->ne[0], w->ne[3]),
                   ggml_reshape_2d(c, col, col->ne[0], width * height));
  auto image = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, product)),
                               width, height, w->ne[3]);
  g->y = ggml_add(c, image, d->weights.at(idx + 1));
  return finish_iris(std::move(g), a);
}

// Flux outputs strided BF16 [tokens,heads,128]. Gather one head directly into
// reusable GGML staging arrays, avoiding whole-tensor casts and transposes.
extern "C" void iris_pack_head(int tokens, const uint16_t *q, const uint16_t *k,
                               const uint16_t *v, int qs, int ks, int vs,
                               float *qo, float16_t *ko, float16_t *vo) {
  auto widen = [](uint16x4_t x) {
    return vreinterpretq_f32_u32(vshll_n_u16(x, 16));
  };
  for (int i = 0; i < tokens; i++) {
    for (int j = 0; j < 128; j += 8) {
      auto a = vld1q_u16(q + i * qs + j);
      auto b = vld1q_u16(k + i * ks + j);
      auto c = vld1q_u16(v + i * vs + j);
      int off = i * 128 + j;
      vst1q_f32(qo + off, widen(vget_low_u16(a)));
      vst1q_f32(qo + off + 4, widen(vget_high_u16(a)));
      vst1q_f16(ko + off, vcombine_f16(vcvt_f16_f32(widen(vget_low_u16(b))),
                                       vcvt_f16_f32(widen(vget_high_u16(b)))));
      vst1q_f16(vo + off, vcombine_f16(vcvt_f16_f32(widen(vget_low_u16(c))),
                                       vcvt_f16_f32(widen(vget_high_u16(c)))));
    }
  }
}
