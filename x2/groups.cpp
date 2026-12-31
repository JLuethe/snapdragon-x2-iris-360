#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

// A device owns a small number of persistent weight buffers. Graphs that run
// sequentially share one scratch arena per input size, including all MLP
// activations.
struct Store {
  ggml_backend_t dev;
  ggml_context *ctx = ggml_init({2u << 20, nullptr, true});
  ggml_backend_buffer_t buf = nullptr;
  std::vector<ggml_tensor *> tensors;
  ~Store() {
    if (buf)
      ggml_backend_buffer_free(buf);
    ggml_free(ctx);
  }
};
struct Device {
  ggml_backend_t backend;
  std::vector<std::unique_ptr<Store>> stores;
  std::vector<ggml_tensor *> weights;
  ~Device() {
    stores.clear();
    ggml_backend_free(backend);
  }
};
struct Graph {
  Device *device;
  ggml_context *ctx = ggml_init({1u << 20, nullptr, true});
  ggml_tensor *x, *y, *k = nullptr, *v = nullptr;
  ggml_cgraph *graph;
  ~Graph() { ggml_free(ctx); }
};
struct Scratch {
  ggml_backend_buffer_t buf;
  ~Scratch() { ggml_backend_buffer_free(buf); }
};
extern "C" Device *open_device(const char *plugin, const char *name) {
  ggml_time_init();
  if (!ggml_backend_load(plugin))
    return nullptr;
  auto backend = ggml_backend_init_by_name(name, nullptr);
  if (!backend)
    return nullptr;
  fprintf(stderr, "Opened %s\n", ggml_backend_name(backend));
  return new Device{backend, {}, {}};
}
extern "C" int upload(Device *d, int count, int *dims, void **data) {
  auto s = std::make_unique<Store>();
  for (int i = 0; i < count; i++) {
    int k = dims[i * 2], n = dims[i * 2 + 1];
    auto t = ggml_new_tensor_2d(s->ctx, n == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16,
                                k, n);
    s->tensors.push_back(t);
  }
  s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, d->backend);
  if (!s->buf)
    return -1;
  ggml_backend_buffer_set_usage(s->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  int first = d->weights.size();
  for (int i = 0; i < count; i++) {
    auto t = s->tensors[i];
    ggml_backend_tensor_set(t, data[i], 0, ggml_nbytes(t));
    d->weights.push_back(t);
  }
  d->stores.push_back(std::move(s));
  return first;
}
extern "C" Scratch *scratch(Device *d, size_t bytes) {
  auto b = ggml_backend_alloc_buffer(d->backend, bytes);
  return b ? new Scratch{b} : nullptr;
}
extern "C" Graph *build_group(Device *d, Scratch *arena, int first, int rows,
                              int pairs) {
  auto g = std::make_unique<Graph>();
  g->device = d;
  auto c = g->ctx;
  auto x = g->x =
      ggml_new_tensor_2d(c, GGML_TYPE_F32, d->weights.at(first)->ne[0], rows);
  for (int j = 0; j < pairs; j++) {
    auto w = d->weights.at(first + 2 * j);
    auto b = d->weights.at(first + 2 * j + 1);
    x = ggml_add(c, ggml_mul_mat(c, w, x), b);
    if (j + 1 < pairs) {
      if (std::strncmp(ggml_backend_name(d->backend), "HTP", 3) == 0) {
        // HTP unary GELU is QuickGELU. GeGLU with gate=1 uses tanh GELU.
        x = ggml_geglu_split(c, x, ggml_scale_bias(c, x, 0.0f, 1.0f));
      } else
        x = ggml_gelu_erf(c, x);
    }
  }
  g->y = x;
  g->graph = ggml_new_graph_custom(c, 32, false);
  ggml_build_forward_expand(g->graph, x);
  for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++) {
    auto t = ggml_graph_node(g->graph, i);
    if (!ggml_backend_supports_op(d->backend, t)) {
      fprintf(stderr, "Unsupported %s\n", ggml_op_desc(t));
      return nullptr;
    }
  }
  auto a = ggml_tallocr_new(arena->buf);
  for (auto t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
    if (a.offset + ggml_backend_buffer_get_alloc_size(arena->buf, t) +
            a.alignment >
        ggml_backend_buffer_get_size(arena->buf))
      return nullptr;
    if (ggml_tallocr_alloc(&a, t) != GGML_STATUS_SUCCESS)
      return nullptr;
  }
  return g.release();
}
extern "C" int compute_group(Graph *g, void *input, void *output) {
  ggml_backend_tensor_set(g->x, input, 0, ggml_nbytes(g->x));
  if (ggml_backend_graph_compute(g->device->backend, g->graph) !=
      GGML_STATUS_SUCCESS)
    return 1;
  ggml_backend_tensor_get(g->y, output, 0, ggml_nbytes(g->y));
  return 0;
}
extern "C" void close_graph(Graph *g) { delete g; }
extern "C" void close_arena(Scratch *s) { delete s; }
extern "C" void close_device(Device *d) { delete d; }
#include "iris_native.inc"
