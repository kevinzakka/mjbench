// Time mj_step under a policy read from the model (policy.h): policy MODEL.xml --nstep=N [--format=json] [--trace=FILE]
// The policy runs between steps and is not timed. Starts from the keyframe "init".

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

#include <mujoco/mujoco.h>

#include "policy.h"

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static mjtNum milliseconds() { return 1000 * now(); }

static const char* arg(int argc, char** argv, const char* key) {
  size_t n = std::strlen(key);
  for (int i = 2; i < argc; i++)
    if (!std::strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
  return nullptr;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: policy MODEL.xml --nstep=N [--format=json] [--trace=FILE]\n");
    return 1;
  }
  mjcb_time = milliseconds;
  char error[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m) {
    std::fprintf(stderr, "Error: %s\n", error);
    return 1;
  }
  const char* ns = arg(argc, argv, "--nstep");
  const char* fmt = arg(argc, argv, "--format");
  const char* tr = arg(argc, argv, "--trace");
  int nstep = ns ? std::atoi(ns) : 1000;
  mjData* d = mj_makeData(m);
  int key = mj_name2id(m, mjOBJ_KEY, "init");
  if (key >= 0) mj_resetDataKeyframe(m, d, key);
  mj_forward(m, d);
  std::memset(d->timer, 0, sizeof(d->timer));

  policy::Policy c;
  try {
    c.load(m);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  FILE* trace = tr ? std::fopen(tr, "w") : nullptr;

  double simtime = 0, contacts = 0, constraints = 0, iterations = 0;
  for (int i = 0; i < nstep;) {
    c.control(m, d);
    if (trace) {
      for (mjtNum x : c.obs) std::fprintf(trace, "%.17g ", x);
      for (int u = 0; u < m->nu; u++) std::fprintf(trace, "%.17g ", d->ctrl[u]);
      std::fprintf(trace, "\n");
    }
    for (int k = 0; k < c.decimation && i < nstep; k++, i++) {
      c.substep(d);
      double t0 = now();
      mj_step(m, d);
      simtime += now() - t0;
      contacts += d->ncon, constraints += d->nefc;
      int nisland = mjMAX(1, mjMIN(d->nisland, mjNISLAND));
      if (nisland == 1) {
        iterations += d->solver_niter[0];
      } else {
        mjtNum niter = 0;
        for (int j = 0; j < nisland; j++) niter += d->solver_niter[j];
        iterations += niter / nisland;
      }
    }
  }
  if (trace) std::fclose(trace);

  unsigned long long h = 1469598103934665603ULL;
  auto mix = [&](const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t k = 0; k < n; k++) h ^= b[k], h *= 1099511628211ULL;
  };
  mix(d->qpos, sizeof(mjtNum) * m->nq), mix(d->qvel, sizeof(mjtNum) * m->nv);
  mix(d->act, sizeof(mjtNum) * m->na), mix(d->ctrl, sizeof(mjtNum) * m->nu);

  if (fmt && !std::strcmp(fmt, "json")) {
    int number = d->timer[mjTIMER_STEP].number;
    mjtNum tstep = number ? 1000 * d->timer[mjTIMER_STEP].duration / number : 0.0, components = 0;
    for (int i = mjTIMER_POSITION; i <= mjTIMER_ADVANCE; i++)
      if (d->timer[i].number > 0) components += 1000 * d->timer[i].duration / d->timer[i].number;
    std::printf("{\n");
    std::printf("  \"us_per_step\": %.6g,\n", 1e6 * simtime / nstep);
    std::printf("  \"iters_per_step\": %.6g,\n", iterations / nstep);
    std::printf("  \"ncon\": %.6g,\n", contacts / nstep);
    std::printf("  \"nefc\": %.6g,\n", constraints / nstep);
    std::printf("  \"nv\": %lld,\n", (long long)m->nv);
    std::printf("  \"state_hash\": \"%016llx\",\n", h);
    std::printf("  \"timers\": {\n");
    for (int i = 0; i < mjNTIMER; i++) {
      int num = d->timer[i].number;
      std::printf("    \"%s\": %.6g,\n", mjTIMERSTRING[i], num ? 1000 * d->timer[i].duration / num : 0.0);
    }
    std::printf("    \"other\": %.6g\n", tstep > 0 ? tstep - components : 0.0);
    std::printf("  }\n}\n");
  } else {
    std::printf("%d steps, %.3f us/step, %.1f contacts, %.1f rows, hash %016llx\n", nstep, 1e6 * simtime / nstep,
                contacts / nstep, constraints / nstep, h);
  }
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
