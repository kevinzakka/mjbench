// A policy read entirely from the model it drives. Each control step it sees [the clip's next row, if any] + every
// sensor + its last action, normalised as (x - obs_mean) * obs_scale, through a fully connected ELU network (w0, b0,
// w1, b1, ...) whose output a sets ctrl = action_offset + action_scale * a. A clip moves the mocap body "reference"
// along ref_anchor_pos/ref_anchor_quat, so that sensors can measure the robot against it. All of these are
// <custom><numeric>; the observation is what the last mj_step left.
//
// Optionally, action i drives actuator action_actuator[i] (else actuator i), and a stretch reflex adds feedback before
// each mj_step: ctrl = clamp(action_offset + action_scale a + reflex_gain (L - L0) + reflex_damp dL/dt, 0, 1), L being
// the actuator's length as the last mj_step left it and L0 its length at the start, by the engine being timed (engines
// differ in how a tendon wraps).

#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

namespace policy {

inline int id(const mjModel* m, const std::string& name) { return mj_name2id(m, mjOBJ_NUMERIC, name.c_str()); }

inline bool has(const mjModel* m, const std::string& name) { return id(m, name) >= 0 || id(m, name + ".0") >= 0; }

// A numeric, or the numerics name.0, name.1, ... joined (older MJCF readers take at most 500 values per numeric).
inline std::vector<mjtNum> numeric(const mjModel* m, const std::string& name) {
  std::vector<mjtNum> out;
  auto append = [&](int i) {
    const mjtNum* p = m->numeric_data + m->numeric_adr[i];
    out.insert(out.end(), p, p + m->numeric_size[i]);
  };
  if (int i = id(m, name); i >= 0) {
    append(i);
  } else {
    for (int k = 0; (i = id(m, name + "." + std::to_string(k))) >= 0; k++) append(i);
  }
  if (out.empty()) throw std::runtime_error("missing numeric " + name);
  return out;
}

struct Policy {
  std::vector<std::vector<mjtNum>> w, b;
  std::vector<mjtNum> mean, scale, offset, action_scale, ref_q, ref_v, ref_p, ref_r, obs, x, y, last;
  std::vector<mjtNum> base, rest, gain, damp;
  std::vector<int> act;
  int decimation = 1, frames = 0, frame = 0, rows = 0, mocap = -1, na = 0;

  void load(const mjModel* m) {
    for (int i = 0; has(m, "w" + std::to_string(i)); i++) {
      w.push_back(numeric(m, "w" + std::to_string(i)));
      b.push_back(numeric(m, "b" + std::to_string(i)));
    }
    mean = numeric(m, "obs_mean"), scale = numeric(m, "obs_scale");
    offset = numeric(m, "action_offset"), action_scale = numeric(m, "action_scale");
    decimation = (int)numeric(m, "decimation")[0];
    if (has(m, "ref_joint_pos")) {
      ref_q = numeric(m, "ref_joint_pos"), ref_v = numeric(m, "ref_joint_vel");
      ref_p = numeric(m, "ref_anchor_pos"), ref_r = numeric(m, "ref_anchor_quat");
      frames = (int)ref_p.size() / 3, rows = (int)ref_q.size() / frames;
      int body = mj_name2id(m, mjOBJ_BODY, "reference");
      mocap = body < 0 ? -1 : m->body_mocapid[body];
      if (mocap < 0) throw std::runtime_error("a clip needs the mocap body reference");
    }
    if (has(m, "action_actuator")) {
      for (mjtNum u : numeric(m, "action_actuator")) act.push_back((int)u);
    } else {
      for (int u = 0; u < m->nu; u++) act.push_back(u);
    }
    if (has(m, "reflex_gain")) gain = numeric(m, "reflex_gain"), damp = numeric(m, "reflex_damp");
    na = (int)act.size();
    base.assign(na, 0), last.assign(na, 0);
    if ((int)mean.size() != 2 * rows + (int)m->nsensordata + na)
      throw std::runtime_error("observation size differs from the network's");
  }

  void control(const mjModel* m, mjData* d) {
    if (!frame)
      for (int u : act) rest.push_back(d->actuator_length[u]);
    obs.clear();
    if (frames) {
      int f = frame + 1 < frames ? frame + 1 : frames - 1;
      obs.insert(obs.end(), ref_q.begin() + (size_t)f * rows, ref_q.begin() + (size_t)(f + 1) * rows);
      obs.insert(obs.end(), ref_v.begin() + (size_t)f * rows, ref_v.begin() + (size_t)(f + 1) * rows);
    }
    obs.insert(obs.end(), d->sensordata, d->sensordata + m->nsensordata);
    obs.insert(obs.end(), last.begin(), last.end());
    x.resize(obs.size());
    for (size_t k = 0; k < obs.size(); k++) x[k] = (obs[k] - mean[k]) * scale[k];
    for (size_t l = 0; l < w.size(); l++) {
      int nin = (int)x.size(), nout = (int)b[l].size();
      y = b[l];
      for (int i = 0; i < nout; i++)
        for (int j = 0; j < nin; j++) y[i] += w[l][(size_t)i * nin + j] * x[j];
      if (l + 1 < w.size())
        for (mjtNum& v : y) v = v > 0 ? v : std::expm1(v);
      x.swap(y);
    }
    for (int i = 0; i < na; i++) base[i] = d->ctrl[act[i]] = offset[i] + action_scale[i] * x[i], last[i] = x[i];
    if (frames) {  // the sensors read after these steps measure against the frame the next observation shows
      int g = frame + 2 < frames ? frame + 2 : frames - 1;
      mju_copy3(d->mocap_pos + 3 * mocap, ref_p.data() + 3 * g);
      mju_copy4(d->mocap_quat + 4 * mocap, ref_r.data() + 4 * g);
    }
    frame++;
  }

  void substep(mjData* d) {
    for (size_t i = 0; i < gain.size(); i++) {
      int u = act[i];
      d->ctrl[u] = mju_clip(base[i] + gain[i] * (d->actuator_length[u] - rest[i]) + damp[i] * d->actuator_velocity[u], 0, 1);
    }
  }
};

}  // namespace policy
