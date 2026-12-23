#include "interp/jacobian_math.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>

namespace autobrane {

std::vector<float> softmax_f32(std::span<const float> logits_f32) {
  const std::size_t V = logits_f32.size();
  std::vector<float> probs(V, 0.0f);
  if (V == 0) return probs;
  float mx = -1e30f;
  for (float v : logits_f32) {
    if (std::isfinite(v) && v > mx) mx = v;
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < V; ++i) {
    const float v = std::isfinite(logits_f32[i]) ? logits_f32[i] : mx - 50.0f;
    const float e = std::exp(v - mx);
    probs[i] = e;
    sum += e;
  }
  const float inv = static_cast<float>(1.0 / std::max(sum, 1e-12));
  for (float& p : probs) p *= inv;
  return probs;
}

LogitLensCell analyze_logit_lens_cell(
    int layer, int pos, std::span<const float> logits_f32,
    std::span<const float> final_probs_f32, int top_k,
    std::span<const int32_t> track_tokens,
    const std::function<std::string(int32_t)>& decode_token) {
  LogitLensCell cell;
  cell.layer = layer;
  cell.pos = pos;
  const int V = static_cast<int>(logits_f32.size());
  if (V == 0) return cell;

  const auto probs = softmax_f32(logits_f32);

  double ent = 0.0;
  double kl = 0.0;
  const bool have_final = (final_probs_f32.size() == probs.size());
  for (int i = 0; i < V; ++i) {
    const double p = probs[i];
    if (p > 1e-12) ent -= p * std::log(p);
    if (have_final) {
      const double q = final_probs_f32[i];
      if (q > 1e-12) kl += q * std::log(q / std::max(p, 1e-12));
    }
  }
  cell.entropy = static_cast<float>(ent);
  cell.kl_to_final = static_cast<float>(kl);

  const int k = std::clamp(top_k, 1, std::min(64, V));
  std::vector<int> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits_f32[a] > logits_f32[b]; });
  cell.top_k.reserve(k);
  for (int i = 0; i < k; ++i) {
    const int tid = idx[i];
    cell.top_k.push_back(LogitLensTokenProb{
        tid, decode_token ? decode_token(tid) : std::to_string(tid), probs[tid], logits_f32[tid]});
  }

  for (int32_t tok : track_tokens) {
    if (tok >= 0 && tok < V) {
      const float tl = logits_f32[tok];
      int rank = 1;
      for (int i = 0; i < V; ++i) {
        if (logits_f32[i] > tl) ++rank;
      }
      cell.tracked_probs.push_back(probs[tok]);
      cell.tracked_ranks.push_back(rank);
    } else {
      cell.tracked_probs.push_back(0.0f);
      cell.tracked_ranks.push_back(V);
    }
  }
  return cell;
}

namespace {

// Modified Gram-Schmidt orthonormalization of column vectors Q[r][H].
void orthonormalize(std::vector<std::vector<float>>& basis) {
  for (std::size_t i = 0; i < basis.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      double dot = 0.0;
      for (std::size_t k = 0; k < basis[i].size(); ++k) {
        dot += static_cast<double>(basis[i][k]) * basis[j][k];
      }
      for (std::size_t k = 0; k < basis[i].size(); ++k) {
        basis[i][k] -= static_cast<float>(dot) * basis[j][k];
      }
    }
    double n2 = 0.0;
    for (float v : basis[i]) n2 += static_cast<double>(v) * v;
    const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n2), 1e-12));
    for (float& v : basis[i]) v *= inv;
  }
}

// Pure-C++ symmetric Jacobi eigensolver for small r x r Gram matrices (r <= 32).
// Produces ascending eigenvalues in `evals` and column-major unit eigenvectors in `evecs_cm`,
// matching cusolverDnDsyevd(CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER).
void solve_sym_eig_cpu(const std::vector<double>& G, int r, std::vector<double>& evals,
                       std::vector<double>& evecs_cm) {
  std::vector<double> A = G;
  std::vector<double> Q(static_cast<std::size_t>(r) * r, 0.0);
  for (int i = 0; i < r; ++i) Q[static_cast<std::size_t>(i) * r + i] = 1.0;

  double max_diag = 0.0;
  for (int i = 0; i < r; ++i) max_diag = std::max(max_diag, std::abs(A[static_cast<std::size_t>(i) * r + i]));
  const double tol = std::max(1e-15, 1e-13 * max_diag);
  const int max_iters = std::max(64, 100 * r * r);

  for (int iter = 0; iter < max_iters; ++iter) {
    int p = 0, q = 1;
    double max_off = 0.0;
    for (int i = 0; i < r; ++i) {
      for (int j = i + 1; j < r; ++j) {
        const double v = std::abs(A[static_cast<std::size_t>(i) * r + j]);
        if (v > max_off) {
          max_off = v;
          p = i;
          q = j;
        }
      }
    }
    if (max_off <= tol) break;

    const double app = A[static_cast<std::size_t>(p) * r + p];
    const double aqq = A[static_cast<std::size_t>(q) * r + q];
    const double apq = A[static_cast<std::size_t>(p) * r + q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    A[static_cast<std::size_t>(p) * r + p] = app - t * apq;
    A[static_cast<std::size_t>(q) * r + q] = aqq + t * apq;
    A[static_cast<std::size_t>(p) * r + q] = 0.0;
    A[static_cast<std::size_t>(q) * r + p] = 0.0;

    for (int k = 0; k < r; ++k) {
      if (k == p || k == q) continue;
      const double akp = A[static_cast<std::size_t>(k) * r + p];
      const double akq = A[static_cast<std::size_t>(k) * r + q];
      const double np = c * akp - s * akq;
      const double nq = s * akp + c * akq;
      A[static_cast<std::size_t>(k) * r + p] = A[static_cast<std::size_t>(p) * r + k] = np;
      A[static_cast<std::size_t>(k) * r + q] = A[static_cast<std::size_t>(q) * r + k] = nq;
    }
    for (int k = 0; k < r; ++k) {
      const double qkp = Q[static_cast<std::size_t>(k) * r + p];
      const double qkq = Q[static_cast<std::size_t>(k) * r + q];
      Q[static_cast<std::size_t>(k) * r + p] = c * qkp - s * qkq;
      Q[static_cast<std::size_t>(k) * r + q] = s * qkp + c * qkq;
    }
  }

  std::vector<int> order(static_cast<std::size_t>(r));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return A[static_cast<std::size_t>(a) * r + a] < A[static_cast<std::size_t>(b) * r + b];
  });

  evals.assign(static_cast<std::size_t>(r), 0.0);
  evecs_cm.assign(static_cast<std::size_t>(r) * r, 0.0);
  for (int col = 0; col < r; ++col) {
    const int src = order[static_cast<std::size_t>(col)];
    evals[static_cast<std::size_t>(col)] = A[static_cast<std::size_t>(src) * r + src];
    for (int row = 0; row < r; ++row) {
      evecs_cm[static_cast<std::size_t>(col) * r + row] =
          Q[static_cast<std::size_t>(row) * r + src];
    }
  }
}

}  // namespace

JacobianLensResult solve_jacobian_spectrum_jvp(
    int device_id, int hidden_dim, int src_layer, int dst_layer, int token_pos, int rank,
    int top_k,
    const std::function<std::vector<float>(const std::vector<float>&)>& jvp_eval_fn,
    const std::function<std::vector<LogitLensTokenProb>(const std::vector<float>&, int)>& vocab_decode_fn,
    uint64_t seed) {
  const auto t0 = std::chrono::steady_clock::now();
  const int r = std::clamp(rank, 1, std::min(32, hidden_dim));
  const int H = hidden_dim;

  // 1. Sample an orthonormal random Gaussian probe subspace V = [v_0, ..., v_{r-1}] in R^{H x r}
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::vector<float>> V(r, std::vector<float>(H));
  for (int i = 0; i < r; ++i) {
    for (int j = 0; j < H; ++j) V[i][j] = nd(rng);
  }
  orthonormalize(V);

  // 2. Evaluate Y = J @ V (r central finite-difference JVPs)
  std::vector<std::vector<float>> Y(r);
  for (int i = 0; i < r; ++i) Y[i] = jvp_eval_fn(V[i]);

  // 3. Small r x r Gram matrix G = Y^T Y (row-major) -> cuSOLVER eigendecomposition!
  //    Eigenvalues of G = sigma_i^2; right singular vectors in subspace = V * W; left = Y * W / sigma
  std::vector<double> G(static_cast<std::size_t>(r) * r, 0.0);
  double frob2 = 0.0;
  for (int i = 0; i < r; ++i) {
    for (int j = i; j < r; ++j) {
      double dot = 0.0;
      for (int k = 0; k < H; ++k) dot += static_cast<double>(Y[i][k]) * Y[j][k];
      G[i * r + j] = G[j * r + i] = dot;
      if (i == j) frob2 += dot;
    }
  }

  std::vector<double> evals(r, 0.0);
  std::vector<double> evecs_cm(static_cast<std::size_t>(r) * r, 0.0);

  const bool use_gpu = (device_id >= 0 && cudaSetDevice(device_id) == cudaSuccess);
  if (use_gpu) {
    cusolverDnHandle_t solver = nullptr;
    AB_CUSOLVER_CHECK(cusolverDnCreate(&solver));
    double *d_G = nullptr, *d_W = nullptr, *d_work = nullptr;
    int* d_info = nullptr;
    AB_CUDA_CHECK(cudaMalloc(&d_G, G.size() * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_W, r * sizeof(double)));
    AB_CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    AB_CUDA_CHECK(cudaMemcpy(d_G, G.data(), G.size() * sizeof(double), cudaMemcpyHostToDevice));
    int lwork = 0;
    AB_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, r, d_G, r, d_W, &lwork));
    AB_CUDA_CHECK(cudaMalloc(&d_work, static_cast<std::size_t>(std::max(1, lwork)) * sizeof(double)));
    AB_CUSOLVER_CHECK(cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, r,
                                       d_G, r, d_W, d_work, lwork, d_info));
    AB_CUDA_CHECK(cudaMemcpy(evals.data(), d_W, r * sizeof(double), cudaMemcpyDeviceToHost));
    AB_CUDA_CHECK(cudaMemcpy(evecs_cm.data(), d_G, evecs_cm.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_work);
    cudaFree(d_info);
    cudaFree(d_W);
    cudaFree(d_G);
    cusolverDnDestroy(solver);
  } else {
    cudaGetLastError();  // Clear any cudaSetDevice error on CPU-only hosts.
    solve_sym_eig_cpu(G, r, evals, evecs_cm);
  }

  JacobianLensResult res;
  res.mode = JacobianMode::LayerSpectrum;
  res.src_layer = src_layer;
  res.dst_layer = dst_layer;
  res.token_pos = token_pos;
  // Unbiased Frobenius norm estimator from r orthonormal isotropic probes: sqrt((H/r) * ||Y||_F^2)
  res.frobenius_est = static_cast<float>(std::sqrt(std::max(0.0, frob2 * (static_cast<double>(H) / r))));

  const int depth_span = std::max(1, std::abs(dst_layer - src_layer));
  double sum_s2 = 0.0;
  for (int i = 0; i < r; ++i) sum_s2 += std::max(0.0, evals[i]);

  double h_spec = 0.0;
  res.modes.reserve(r);
  for (int m = 0; m < r; ++m) {
    const int col = r - 1 - m;  // descending
    const double s2 = std::max(0.0, evals[col]);
    const double sigma = std::sqrt(s2);
    if (sum_s2 > 1e-12 && s2 > 1e-12) {
      const double p = s2 / sum_s2;
      h_spec -= p * std::log(p);
    }

    JacobianSingularMode mode;
    mode.index = m;
    mode.sigma = static_cast<float>(sigma);
    mode.lyapunov = static_cast<float>(std::log(std::max(sigma, 1e-8)) / static_cast<double>(depth_span));

    // Reconstruct top-4 right & left singular directions in R^H
    if (m < 4) {
      mode.right_vec.assign(H, 0.0f);
      mode.left_vec.assign(H, 0.0f);
      const double inv_sig = sigma > 1e-8 ? (1.0 / sigma) : 0.0;
      for (int i = 0; i < r; ++i) {
        const double w = evecs_cm[static_cast<std::size_t>(col) * r + i];
        for (int k = 0; k < H; ++k) {
          mode.right_vec[k] += static_cast<float>(w * V[i][k]);
          mode.left_vec[k] += static_cast<float>(w * inv_sig * Y[i][k]);
        }
      }
      if (vocab_decode_fn) {
        mode.input_vocab = vocab_decode_fn(mode.right_vec, top_k);
        mode.output_vocab = vocab_decode_fn(mode.left_vec, top_k);
      }
    }
    res.modes.push_back(std::move(mode));
  }

  res.rank_me = static_cast<float>(std::exp(h_spec));
  res.max_contraction = res.modes.empty() ? 0.0f : res.modes.front().sigma;
  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace autobrane
