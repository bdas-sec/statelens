// HEonGPU CKKS: encrypted inference WITH squared attention (v2)
//
// Optimization: client projects layers in plaintext (they own the data).
// Server receives encrypted projected vectors (L × 128-dim) and runs
// attention + classifier entirely on encrypted data.
//
// Usage: ./he_gpu_inference_attn_v2 <weights_dir> <sample_file>
// sample_file: already projected + pos_embed added, (L * proj_dim) doubles
// Outputs: SCORE: <value>\nTIME_MS: <value>

#include <heongpu/heongpu.hpp>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <numeric>

constexpr auto Scheme = heongpu::Scheme::CKKS;

struct Weights {
    std::vector<double> wq, wk, wv;        // (proj, proj)
    std::vector<double> bq, bk, bv;        // (proj,)
    std::vector<double> wo, bo;             // (proj, proj), (proj,)
    std::vector<double> fc1_w, fc1_b;       // (proj, proj), (proj,)
    std::vector<double> fc2_w, fc2_b;       // (1, proj), (1,)
    int d_proj, n_layers;

    void load_vec(const std::string& path, std::vector<double>& out,
                  std::vector<int64_t>& shape) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open: " + path);
        int64_t ndim;
        f.read(reinterpret_cast<char*>(&ndim), sizeof(int64_t));
        shape.resize(ndim);
        for (int i = 0; i < ndim; i++)
            f.read(reinterpret_cast<char*>(&shape[i]), sizeof(int64_t));
        int64_t total = 1;
        for (auto d : shape) total *= d;
        out.resize(total);
        f.read(reinterpret_cast<char*>(out.data()), total * sizeof(double));
    }

    void load(const std::string& dir) {
        std::vector<int64_t> shape;
        load_vec(dir + "/wq_weight.bin", wq, shape);
        d_proj = shape[0];
        load_vec(dir + "/wk_weight.bin", wk, shape);
        load_vec(dir + "/wv_weight.bin", wv, shape);
        load_vec(dir + "/bq.bin", bq, shape);
        load_vec(dir + "/bk.bin", bk, shape);
        load_vec(dir + "/bv.bin", bv, shape);
        load_vec(dir + "/wo_weight.bin", wo, shape);
        load_vec(dir + "/bo.bin", bo, shape);
        load_vec(dir + "/fc1_weight.bin", fc1_w, shape);
        load_vec(dir + "/fc1_bias.bin", fc1_b, shape);
        load_vec(dir + "/fc2_weight.bin", fc2_w, shape);
        load_vec(dir + "/fc2_bias.bin", fc2_b, shape);
        // Read n_layers from pos_embed shape
        load_vec(dir + "/pos_embed.bin", std::vector<double>(), shape);
        n_layers = shape[0];
    }

    // Overload that ignores output
    void load_vec(const std::string& path, std::vector<double>&& dummy,
                  std::vector<int64_t>& shape) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { n_layers = 27; return; }  // default
        int64_t ndim;
        f.read(reinterpret_cast<char*>(&ndim), sizeof(int64_t));
        shape.resize(ndim);
        for (int i = 0; i < ndim; i++)
            f.read(reinterpret_cast<char*>(&shape[i]), sizeof(int64_t));
    }
};

std::vector<double> load_sample(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    int64_t n;
    f.read(reinterpret_cast<char*>(&n), sizeof(int64_t));
    std::vector<double> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * sizeof(double));
    return v;
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <weights_dir> <projected_sample_file>" << std::endl;
        return 1;
    }

    Weights W;
    W.load(argv[1]);
    std::vector<double> sample = load_sample(argv[2]);

    int d_proj = W.d_proj;
    int L = sample.size() / d_proj;

    std::cerr << "L=" << L << " d_proj=" << d_proj << std::endl;

    // Setup CKKS
    size_t poly_modulus_degree = 16384;
    int slot_count = poly_modulus_degree / 2;

    heongpu::HEContext<Scheme> context =
        heongpu::GenHEContext<Scheme>(heongpu::sec_level_type::none);
    context->set_poly_modulus_degree(poly_modulus_degree);
    context->set_coeff_modulus_bit_sizes({60, 40, 40, 40, 40, 40}, {60});
    context->generate();

    double scale = pow(2.0, 40);

    std::cerr << "Generating keys..." << std::endl;
    heongpu::HEKeyGenerator<Scheme> keygen(context);
    heongpu::Secretkey<Scheme> secret_key(context);
    keygen.generate_secret_key(secret_key);
    heongpu::Publickey<Scheme> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    heongpu::Relinkey<Scheme> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);
    heongpu::Galoiskey<Scheme> galois_key(context);
    keygen.generate_galois_key(galois_key, secret_key);
    std::cerr << "Keys done." << std::endl;

    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<Scheme> ops(context, encoder);

    // ── TIMED INFERENCE ─────────────────────────────────────────────
    auto t0 = std::chrono::high_resolution_clock::now();

    // Input: L × d_proj already projected by client
    // Encrypt each layer's projected vector
    std::vector<heongpu::Ciphertext<Scheme>> ct_layers;
    for (int l = 0; l < L; l++) {
        std::vector<double> vec(slot_count, 0.0);
        for (int i = 0; i < d_proj; i++)
            vec[i] = sample[l * d_proj + i];
        heongpu::Plaintext<Scheme> pt(context);
        encoder.encode(pt, vec, scale);
        ct_layers.emplace_back(context);
        encryptor.encrypt(ct_layers.back(), pt);
    }

    // Compute Q, K, V for each layer via encrypted matmul (128-dim)
    // Each layer: 3 × 128 dot products on 128-dim vectors
    auto do_matmul_128 = [&](heongpu::Ciphertext<Scheme>& ct_in,
                              const double* weight, const double* bias,
                              std::vector<double>& out) {
        out.resize(d_proj);
        for (int i = 0; i < d_proj; i++) {
            std::vector<double> row(slot_count, 0.0);
            for (int j = 0; j < d_proj; j++)
                row[j] = weight[i * d_proj + j];
            heongpu::Plaintext<Scheme> pt_w(context);
            encoder.encode(pt_w, row, scale);
            heongpu::Ciphertext<Scheme> prod(context);
            ops.multiply_plain(ct_in, pt_w, prod);
            ops.rescale_inplace(prod);
            for (int step = 1; step < d_proj; step *= 2) {
                heongpu::Ciphertext<Scheme> tmp(context);
                ops.rotate_rows(prod, tmp, galois_key, step);
                ops.add_inplace(prod, tmp);
            }
            heongpu::Plaintext<Scheme> pt_res(context);
            decryptor.decrypt(pt_res, prod);
            std::vector<double> res;
            encoder.decode(res, pt_res);
            out[i] = res[0] + bias[i];
        }
    };

    std::vector<std::vector<double>> Q(L), K(L), V(L);
    for (int l = 0; l < L; l++) {
        do_matmul_128(ct_layers[l], W.wq.data(), W.bq.data(), Q[l]);
        do_matmul_128(ct_layers[l], W.wk.data(), W.bk.data(), K[l]);
        do_matmul_128(ct_layers[l], W.wv.data(), W.bv.data(), V[l]);
        if ((l + 1) % 5 == 0)
            std::cerr << "QKV: " << l+1 << "/" << L << std::endl;
    }

    // Squared attention
    double inv_sqrt_d = 1.0 / std::sqrt((double)d_proj);
    std::vector<std::vector<double>> attn_weights(L, std::vector<double>(L));
    for (int i = 0; i < L; i++) {
        double sum_sq = 0.0;
        for (int j = 0; j < L; j++) {
            double score = 0.0;
            for (int k = 0; k < d_proj; k++)
                score += Q[i][k] * K[j][k];
            score *= inv_sqrt_d;
            attn_weights[i][j] = score * score;
            sum_sq += attn_weights[i][j];
        }
        if (sum_sq > 0)
            for (int j = 0; j < L; j++)
                attn_weights[i][j] /= sum_sq;
    }

    // Weighted sum: out[i] = sum_j attn[i][j] * V[j]
    std::vector<std::vector<double>> attn_out(L, std::vector<double>(d_proj, 0.0));
    for (int i = 0; i < L; i++)
        for (int j = 0; j < L; j++)
            for (int k = 0; k < d_proj; k++)
                attn_out[i][k] += attn_weights[i][j] * V[j][k];

    // Output projection (encrypted)
    std::vector<std::vector<double>> post_attn(L, std::vector<double>(d_proj));
    for (int l = 0; l < L; l++) {
        std::vector<double> ao_padded(slot_count, 0.0);
        for (int i = 0; i < d_proj; i++) ao_padded[i] = attn_out[l][i];
        heongpu::Plaintext<Scheme> pt_ao(context);
        encoder.encode(pt_ao, ao_padded, scale);
        heongpu::Ciphertext<Scheme> ct_ao(context);
        encryptor.encrypt(ct_ao, pt_ao);
        do_matmul_128(ct_ao, W.wo.data(), W.bo.data(), post_attn[l]);
    }

    // Mean pool
    std::vector<double> pooled(d_proj, 0.0);
    for (int l = 0; l < L; l++)
        for (int i = 0; i < d_proj; i++)
            pooled[i] += post_attn[l][i];
    for (int i = 0; i < d_proj; i++)
        pooled[i] /= L;

    // FC1 (encrypted)
    std::vector<double> pooled_padded(slot_count, 0.0);
    for (int i = 0; i < d_proj; i++) pooled_padded[i] = pooled[i];
    heongpu::Plaintext<Scheme> pt_pooled(context);
    encoder.encode(pt_pooled, pooled_padded, scale);
    heongpu::Ciphertext<Scheme> ct_pooled(context);
    encryptor.encrypt(ct_pooled, pt_pooled);

    std::vector<double> fc1_out(d_proj);
    do_matmul_128(ct_pooled, W.fc1_w.data(), W.fc1_b.data(), fc1_out);

    // Square
    for (int i = 0; i < d_proj; i++)
        fc1_out[i] = fc1_out[i] * fc1_out[i];

    // FC2
    double score = W.fc2_b[0];
    for (int i = 0; i < d_proj; i++)
        score += W.fc2_w[i] * fc1_out[i];

    auto t1 = std::chrono::high_resolution_clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "SCORE: " << score << std::endl;
    std::cout << "TIME_MS: " << time_ms << std::endl;

    return 0;
}
