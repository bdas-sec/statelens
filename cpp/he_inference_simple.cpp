// HEonGPU CKKS: single-sample encrypted inference
// Usage: ./he_gpu_inference_full <weights_dir> <sample_file>
// Outputs: SCORE: <value>\nTIME_MS: <value>

#include <heongpu/heongpu.hpp>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstring>

constexpr auto Scheme = heongpu::Scheme::CKKS;

struct Weights {
    std::vector<double> fc0_w, fc0_b;  // (128, 3072), (128,)
    std::vector<double> fc1_w, fc1_b;  // (128, 128), (128,)
    std::vector<double> fc2_w, fc2_b;  // (1, 128), (1,)
    std::vector<double> norm_mean, norm_std;  // (3072,), (3072,)
    int d_in, d_proj;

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
        load_vec(dir + "/fc0_weight.bin", fc0_w, shape);
        d_proj = shape[0]; d_in = shape[1];
        load_vec(dir + "/fc0_bias.bin", fc0_b, shape);
        load_vec(dir + "/fc1_weight.bin", fc1_w, shape);
        load_vec(dir + "/fc1_bias.bin", fc1_b, shape);
        load_vec(dir + "/fc2_weight.bin", fc2_w, shape);
        load_vec(dir + "/fc2_bias.bin", fc2_b, shape);
        load_vec(dir + "/norm_mean.bin", norm_mean, shape);
        load_vec(dir + "/norm_std.bin", norm_std, shape);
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
                  << " <weights_dir> <sample_file>" << std::endl;
        return 1;
    }

    // Load weights and sample
    Weights W;
    W.load(argv[1]);
    std::vector<double> sample = load_sample(argv[2]);

    int d_in = W.d_in;
    int d_proj = W.d_proj;

    // Setup CKKS
    size_t poly_modulus_degree = 16384;
    int slot_count = poly_modulus_degree / 2;

    heongpu::HEContext<Scheme> context =
        heongpu::GenHEContext<Scheme>(heongpu::sec_level_type::none);
    context->set_poly_modulus_degree(poly_modulus_degree);
    context->set_coeff_modulus_bit_sizes({60, 40, 40, 40, 40, 40}, {60});
    context->generate();

    double scale = pow(2.0, 40);

    // Keys
    heongpu::HEKeyGenerator<Scheme> keygen(context);
    heongpu::Secretkey<Scheme> secret_key(context);
    keygen.generate_secret_key(secret_key);
    heongpu::Publickey<Scheme> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    heongpu::Relinkey<Scheme> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);
    heongpu::Galoiskey<Scheme> galois_key(context);
    keygen.generate_galois_key(galois_key, secret_key);

    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<Scheme> ops(context, encoder);

    // Pad sample to slot_count
    std::vector<double> padded(slot_count, 0.0);
    for (int i = 0; i < d_in && i < slot_count; i++)
        padded[i] = sample[i];

    // Encrypt input
    heongpu::Plaintext<Scheme> pt_in(context);
    encoder.encode(pt_in, padded, scale);
    heongpu::Ciphertext<Scheme> ct_in(context);
    encryptor.encrypt(ct_in, pt_in);

    // ── TIMED INFERENCE ─────────────────────────────────────────────
    auto t0 = std::chrono::high_resolution_clock::now();

    // fc0: d_in -> d_proj (128 dot products)
    std::vector<double> fc0_out(d_proj, 0.0);
    for (int i = 0; i < d_proj; i++) {
        std::vector<double> row(slot_count, 0.0);
        for (int j = 0; j < d_in; j++)
            row[j] = W.fc0_w[i * d_in + j];

        heongpu::Plaintext<Scheme> pt_w(context);
        encoder.encode(pt_w, row, scale);
        heongpu::Ciphertext<Scheme> prod(context);
        ops.multiply_plain(ct_in, pt_w, prod);
        ops.rescale_inplace(prod);

        for (int step = 1; step < d_in; step *= 2) {
            heongpu::Ciphertext<Scheme> tmp(context);
            ops.rotate_rows(prod, tmp, galois_key, step);
            ops.add_inplace(prod, tmp);
        }

        heongpu::Plaintext<Scheme> pt_res(context);
        decryptor.decrypt(pt_res, prod);
        std::vector<double> res;
        encoder.decode(res, pt_res);
        fc0_out[i] = res[0] + W.fc0_b[i];
    }

    // Re-encrypt fc0 output as packed vector
    std::vector<double> fc0_padded(slot_count, 0.0);
    for (int i = 0; i < d_proj; i++) fc0_padded[i] = fc0_out[i];
    heongpu::Plaintext<Scheme> pt_fc0(context);
    encoder.encode(pt_fc0, fc0_padded, scale);
    heongpu::Ciphertext<Scheme> ct_fc0(context);
    encryptor.encrypt(ct_fc0, pt_fc0);

    // fc1: d_proj -> d_proj
    std::vector<double> fc1_out(d_proj, 0.0);
    for (int i = 0; i < d_proj; i++) {
        std::vector<double> row(slot_count, 0.0);
        for (int j = 0; j < d_proj; j++)
            row[j] = W.fc1_w[i * d_proj + j];

        heongpu::Plaintext<Scheme> pt_w(context);
        encoder.encode(pt_w, row, scale);
        heongpu::Ciphertext<Scheme> prod(context);
        ops.multiply_plain(ct_fc0, pt_w, prod);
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
        fc1_out[i] = res[0] + W.fc1_b[i];
    }

    // Square activation
    std::vector<double> sq_out(d_proj);
    for (int i = 0; i < d_proj; i++)
        sq_out[i] = fc1_out[i] * fc1_out[i];

    // fc2: d_proj -> 1
    double score = W.fc2_b[0];
    for (int i = 0; i < d_proj; i++)
        score += W.fc2_w[i] * sq_out[i];

    auto t1 = std::chrono::high_resolution_clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "SCORE: " << score << std::endl;
    std::cout << "TIME_MS: " << time_ms << std::endl;

    return 0;
}
