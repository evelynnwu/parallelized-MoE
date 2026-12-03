#include "dataio.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>

static MoEConfig loadConfig(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open %s (run sequential_moe.py --out <dir> first)\n", path.c_str());
        exit(1);
    }
    MoEConfig cfg;
    std::string key, value;
    while (in >> key >> value) {
        if (key == "N") cfg.N = std::stoi(value);
        else if (key == "d_model") cfg.d_model = std::stoi(value);
        else if (key == "d_ff") cfg.d_ff = std::stoi(value);
        else if (key == "E") cfg.E = std::stoi(value);
        else if (key == "cap") cfg.cap = std::stoi(value);
        else if (key == "C") cfg.C = std::stof(value);
        // other keys (seed, k_hot, s) are informational
    }
    if (cfg.N <= 0 || cfg.d_model <= 0 || cfg.d_ff <= 0 || cfg.E <= 0 || cfg.cap <= 0) {
        fprintf(stderr, "%s is missing N, d_model, d_ff, E, or cap\n", path.c_str());
        exit(1);
    }
    return cfg;
}

// Reads exactly `count` elements of T. A size mismatch almost always means
// config.txt and the .bin files came from different runs.
template <typename T>
static std::vector<T> loadBin(const std::string& dir, const char* name, size_t count) {
    std::string path = dir + "/" + name;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    size_t bytes = (size_t)in.tellg();
    if (bytes != count * sizeof(T)) {
        fprintf(stderr, "%s is %zu bytes, expected %zu (%zu elements x %zu bytes)\n",
                path.c_str(), bytes, count * sizeof(T), count, sizeof(T));
        exit(1);
    }
    std::vector<T> v(count);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), bytes);
    return v;
}

MoEData loadMoEData(const std::string& dir) {
    MoEData d;
    d.cfg = loadConfig(dir + "/config.txt");
    const size_t N = d.cfg.N, D = d.cfg.d_model, F = d.cfg.d_ff, E = d.cfg.E;

    d.x = loadBin<uint16_t>(dir, "x.bin", N * D);
    d.Wg = loadBin<float>(dir, "Wg.bin", D * E);
    d.b = loadBin<float>(dir, "b.bin", E);
    d.W1 = loadBin<uint16_t>(dir, "W1.bin", E * D * F);
    d.W2 = loadBin<uint16_t>(dir, "W2.bin", E * F * D);
    d.indices = loadBin<int32_t>(dir, "indices.bin", N);
    d.weights = loadBin<float>(dir, "weights.bin", N);
    d.y = loadBin<float>(dir, "y.bin", N * D);
    return d;
}
