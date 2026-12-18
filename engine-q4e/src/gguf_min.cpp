#include "gguf_min.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace q4e {

void GgufMin::Map::reset() noexcept {
    if (base && base != MAP_FAILED && size) munmap(base, size);
    if (fd >= 0) close(fd);
    base = nullptr;
    size = 0;
    fd = -1;
}
GgufMin::Map::~Map() { reset(); }
GgufMin::Map& GgufMin::Map::operator=(Map&& o) noexcept {
    if (this != &o) {
        reset();
        base = o.base;
        size = o.size;
        fd = o.fd;
        o.base = nullptr;
        o.size = 0;
        o.fd = -1;
    }
    return *this;
}
void GgufMin::OwnedDeleter::operator()(uint8_t* p) const noexcept { std::free(p); }

GgufMin::OwnedPtr GgufMin::alloc_owned(size_t bytes) {
    void* p = nullptr;
    const size_t n = bytes ? bytes : 1;
    if (posix_memalign(&p, 64, n) != 0 || !p)
        throw std::runtime_error("gguf_min: out of memory allocating " + std::to_string(bytes) + " bytes");
    return OwnedPtr(static_cast<uint8_t*>(p));
}

GgufMin::Map GgufMin::map_ro(const std::string& path) {
    Map m;
    m.fd = open(path.c_str(), O_RDONLY);
    if (m.fd < 0) throw std::runtime_error("gguf_min: cannot open " + path);
    struct stat st{};
    if (fstat(m.fd, &st) != 0) {
        m.reset();
        throw std::runtime_error("gguf_min: cannot stat " + path);
    }
    if (!S_ISREG(st.st_mode)) {
        m.reset();
        throw std::runtime_error("gguf_min: not a regular file: " + path);
    }
    if (st.st_size <= 0) {
        m.reset();
        throw std::runtime_error("gguf_min: empty file: " + path);
    }
    if ((uint64_t)st.st_size > (uint64_t)std::numeric_limits<size_t>::max()) {
        m.reset();
        throw std::runtime_error("gguf_min: file too large to map: " + path);
    }
    m.size = (size_t)st.st_size;
    void* p = mmap(nullptr, m.size, PROT_READ, MAP_SHARED, m.fd, 0);
    if (p == MAP_FAILED) {
        m.reset();
        throw std::runtime_error("gguf_min: cannot map " + path);
    }
    m.base = p;
    return m;
}

GTypeInfo gtype_info(uint32_t t) {
    switch (t) {
        case G_F32: return {1, 4};
        case G_F16: return {1, 2};
        case G_BF16: return {1, 2};
        case G_I32: return {1, 4};
        case G_Q4_0: return {32, 18};
        case G_Q5_0: return {32, 22};   // ggml-org's PLE table
        case G_Q5_1: return {32, 24};   // Unsloth's UD-Q5_K_XL PLE table
        case G_IQ3_S: return {256, 110};   // Unsloth's UD-Q3_K_XL gate/up experts (layers 0-23)
        case G_IQ4_XS: return {256, 136};   // and layers 24-39
        case G_Q8_0: return {32, 34};
        case G_Q4_K: return {256, 144};
        case G_Q5_K: return {256, 176};
        case G_Q6_K: return {256, 210};
        case G_IQ4_NL: return {32, 18};
        case G_IQ2_XXS: return {256, 66};
        case G_IQ2_XS: return {256, 74};
        case G_IQ3_XXS: return {256, 98};
        case G_IQ2_S: return {256, 82};
        case G_IQ1_M: return {256, 56};
        case G_NVFP4: return {64, 36};
    }
    throw std::runtime_error("gguf_min: tensor type " + std::to_string(t) + " is not known here");
}

size_t GTensor::row_bytes() const {
    const GTypeInfo ti = gtype_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
uint64_t mul_u64(uint64_t a, uint64_t b, const std::string& what) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::runtime_error("gguf_min: size overflow (" + what + ")");
    return a * b;
}
uint64_t add_u64(uint64_t a, uint64_t b, const std::string& what) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::runtime_error("gguf_min: offset overflow (" + what + ")");
    return a + b;
}
size_t to_size(uint64_t v, const std::string& what) {
    if (v > (uint64_t)std::numeric_limits<size_t>::max())
        throw std::runtime_error("gguf_min: size too large (" + what + ")");
    return (size_t)v;
}
uint64_t parse_u64_strict(const std::string& tok, const std::string& what) {
    if (tok.empty()) throw std::runtime_error("gguf_min: " + what + ": empty integer");
    uint64_t v = 0;
    for (char c : tok) {
        if (c < '0' || c > '9') throw std::runtime_error("gguf_min: " + what + ": invalid integer '" + tok + "'");
        const uint64_t d = (uint64_t)(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
            throw std::runtime_error("gguf_min: " + what + ": integer overflow '" + tok + "'");
        v = v * 10 + d;
    }
    return v;
}
int64_t parse_i64_strict(const std::string& tok, const std::string& what) {
    if (tok.empty()) throw std::runtime_error("gguf_min: " + what + ": empty integer");
    size_t i = 0;
    bool neg = false;
    if (tok[0] == '+' || tok[0] == '-') {
        neg = tok[0] == '-';
        i = 1;
    }
    if (i >= tok.size()) throw std::runtime_error("gguf_min: " + what + ": invalid integer '" + tok + "'");
    uint64_t v = 0;
    for (; i < tok.size(); ++i) {
        const char c = tok[i];
        if (c < '0' || c > '9') throw std::runtime_error("gguf_min: " + what + ": invalid integer '" + tok + "'");
        const uint64_t d = (uint64_t)(c - '0');
        if (v > ((uint64_t)std::numeric_limits<int64_t>::max() + (neg ? 1ull : 0ull) - d) / 10)
            throw std::runtime_error("gguf_min: " + what + ": integer overflow '" + tok + "'");
        v = v * 10 + d;
    }
    if (neg) {
        if (v > (uint64_t)std::numeric_limits<int64_t>::max() + 1ull)
            throw std::runtime_error("gguf_min: " + what + ": integer overflow '" + tok + "'");
        if (v == (uint64_t)std::numeric_limits<int64_t>::max() + 1ull) return std::numeric_limits<int64_t>::min();
        return -(int64_t)v;
    }
    if (v > (uint64_t)std::numeric_limits<int64_t>::max())
        throw std::runtime_error("gguf_min: " + what + ": integer overflow '" + tok + "'");
    return (int64_t)v;
}

struct Rd {
    const uint8_t* p;
    const uint8_t* end;
    size_t rem() const { return (size_t)(end - p); }
    template <class T> T get() {
        if (rem() < sizeof(T)) throw std::runtime_error("gguf_min: header runs past the file");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    void skip_bytes(uint64_t n) {
        if (n > (uint64_t)rem()) throw std::runtime_error("gguf_min: metadata runs past the file");
        p += (size_t)n;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t)rem()) throw std::runtime_error("gguf_min: string runs past the file");
        std::string s((const char*) p, (size_t) n);
        p += (size_t)n;
        return s;
    }
    void skip_str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t)rem()) throw std::runtime_error("gguf_min: string runs past the file");
        p += (size_t)n;
    }
};
// GGUF value types
enum { V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 };
int scalar_bytes(uint32_t t) {
    switch (t) {
        case V_U8: case V_I8: case V_BOOL: return 1;
        case V_U16: case V_I16: return 2;
        case V_U32: case V_I32: case V_F32: return 4;
        case V_U64: case V_I64: case V_F64: return 8;
    }
    return 0;
}
bool is_float(uint32_t t) { return t == V_F32 || t == V_F64; }
uint64_t read_uint(Rd& r, uint32_t t) {
    switch (t) {
        case V_U8: return r.get<uint8_t>();
        case V_I8: return (uint64_t) (int64_t) r.get<int8_t>();
        case V_BOOL: return r.get<uint8_t>();
        case V_U16: return r.get<uint16_t>();
        case V_I16: return (uint64_t) (int64_t) r.get<int16_t>();
        case V_U32: return r.get<uint32_t>();
        case V_I32: return (uint64_t) (int64_t) r.get<int32_t>();
        case V_U64: return r.get<uint64_t>();
        case V_I64: return (uint64_t) r.get<int64_t>();
    }
    throw std::runtime_error("gguf_min: not an integer type");
}
double read_float(Rd& r, uint32_t t) { return t == V_F32 ? (double) r.get<float>() : r.get<double>(); }
}  // namespace

GgufMin::GgufMin(const std::string& first) {
    load(first, true);
    // the other shards: "...-00001-of-0000M.gguf" -> "-0000k-of-0000M"
    const size_t at = first.rfind("-00001-of-");
    if (at != std::string::npos) {
        if (first.size() < at + 15)
            throw std::runtime_error("gguf_min: malformed shard name: " + first);
        int n = 0;
        try {
            n = std::stoi(first.substr(at + 10, 5));
        } catch (const std::exception& e) {
            throw std::runtime_error("gguf_min: malformed shard count in " + first + " (" + e.what() + ")");
        }
        if (n < 1) throw std::runtime_error("gguf_min: malformed shard count in " + first);
        for (int k = 2; k <= n; ++k) {
            char num[16];
            std::snprintf(num, sizeof num, "%05d", k);
            std::string p = first;
            p.replace(at + 1, 5, num);
            load(p, false);
        }
    }
    // Q4E_EXTRA_GGUF: one more file, for the tensors the model lacks (ggml-org ships the MTP layer as mtp-Qwen4-35B-A3B-*.gguf)
    if (const char* x = std::getenv("Q4E_EXTRA_GGUF")) load(x, false, true);
}

GgufMin::~GgufMin() = default;

void GgufMin::load(const std::string& path, bool meta, bool extra) {
    Map m = map_ro(path);
    const uint8_t* base = (const uint8_t*) m.base;
    const size_t fsize = m.size;
    maps_.push_back(std::move(m));   // RAII: unmapped/closed even if parsing throws
    Rd r{base, base + fsize};
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf_min: not a GGUF file: " + path);
    const uint32_t ver = r.get<uint32_t>();
    if (ver < 2) throw std::runtime_error("gguf_min: GGUF version 1");
    const uint64_t n_t = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t k = 0; k < n_kv; ++k) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == V_STR) {
            if (meta) {
                std::string v = r.str();
                strs_[key] = std::move(v);
            } else {
                r.skip_str();
            }
        } else if (t == V_ARR) {
            const uint32_t at = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (at == V_STR) {
                // every string needs at least its 8-byte length; bound n before looping/allocating
                if (n > (uint64_t)r.rem() / 8)
                    throw std::runtime_error("gguf_min: string array " + key + " runs past the file");
                if (meta) {
                    std::vector<std::string> v;
                    v.reserve((size_t)n);
                    for (uint64_t i = 0; i < n; ++i) v.push_back(r.str());
                    sarr_[key] = std::move(v);
                } else {
                    for (uint64_t i = 0; i < n; ++i) r.skip_str();
                }
            } else if (is_float(at)) {
                const uint64_t fb = at == V_F32 ? 4 : 8;
                if (n > (uint64_t)r.rem() / fb)
                    throw std::runtime_error("gguf_min: float array " + key + " runs past the file");
                if (meta) {
                    std::vector<double> v((size_t)n);
                    for (uint64_t i = 0; i < n; ++i) v[(size_t)i] = read_float(r, at);
                    farr_[key] = std::move(v);
                } else {
                    r.skip_bytes(n * fb);
                }
            } else if (const int sb = scalar_bytes(at); sb != 0) {
                if (n > (uint64_t)r.rem() / (uint64_t)sb)
                    throw std::runtime_error("gguf_min: array " + key + " runs past the file");
                if (meta) {
                    std::vector<uint64_t> v((size_t)n);
                    for (uint64_t i = 0; i < n; ++i) v[(size_t)i] = read_uint(r, at);
                    uarr_[key] = std::move(v);
                } else {
                    r.skip_bytes(n * (uint64_t)sb);
                }
            } else {
                throw std::runtime_error("gguf_min: nested array in " + key);
            }
        } else if (is_float(t)) {
            const double v = read_float(r, t);
            if (meta) floats_[key] = v;
        } else {
            const uint64_t v = read_uint(r, t);
            if (meta) ints_[key] = (int64_t) v;
            if (key == "general.alignment") alignment = v;
        }
    }
    if (alignment == 0 || alignment > (1ull << 30))
        throw std::runtime_error("gguf_min: invalid general.alignment " + std::to_string(alignment) + " in " + path);
    std::vector<GTensor> ts;
    std::vector<uint64_t> offs;
    std::set<std::string> seen_in_file;
    ts.reserve((size_t)std::min<uint64_t>(n_t, std::min<uint64_t>((uint64_t)r.rem() / 32, 1u << 20)));
    for (uint64_t k = 0; k < n_t; ++k) {
        GTensor x;
        x.name = r.str();
        if (x.name.empty()) throw std::runtime_error("gguf_min: empty tensor name in " + path);
        if (!seen_in_file.insert(x.name).second)
            throw std::runtime_error("gguf_min: duplicate tensor name " + x.name + " in " + path);
        const uint32_t nd = r.get<uint32_t>();
        if (nd == 0 || nd > 4)
            throw std::runtime_error("gguf_min: tensor " + x.name + " has invalid n_dims " + std::to_string(nd));
        x.n_dims = (int) nd;
        for (int d = 0; d < x.n_dims; ++d) {
            const uint64_t dv = r.get<uint64_t>();
            if (dv == 0 || dv > (uint64_t)std::numeric_limits<int64_t>::max())
                throw std::runtime_error("gguf_min: tensor " + x.name + " has invalid dimension");
            x.ne[d] = (int64_t) dv;
        }
        x.type = r.get<uint32_t>();
        const uint64_t off = r.get<uint64_t>();
        const GTypeInfo ti = gtype_info(x.type);
        if (x.ne[0] % ti.block)
            throw std::runtime_error("gguf_min: tensor " + x.name + " ne0 " + std::to_string(x.ne[0]) + " is not a multiple of block " +
                                     std::to_string(ti.block));
        uint64_t elems = 1;
        for (int d = 0; d < 4; ++d) elems = mul_u64(elems, (uint64_t)x.ne[d], "tensor " + x.name + " elements");
        if (elems % (uint64_t)ti.block)
            throw std::runtime_error("gguf_min: tensor " + x.name + " element count is not whole blocks");
        const uint64_t nbytes = mul_u64(elems / (uint64_t)ti.block, (uint64_t)ti.bytes, "tensor " + x.name + " bytes");
        x.nbytes = to_size(nbytes, "tensor " + x.name + " bytes");
        offs.push_back(off);
        ts.push_back(std::move(x));
    }
    const uint64_t hdr = (uint64_t) (r.p - base);
    const uint64_t aligned = add_u64(hdr, alignment - 1, "header alignment");
    const uint64_t data0 = aligned - (aligned % alignment);
    if (!ts.empty() && data0 > (uint64_t)fsize)
        throw std::runtime_error("gguf_min: aligned data start past the file: " + path);
    std::vector<uint64_t> starts(ts.size()), ends(ts.size());
    for (size_t k = 0; k < ts.size(); ++k) {
        const uint64_t start = add_u64(data0, offs[k], "tensor " + ts[k].name + " offset");
        const uint64_t end = add_u64(start, (uint64_t)ts[k].nbytes, "tensor " + ts[k].name + " bounds");
        if (end > (uint64_t)fsize)
            throw std::runtime_error("gguf_min: tensor " + ts[k].name + " runs past " + path);
        starts[k] = start;
        ends[k] = end;
    }
    // Q4E_MTP_BLOB=file (7 Dec): the MTP layer's bytes (blk.40.*, one run of the first shard, [lo, hi): up to the next tensor or the
    // file's end) read from that file instead, as graft_mtp.py of unsloth/Qwen4-35B-A3B-GGUF patches them in place: the same header
    // and offsets, only the run's bytes new (the Qwen4 MTP update of 7 Dec without a 24.7 GB copy of the shard)
    const char* mb = meta ? std::getenv("Q4E_MTP_BLOB") : nullptr;
    const uint8_t* blob = nullptr;
    uint64_t lo = 0, hi = 0;
    if (mb && *mb) {
        uint64_t a = UINT64_MAX, b = 0, nx = UINT64_MAX;
        int n40 = 0;
        for (size_t k = 0; k < ts.size(); ++k)
            if (ts[k].name.rfind("blk.40.", 0) == 0) a = std::min(a, offs[k]), b = std::max(b, offs[k]), ++n40;
        if (!n40) throw std::runtime_error("gguf_min: Q4E_MTP_BLOB but no blk.40 tensors in " + path);
        for (size_t k = 0; k < ts.size(); ++k)
            if (ts[k].name.rfind("blk.40.", 0) != 0) {
                if (offs[k] > a && offs[k] < b) throw std::runtime_error("gguf_min: blk.40 is not one run in " + path);
                if (offs[k] > b) nx = std::min(nx, offs[k]);
            }
        const uint64_t lo64 = add_u64(data0, a, "MTP run start");
        const uint64_t hi64 = nx == UINT64_MAX ? (uint64_t)fsize : add_u64(data0, nx, "MTP run end");
        if (lo64 > hi64 || hi64 > (uint64_t)fsize)
            throw std::runtime_error("gguf_min: MTP run bounds past the file: " + path);
        for (size_t k = 0; k < ts.size(); ++k)
            if (ts[k].name.rfind("blk.40.", 0) == 0 && (starts[k] < lo64 || ends[k] > hi64))
                throw std::runtime_error("gguf_min: tensor " + ts[k].name + " runs past the MTP run");
        Map bm = map_ro(mb);
        if ((uint64_t)bm.size != hi64 - lo64)
            throw std::runtime_error(std::string("gguf_min: ") + mb + " holds " + std::to_string(bm.size) + " bytes, the MTP run " +
                                     std::to_string(hi64 - lo64));
        blob = (const uint8_t*) bm.base;
        lo = lo64;
        hi = hi64;
        maps_.push_back(std::move(bm));
        std::fprintf(stderr, "q4e: the MTP layer (%d tensors, bytes %zu .. %zu, %.1f MB) from %s\n", n40, (size_t)lo, (size_t)hi,
                     (hi - lo) / 1e6, mb);
    }
    for (size_t k = 0; k < ts.size(); ++k) {
        GTensor& x = ts[k];
        if (blob && x.name.rfind("blk.40.", 0) == 0)
            x.data = blob + (size_t)(starts[k] - lo);
        else
            x.data = base + (size_t)starts[k];
        if (extra) {
            if (tensors_.count(x.name)) continue;   // an extra GGUF never overrides the model
        } else if (tensors_.count(x.name)) {
            throw std::runtime_error("gguf_min: duplicate tensor name " + x.name + " across files: " + path);
        }
        tensors_[x.name] = x;
    }
}

// Strata's native MTP pack: dense.txt names the dense tensors (f32, bf16, q8_0) of dense.bin with rows, cols and byte
// ranges; experts.txt gives experts.bin's per-expert blobs ([gate rows | up rows | down rows], the GGUF block layouts).
// The tensors enter under the blk.40.* names load_layer reads; the fused nextn.eh_proj is made from fc_embedding and
// fc_hidden (each row the two Q8_0 rows one after the other), and the two router rows become F32.
void GgufMin::load_mtp_pack(const std::string& dir) {
    auto map_file = [&](const std::string& path) -> std::pair<const uint8_t*, size_t> {
        Map m = map_ro(path);
        const uint8_t* b = (const uint8_t*) m.base;
        const size_t sz = m.size;
        maps_.push_back(std::move(m));
        return {b, sz};
    };
    auto kind_type = [](const std::string& k) -> uint32_t {
        if (k == "f32") return G_F32;
        if (k == "bf16") return G_BF16;
        if (k == "q8_0") return G_Q8_0;
        if (k == "f16")
            throw std::runtime_error("gguf_min: MTP pack tensor kind f16 is not supported by the MTP loader "
                                     "(supported kinds: f32, bf16, q8_0; the MTP decode path has no F16 kernel)");
        throw std::runtime_error("gguf_min: unknown MTP pack tensor kind " + k);
    };
    struct Entry { std::string kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::ifstream df(dir + "/dense.txt");
    if (!df) throw std::runtime_error("gguf_min: cannot open " + dir + "/dense.txt");
    std::map<std::string, Entry> dent;
    {
        std::string line;
        size_t lineno = 0;
        while (std::getline(df, line)) {
            ++lineno;
            std::istringstream is(line);
            std::vector<std::string> tok;
            for (std::string s; is >> s;) tok.push_back(std::move(s));
            if (tok.empty() || tok[0][0] == '#') continue;
            if (tok.size() != 6)
                throw std::runtime_error("gguf_min: MTP pack dense.txt:" + std::to_string(lineno) + ": expected 6 fields (name kind rows cols off bytes), got " +
                                         std::to_string(tok.size()));
            Entry e;
            const std::string what = "dense.txt:" + std::to_string(lineno) + " (" + tok[0] + ")";
            e.rows = parse_i64_strict(tok[2], what + " rows");
            e.cols = parse_i64_strict(tok[3], what + " cols");
            e.off = parse_u64_strict(tok[4], what + " off");
            e.bytes = parse_u64_strict(tok[5], what + " bytes");
            if (e.rows <= 0 || e.cols <= 0)
                throw std::runtime_error("gguf_min: MTP pack " + what + ": rows/cols must be positive");
            if (e.bytes == 0)
                throw std::runtime_error("gguf_min: MTP pack " + what + ": byte size must be positive");
            try {
                kind_type(tok[1]);
            } catch (const std::exception& ex) {
                std::string msg = ex.what();
                if (msg.rfind("gguf_min: ", 0) == 0) msg = msg.substr(9);
                throw std::runtime_error("gguf_min: MTP pack " + what + ": " + msg);
            }
            auto it = dent.find(tok[0]);
            if (it != dent.end()) throw std::runtime_error("gguf_min: duplicate dense tensor " + tok[0] + " in " + dir + "/dense.txt");
            e.kind = tok[1];
            dent[tok[0]] = e;
        }
    }
    const std::string dpath = dir + "/dense.bin";
    auto db = map_file(dpath);
    const uint8_t* dbase = db.first;
    const uint64_t dsize = (uint64_t) db.second;
    auto check_entry = [&](const std::string& name, const Entry& e) {
        const uint32_t kt = kind_type(e.kind);
        const GTypeInfo ti = gtype_info(kt);
        if (e.rows <= 0 || e.cols <= 0) throw std::runtime_error("gguf_min: MTP pack tensor " + name + " has a non-positive shape");
        if ((uint64_t)e.cols % (uint64_t)ti.block)
            throw std::runtime_error("gguf_min: MTP pack tensor " + name + " columns not whole blocks");
        const uint64_t rb = mul_u64((uint64_t)e.cols / (uint64_t)ti.block, (uint64_t)ti.bytes, "MTP pack " + name + " row bytes");
        const uint64_t nb = mul_u64((uint64_t)e.rows, rb, "MTP pack " + name + " size");
        if (nb != e.bytes) throw std::runtime_error("gguf_min: MTP pack tensor " + name + " size mismatch");
        if (e.off > dsize || e.bytes > dsize - e.off)
            throw std::runtime_error("gguf_min: MTP pack tensor " + name + " runs past " + dpath);
    };
    for (const auto& kv : dent) check_entry(kv.first, kv.second);
    std::set<std::string> added;
    auto add = [&](const std::string& name, uint32_t type, int64_t n0, int64_t n1, int64_t n2, const uint8_t* data, size_t nbytes) {
        if (n0 <= 0 || n1 <= 0 || n2 <= 0)
            throw std::runtime_error("gguf_min: MTP pack tensor " + name + " has a non-positive shape");
        const GTypeInfo ti = gtype_info(type);
        if ((uint64_t)n0 % (uint64_t)ti.block)
            throw std::runtime_error("gguf_min: MTP pack tensor " + name + " columns not whole blocks");
        uint64_t elems = mul_u64((uint64_t)n0, (uint64_t)n1, "MTP pack " + name + " elements");
        elems = mul_u64(elems, (uint64_t)n2, "MTP pack " + name + " elements");
        if (elems % (uint64_t)ti.block)
            throw std::runtime_error("gguf_min: MTP pack tensor " + name + " is not whole blocks");
        const uint64_t nb = mul_u64(elems / (uint64_t)ti.block, (uint64_t)ti.bytes, "MTP pack " + name + " bytes");
        if (nb != (uint64_t)nbytes) throw std::runtime_error("gguf_min: MTP pack tensor " + name + " internal size mismatch");
        if (!data && nbytes) throw std::runtime_error("gguf_min: MTP pack tensor " + name + " has no data");
        if (!added.insert(name).second) throw std::runtime_error("gguf_min: duplicate MTP pack tensor " + name);
        if (tensors_.count(name)) throw std::runtime_error("gguf_min: MTP pack tensor " + name + " collides with an existing tensor");
        GTensor x;
        x.name = name;
        x.type = type;
        x.ne[0] = n0;
        x.ne[1] = n1;
        x.ne[2] = n2;
        x.ne[3] = 1;
        x.n_dims = n2 > 1 ? 3 : (n1 > 1 ? 2 : 1);
        x.data = data;
        x.nbytes = nbytes;
        tensors_[name] = x;
    };
    struct MtpMap { const char* src; const char* dst; int conv; bool optional = false; };
    static const MtpMap mtp_map[] = {
        {"pre_fc_norm_embedding.weight", "nextn.enorm.weight", 0},
        {"pre_fc_norm_hidden.weight", "nextn.hnorm.weight", 0},
        {"attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", 0},
        {"attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight", 0},
        {"attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight", 0},
        {"attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight", 0},
        {"self_attn.q_proj.weight", "attn_q.weight", 0},
        {"self_attn.k_proj.weight", "attn_k.weight", 0},
        {"self_attn.v_proj.weight", "attn_v.weight", 0},
        {"self_attn.o_proj.weight", "attn_output.weight", 0},
        {"self_attn.q_norm.weight", "attn_q_norm.weight", 0},
        {"self_attn.k_norm.weight", "attn_k_norm.weight", 0},
        // optional QSA indexer of the MTP layer (GGUF blk.40.indexer.*; older packs lack these and draft densely)
        {"indexer.q_proj.weight", "indexer.q_proj.weight", 0, true},
        {"indexer.k_proj.weight", "indexer.k_proj.weight", 0, true},
        {"indexer.q_norm.weight", "indexer.q_norm.weight", 0, true},
        {"indexer.k_norm.weight", "indexer.k_norm.weight", 0, true},
        {"mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", 0},
        {"mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight", 0},
        {"mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight", 0},
        {"mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight", 0},
        {"mlp.gate.weight", "ffn_gate_inp.weight", 1},
        {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", 1},
        {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", 0},
        {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", 0},
        {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", 0},
        // the output mixer has no block_inject weight in the pack; w_hc_mix with these (nrows = LR) reads no inject rows
        {"hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", 0},
        {"hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight", 0},
        {"hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight", 0},
        {"fc_embedding.weight", nullptr, 2},
        {"fc_hidden.weight", nullptr, 3},
    };
    for (const auto& mm : mtp_map) {
        auto it = dent.find(mm.src);
        if (it == dent.end()) {
            if (mm.optional) continue;
            throw std::runtime_error(std::string("gguf_min: MTP pack lacks ") + mm.src);
        }
        const Entry& e = it->second;
        check_entry(mm.src, e);
        const uint32_t kt = kind_type(e.kind);
        if (mm.conv == 2 || mm.conv == 3) continue;
        if (mm.conv == 1) {   // BF16 -> F32 (the router rows load_layer reads as float)
            if (kt != G_BF16) throw std::runtime_error(std::string("gguf_min: MTP pack ") + mm.src + " is not bf16");
            const uint64_t elems = mul_u64((uint64_t)e.rows, (uint64_t)e.cols, "MTP pack router elements");
            const uint64_t n4 = mul_u64(elems, 4, "MTP pack router f32 bytes");
            auto buf = alloc_owned(to_size(n4, "MTP pack router f32 bytes"));
            uint32_t* out = (uint32_t*) buf.get();
            const uint8_t* src = dbase + (size_t)e.off;
            const size_t n = to_size(elems, "MTP pack router elements");
            for (size_t i = 0; i < n; ++i)
                out[i] = (uint32_t) ((uint16_t) src[2 * i] | ((uint16_t) src[2 * i + 1] << 8)) << 16;
            const uint8_t* data = buf.get();
            owned_.push_back(std::move(buf));
            add(std::string("blk.40.") + mm.dst, G_F32, e.cols, e.rows, 1, data, (size_t)n4);
        } else {
            add(std::string("blk.40.") + mm.dst, kt, e.cols, e.rows, 1, dbase + (size_t)e.off, (size_t)e.bytes);
        }
    }
    // nextn.eh_proj: [fc_embedding | fc_hidden] along the columns, both Q8_0 with this many columns a row
    {
        const Entry& a = dent.at("fc_embedding.weight");
        const Entry& b = dent.at("fc_hidden.weight");
        check_entry("fc_embedding.weight", a);
        check_entry("fc_hidden.weight", b);
        if (a.kind != "q8_0" || b.kind != "q8_0" || a.rows != b.rows || a.cols != b.cols || a.rows <= 0 || a.cols <= 0)
            throw std::runtime_error("gguf_min: MTP pack fc_embedding/fc_hidden: expected two Q8_0 matrices of one shape");
        if ((uint64_t)a.cols % 32 ||
            mul_u64((uint64_t)a.rows, (uint64_t)(a.cols / 32) * 34, "MTP pack fc_embedding") != a.bytes ||
            mul_u64((uint64_t)b.rows, (uint64_t)(b.cols / 32) * 34, "MTP pack fc_hidden") != b.bytes)
            throw std::runtime_error("gguf_min: MTP pack fc_embedding/fc_hidden: not row-aligned Q8_0");
        const uint64_t rba = a.bytes / (uint64_t)a.rows, rbb = b.bytes / (uint64_t)b.rows;
        const uint64_t stride = add_u64(rba, rbb, "MTP pack eh_proj row bytes");
        const uint64_t total = add_u64(a.bytes, b.bytes, "MTP pack eh_proj bytes");
        auto buf = alloc_owned(to_size(total, "MTP pack eh_proj bytes"));
        for (int64_t r = 0; r < a.rows; ++r) {
            const uint64_t ro = mul_u64((uint64_t)r, stride, "MTP pack eh_proj offset");
            const uint64_t ra = mul_u64((uint64_t)r, rba, "MTP pack eh_proj offset");
            const uint64_t rb = mul_u64((uint64_t)r, rbb, "MTP pack eh_proj offset");
            std::memcpy(buf.get() + (size_t)ro, dbase + (size_t)(a.off + ra), (size_t)rba);
            std::memcpy(buf.get() + (size_t)(ro + rba), dbase + (size_t)(b.off + rb), (size_t)rbb);
        }
        const uint8_t* data = buf.get();
        owned_.push_back(std::move(buf));
        const uint64_t cols_sum = add_u64((uint64_t)a.cols, (uint64_t)b.cols, "MTP pack eh_proj columns");
        if (cols_sum > (uint64_t)std::numeric_limits<int64_t>::max())
            throw std::runtime_error("gguf_min: MTP pack eh_proj columns overflow");
        add("blk.40.nextn.eh_proj.weight", G_Q8_0, (int64_t)cols_sum, a.rows, 1, data, (size_t)total);
    }
    // experts.bin: one blob an expert, gate rows | up rows | down rows (GGUF block layouts)
    std::ifstream ef(dir + "/experts.txt");
    if (!ef) throw std::runtime_error("gguf_min: cannot open " + dir + "/experts.txt");
    std::string format;
    int64_t gu_type = -1, d_type = -1, n_expert = 0, n_embd = 0, n_ff = 0, blob_bytes = 0;
    {
        std::string line;
        size_t lineno = 0;
        std::set<std::string> seen_keys;
        while (std::getline(ef, line)) {
            ++lineno;
            std::istringstream is(line);
            std::vector<std::string> tok;
            for (std::string s; is >> s;) tok.push_back(std::move(s));
            if (tok.empty() || tok[0][0] == '#') continue;
            if (tok.size() != 2)
                throw std::runtime_error("gguf_min: MTP pack experts.txt:" + std::to_string(lineno) + ": expected 'key value', got " +
                                         std::to_string(tok.size()) + " fields");
            const std::string& k = tok[0];
            const std::string& v = tok[1];
            if (!seen_keys.insert(k).second)
                throw std::runtime_error("gguf_min: MTP pack experts.txt:" + std::to_string(lineno) + ": duplicate key " + k);
            if (k == "format") {
                format = v;
            } else if (k == "gu_type" || k == "d_type" || k == "n_expert" || k == "n_embd" || k == "n_ff" || k == "blob_bytes") {
                const int64_t val = parse_i64_strict(v, "MTP pack experts.txt:" + std::to_string(lineno) + " " + k);
                if (k == "gu_type") gu_type = val;
                else if (k == "d_type") d_type = val;
                else if (k == "n_expert") n_expert = val;
                else if (k == "n_embd") n_embd = val;
                else if (k == "n_ff") n_ff = val;
                else blob_bytes = val;
            } else {
                throw std::runtime_error("gguf_min: MTP pack experts.txt:" + std::to_string(lineno) + ": unknown key " + k);
            }
        }
        for (const char* req : {"format", "gu_type", "d_type", "n_expert", "n_embd", "n_ff", "blob_bytes"})
            if (!seen_keys.count(req))
                throw std::runtime_error(std::string("gguf_min: MTP pack experts.txt lacks ") + req);
    }
    if (format != "native") throw std::runtime_error("gguf_min: MTP pack experts format " + format + " (native expected)");
    if (gu_type <= 0 || d_type <= 0 || (uint64_t)gu_type > std::numeric_limits<uint32_t>::max() ||
        (uint64_t)d_type > std::numeric_limits<uint32_t>::max() || n_expert <= 0 || n_embd <= 0 || n_ff <= 0 || blob_bytes <= 0)
        throw std::runtime_error("gguf_min: MTP pack experts.txt is incomplete or has invalid values");
    GTypeInfo gu_ti{}, d_ti{};
    try {
        gu_ti = gtype_info((uint32_t)gu_type);
        d_ti = gtype_info((uint32_t)d_type);
    } catch (const std::exception& ex) {
        std::string msg = ex.what();
        if (msg.rfind("gguf_min: ", 0) == 0) msg = msg.substr(9);
        throw std::runtime_error("gguf_min: MTP pack experts.txt: " + msg);
    }
    if ((uint64_t)n_embd % (uint64_t)gu_ti.block || (uint64_t)n_ff % (uint64_t)d_ti.block)
        throw std::runtime_error("gguf_min: MTP pack expert sizes are not whole blocks");
    const uint64_t gu_row = mul_u64((uint64_t)n_embd / (uint64_t)gu_ti.block, (uint64_t)gu_ti.bytes, "MTP pack gate/up row bytes");
    const uint64_t d_row = mul_u64((uint64_t)n_ff / (uint64_t)d_ti.block, (uint64_t)d_ti.bytes, "MTP pack down row bytes");
    const uint64_t gu_sec = mul_u64((uint64_t)n_ff, gu_row, "MTP pack gate/up section bytes");
    const uint64_t d_sec = mul_u64((uint64_t)n_embd, d_row, "MTP pack down section bytes");
    const uint64_t blob_expected = add_u64(mul_u64(2, gu_sec, "MTP pack expert blob bytes"), d_sec, "MTP pack expert blob bytes");
    if (blob_expected != (uint64_t)blob_bytes)
        throw std::runtime_error("gguf_min: MTP pack experts.txt blob_bytes does not match its types and shapes");
    const std::string epath = dir + "/experts.bin";
    auto eb = map_file(epath);
    const uint8_t* ebase = eb.first;
    const uint64_t esize = (uint64_t) eb.second;
    const uint64_t want_esize = mul_u64((uint64_t)n_expert, (uint64_t)blob_bytes, "MTP pack experts.bin size");
    if (esize != want_esize)
        throw std::runtime_error("gguf_min: " + epath + " holds " + std::to_string(esize) + " bytes, expected " + std::to_string(want_esize));
    const uint64_t gn64 = mul_u64(gu_sec, (uint64_t)n_expert, "MTP pack gate/up allocation");
    const uint64_t dn64 = mul_u64(d_sec, (uint64_t)n_expert, "MTP pack down allocation");
    const size_t gn = to_size(gn64, "MTP pack gate/up allocation"), dn = to_size(dn64, "MTP pack down allocation");
    auto gate = alloc_owned(gn), up = alloc_owned(gn), down = alloc_owned(dn);
    for (int64_t e = 0; e < n_expert; ++e) {
        const size_t esrc = (size_t)mul_u64((uint64_t)e, (uint64_t)blob_bytes, "MTP pack expert offset");
        const size_t eg = (size_t)mul_u64((uint64_t)e, gu_sec, "MTP pack gate/up offset");
        const size_t ed = (size_t)mul_u64((uint64_t)e, d_sec, "MTP pack down offset");
        const uint8_t* src = ebase + esrc;
        std::memcpy(gate.get() + eg, src, (size_t)gu_sec);
        std::memcpy(up.get() + eg, src + (size_t)gu_sec, (size_t)gu_sec);
        std::memcpy(down.get() + ed, src + (size_t)(2 * gu_sec), (size_t)d_sec);
    }
    const uint8_t* gd = gate.get(), *ud = up.get(), *dd = down.get();
    owned_.push_back(std::move(gate));
    owned_.push_back(std::move(up));
    owned_.push_back(std::move(down));
    add("blk.40.ffn_gate_exps.weight", (uint32_t) gu_type, n_embd, n_ff, n_expert, gd, gn);
    add("blk.40.ffn_up_exps.weight", (uint32_t) gu_type, n_embd, n_ff, n_expert, ud, gn);
    add("blk.40.ffn_down_exps.weight", (uint32_t) d_type, n_ff, n_embd, n_expert, dd, dn);
    std::fprintf(stderr, "q4e: MTP pack %s loaded (%zu dense tensors, %lld experts)\n", dir.c_str(), dent.size(), (long long) n_expert);
}

void GgufMin::load_pack(const std::string& dir) {
    auto map_file = [&](const std::string& path) -> std::pair<const uint8_t*, size_t> {
        Map m = map_ro(path);
        const uint8_t* b = (const uint8_t*) m.base;
        const size_t sz = m.size;
        maps_.push_back(std::move(m));
        return {b, sz};
    };
    std::ifstream idx(dir + "/index.txt");
    if (!idx) throw std::runtime_error("gguf_min: cannot open " + dir + "/index.txt");
    int version = 3;
    bool have_pool_hdr = false;
    uint64_t pool = 0, align = 0, declared_tensors = 0, n_entries = 0;
    std::string line;
    std::map<int, std::pair<const uint8_t*, size_t>> files;
    files[0] = {nullptr, 0};   // dense.bin mapped on first use
    static const char* fnames[] = {"dense.bin", "embd.bin", "experts.bin", "extra.bin"};
    const char* skip_env = std::getenv("Q4E_PACK_SKIP");
    const std::string skip_list = (skip_env && *skip_env) ? skip_env : "";
    if (!skip_list.empty())
        std::fprintf(stderr, "q4e: WARNING: Q4E_PACK_SKIP=%s is a test knob (bisection only); skipping matching pack tensors. "
                             "Do not set it in production.\n", skip_list.c_str());
    auto skip_hit = [&](const std::string& name) {
        if (skip_list.empty()) return false;
        size_t p = 0;
        while (p <= skip_list.size()) {
            const size_t q = skip_list.find(',', p);
            const std::string tok = skip_list.substr(p, q == std::string::npos ? std::string::npos : q - p);
            if (!tok.empty() && name.find(tok) != std::string::npos) return true;
            if (q == std::string::npos) break;
            p = q + 1;
        }
        return false;
    };
    size_t n_over = 0, n_bf16tof32 = 0, n_skipped = 0;
    size_t lineno = 0;
    std::set<std::string> seen_names;
    std::map<uint64_t, uint64_t> dst_ranges;   // dst_off -> end, to reject overlapping destination ranges in the pack pool
    while (std::getline(idx, line)) {
        ++lineno;
        if (line.empty()) continue;
        if (line[0] == '#') {
            std::istringstream hs(line);
            std::vector<std::string> ht;
            for (std::string s; hs >> s;) ht.push_back(std::move(s));
            const std::string hctx = "pack index header line " + std::to_string(lineno);
            if (ht.size() >= 5 && ht[0] == "#" && ht[1] == "strata" && ht[2] == "pack" && ht[3] == "index" && !ht[4].empty() &&
                ht[4][0] == 'v') {
                const int64_t v = parse_i64_strict(ht[4].substr(1), hctx + " version");
                if (v < 3 || v > 4)
                    throw std::runtime_error("gguf_min: pack index is v" + std::to_string(v) + "; only v3 and v4 are supported");
                version = (int)v;
            } else if (ht.size() == 7 && ht[0] == "#" && ht[1] == "align" && ht[3] == "pool" && ht[5] == "tensors") {
                const int64_t a = parse_i64_strict(ht[2], hctx + " align");
                if (a <= 0 || a > (1LL << 30) || (a & (a - 1)))
                    throw std::runtime_error("gguf_min: " + hctx + ": align " + std::to_string(a) + " is not a power of two in 1 .. 2^30");
                const uint64_t p = parse_u64_strict(ht[4], hctx + " pool");
                const int64_t t = parse_i64_strict(ht[6], hctx + " tensors");
                if (t < 0 || (uint64_t)t > (uint64_t)std::numeric_limits<int>::max())
                    throw std::runtime_error("gguf_min: " + hctx + ": invalid tensor count " + std::to_string(t));
                align = (uint64_t)a;
                pool = p;
                declared_tensors = (uint64_t)t;
                have_pool_hdr = true;
            }
            continue;
        }
        ++n_entries;
        std::istringstream is(line);
        std::vector<std::string> tok;
        for (std::string s; is >> s;) tok.push_back(std::move(s));
        const size_t want_fields = version >= 4 ? 20 : 19;
        const std::string lctx = "pack index line " + std::to_string(lineno);
        if (tok.size() != want_fields)
            throw std::runtime_error("gguf_min: " + lctx + ": expected " + std::to_string(want_fields) + " fields, got " +
                                     std::to_string(tok.size()) + ": " + line);
        const std::string name = tok[0];
        if (name.empty()) throw std::runtime_error("gguf_min: " + lctx + ": empty tensor name");
        const int64_t file_id = parse_i64_strict(tok[1], lctx + " file id");
        const int64_t kind64 = parse_i64_strict(tok[2], lctx + " kind");
        const uint64_t src_off = parse_u64_strict(tok[3], lctx + " src_off");
        const uint64_t src_bytes = parse_u64_strict(tok[4], lctx + " src_bytes");
        const uint64_t dst_off = parse_u64_strict(tok[5], lctx + " dst_off");
        const uint64_t dst_bytes = parse_u64_strict(tok[6], lctx + " dst_bytes");
        const int64_t ne0 = parse_i64_strict(tok[7], lctx + " ne0");
        const int64_t ne1 = parse_i64_strict(tok[8], lctx + " ne1");
        const int64_t ne2 = version >= 4 ? parse_i64_strict(tok[9], lctx + " ne2") : 0;
        for (size_t f = (version >= 4 ? 10 : 9); f < tok.size(); ++f)
            (void)parse_i64_strict(tok[f], lctx + " field " + std::to_string(f + 1));
        if (!seen_names.insert(name).second)
            throw std::runtime_error("gguf_min: " + lctx + ": duplicate tensor name " + name);
        if (file_id < 0 || file_id > 3)
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " has unknown file id " + std::to_string(file_id));
        const int file = (int)file_id;
        if (kind64 < 0 || kind64 > std::numeric_limits<int>::max())
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " has invalid kind " + std::to_string(kind64));
        const int kind = (int)kind64;
        if (ne0 <= 0 || ne1 < 0 || (version >= 4 && ne2 < 0))
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " has invalid dimensions");
        const int64_t rows = ne1 == 0 ? 1 : ne1;
        const int64_t cols = ne0;
        const int64_t n2 = (version >= 4 && ne2 > 0) ? ne2 : 1;
        if (kind == 0) {
            if (src_bytes != 0 || dst_bytes != 0)
                throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name +
                                         " has index kind 0 with data (VERBATIM-style kind 0 is not supported here)");
            // shape-only entry: the tensor stays the trunk's (or extra GGUF's); it must exist and match its shape
            const GTensor* old = find(name);
            if (!old)
                throw std::runtime_error("gguf_min: " + lctx + ": kind-0 tensor " + name + " is not in the trunk GGUF");
            if (old->ne[0] != cols || old->ne[1] != rows || old->ne[2] != n2 || old->ne[3] != 1)
                throw std::runtime_error("gguf_min: " + lctx + ": kind-0 tensor " + name + ": shape [" + std::to_string(cols) + ", " +
                                         std::to_string(rows) + ", " + std::to_string(n2) + "] differs from the trunk's [" +
                                         std::to_string(old->ne[0]) + ", " + std::to_string(old->ne[1]) + ", " + std::to_string(old->ne[2]) + "]");
            continue;
        }
        uint64_t elems = mul_u64((uint64_t)cols, (uint64_t)rows, lctx + " tensor " + name + " elements");
        elems = mul_u64(elems, (uint64_t)n2, lctx + " tensor " + name + " elements");
        uint32_t type = 0;
        uint64_t want = 0;
        if (kind == 2) {
            type = G_F32;
            want = mul_u64(elems, 4, lctx + " tensor " + name + " bytes");
        } else if (kind == 4) {
            type = G_BF16;
            want = mul_u64(elems, 2, lctx + " tensor " + name + " bytes");
        } else if (kind == 5) {
            type = G_F16;
            want = mul_u64(elems, 2, lctx + " tensor " + name + " bytes");
        } else {
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " has unsupported index kind " +
                                     std::to_string(kind) + " (supported: 0 shape-only, 2 F32, 4 BF16, 5 F16)");
        }
        if (want != dst_bytes || src_bytes != dst_bytes)
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name +
                                     ": size does not match its shape and kind (want " + std::to_string(want) + " src " +
                                     std::to_string(src_bytes) + " dst " + std::to_string(dst_bytes) + ")");
        // dst_off is the producer's destination-arena pool offset (it is not a source file offset and q4e maps the
        // source bytes directly).  Validate it against the index header's align/pool when available, and require
        // the header for v4 so a v4 pack's dst_off is never silently accepted unchecked.
        if (dst_bytes > std::numeric_limits<uint64_t>::max() - dst_off)
            throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " dst_off + dst_bytes overflows uint64");
        if (have_pool_hdr) {
            if (dst_off % align != 0)
                throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " dst_off " + std::to_string(dst_off) +
                                         " is not aligned to " + std::to_string(align));
            if (dst_off > pool || dst_bytes > pool - dst_off)
                throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " dst_off/dst_bytes run past the pack pool");
        } else if (version >= 4) {
            throw std::runtime_error("gguf_min: " + lctx + ": v4 pack index lacks an '# align ... pool ...' header; "
                                     "cannot validate dst_off");
        }
        if (dst_bytes) {   // the producer's destination arena must not map two tensors onto the same bytes
            auto it = dst_ranges.lower_bound(dst_off);
            if ((it != dst_ranges.end() && it->first < dst_off + dst_bytes) ||
                (it != dst_ranges.begin() && std::prev(it)->second > dst_off))
                throw std::runtime_error("gguf_min: " + lctx + ": tensor " + name + " dst range [" + std::to_string(dst_off) + ", " +
                                         std::to_string(dst_off + dst_bytes) + ") overlaps another pack tensor");
            dst_ranges.emplace(dst_off, dst_off + dst_bytes);
        }
        if (skip_hit(name)) {
            ++n_skipped;
            continue;
        }
        if (!files.count(file) || files[file].first == nullptr) {
            const std::string p = dir + "/" + fnames[file];
            files[file] = map_file(p);
        }
        const uint8_t* base = files[file].first;
        const size_t fsz = files[file].second;
        if (src_off > (uint64_t)fsz || src_bytes > (uint64_t)fsz - src_off)
            throw std::runtime_error("gguf_min: " + lctx + ": pack tensor " + name + " runs past " + fnames[file]);
        const uint8_t* data = base + (size_t) src_off;
        const GTensor* old = find(name);
        if (old) {
            if (old->ne[0] != cols || old->ne[1] != rows || old->ne[2] != n2 || old->ne[3] != 1)
                throw std::runtime_error("gguf_min: " + lctx + ": pack tensor " + name + ": shape differs from the trunk");
        }
        auto add = [&](uint32_t ty, const uint8_t* d, size_t nb) {
            GTensor x;
            x.name = name;
            x.type = ty;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = n2;
            x.ne[3] = 1;
            x.n_dims = x.ne[2] > 1 ? 3 : (x.ne[1] > 1 ? 2 : 1);
            x.data = d;
            x.nbytes = nb;
            tensors_[name] = x;   // a pack tensor deliberately replaces the trunk/extra tensor of the same name (shape checked above)
        };
        auto ends_with = [&](const char* suffix) {
            const size_t n = std::strlen(suffix);
            return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
        };
        if (type == G_BF16 && (ends_with(".ffn_gate_inp.weight") || ends_with(".ffn_gate_inp_shexp.weight"))) {
            // the router kernels read f32 rows: widen bf16 exactly as the trunk's F32 copy was (low 16 bits zero)
            const uint64_t n4 = mul_u64(elems, 4, lctx + " tensor " + name + " widened bytes");
            auto buf = alloc_owned(to_size(n4, lctx + " tensor " + name + " widened bytes"));
            uint32_t* out = (uint32_t*) buf.get();
            const size_t n = to_size(elems, lctx + " tensor " + name + " elements");
            for (size_t i = 0; i < n; ++i)
                out[i] = (uint32_t) ((uint16_t) data[2 * i] | ((uint16_t) data[2 * i + 1] << 8)) << 16;
            const uint8_t* d = buf.get();
            owned_.push_back(std::move(buf));
            add(G_F32, d, (size_t)n4);
            ++n_bf16tof32;
        } else {
            add(type, data, (size_t)dst_bytes);
        }
        ++n_over;
    }
    if (have_pool_hdr && n_entries != declared_tensors)
        throw std::runtime_error("gguf_min: pack " + dir + "/index.txt declares " + std::to_string(declared_tensors) +
                                 " tensors but has " + std::to_string(n_entries) + " entries");
    if (!n_over) throw std::runtime_error("gguf_min: pack " + dir + "/index.txt carries no dense tensors");
    std::fprintf(stderr, "q4e: pack %s loaded (%zu dense tensors from dense.bin, %zu router rows widened to f32)\n", dir.c_str(), n_over,
                 n_bf16tof32);
    if (n_skipped) std::fprintf(stderr, "q4e: Q4E_PACK_SKIP skipped %zu pack tensor(s)\n", n_skipped);
}

const GTensor* GgufMin::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const GTensor& GgufMin::t(const std::string& name) const {
    const GTensor* x = find(name);
    if (!x) throw std::runtime_error("gguf_min: no tensor " + name);
    return *x;
}
bool GgufMin::has(const std::string& key) const {
    return ints_.count(key) || floats_.count(key) || strs_.count(key) || uarr_.count(key) || farr_.count(key) || sarr_.count(key);
}
int64_t GgufMin::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf_min: no integer " + key);
    return it->second;
}
double GgufMin::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it != floats_.end()) return it->second;
    return (double) i(key);
}
const std::string& GgufMin::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf_min: no string " + key);
    return it->second;
}
std::vector<uint64_t> GgufMin::ua(const std::string& key) const {
    auto it = uarr_.find(key);
    if (it == uarr_.end()) throw std::runtime_error("gguf_min: no integer array " + key);
    return it->second;
}
std::vector<int64_t> GgufMin::ia(const std::string& key) const {
    std::vector<int64_t> v;
    for (uint64_t x : ua(key)) v.push_back((int64_t) x);
    return v;
}
std::vector<double> GgufMin::fa(const std::string& key) const {
    auto it = farr_.find(key);
    if (it == farr_.end()) throw std::runtime_error("gguf_min: no float array " + key);
    return it->second;
}
const std::vector<std::string>& GgufMin::sa(const std::string& key) const {
    auto it = sarr_.find(key);
    if (it == sarr_.end()) throw std::runtime_error("gguf_min: no string array " + key);
    return it->second;
}

}  // namespace q4e
