#include "litelm/weight_io.h"
#include <cstdio>
#include <cstring>
#include <vector>
// 全平台实现：不用 mmap（Windows/MSVC 无 sys/mman.h）。模型文件 84MB 量级，
// 一次性读入内存再拷进参数即可；eval/infer 每次进程只加载一次。
namespace litelm {
static const char MAGIC[8] = {'L', 'I', 'T', 'E', 'L', 'T', '0', '1'};
static void put_i32(FILE* f, int32_t v) { std::fwrite(&v, 4, 1, f); }
static void put_f32(FILE* f, float v) { std::fwrite(&v, 4, 1, f); }
static void put_u64(FILE* f, uint64_t v) { std::fwrite(&v, 8, 1, f); }
bool WeightIO::save(const LiteLM& m, const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const Config& c = m.cfg;
  std::fwrite(MAGIC, 1, 8, f);
  put_i32(f, 1);
  put_i32(f, c.vocab); put_i32(f, c.d_model); put_i32(f, c.max_len);
  put_i32(f, c.n_heads); put_i32(f, c.d_ff); put_i32(f, c.n_enc);
  put_i32(f, c.n_dec); put_i32(f, c.window); put_i32(f, c.n_global);
  put_i32(f, c.feat); put_i32(f, c.nar_rounds);
  put_f32(f, c.dropout); put_f32(f, c.mask_ratio); put_u64(f, c.seed);
  put_u64(f, (uint64_t)m.reg.ps.size());
  for (auto& p : m.reg.ps) {
    put_i32(f, (int32_t)p->name.size());
    std::fwrite(p->name.data(), 1, p->name.size(), f);
    put_i32(f, p->w.r); put_i32(f, p->w.c);
    std::fwrite(p->w.d.data(), 4, p->w.d.size(), f);
  }
  std::fclose(f);
  return true;
}
static bool read_file(const std::string& path, std::vector<uint8_t>& buf) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
  long sz = std::ftell(f);
  if (sz < 0) { std::fclose(f); return false; }
  std::fseek(f, 0, SEEK_SET);
  buf.resize((size_t)sz);
  bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
  std::fclose(f);
  return ok;
}
// 头：MAGIC(8) + ver(4) + 11×i32 + dropout/mask_ratio(f32×2) + seed(u64)
static const size_t kHeadBytes = 8 + 4 + 11 * 4 + 8 + 8;
bool WeightIO::read_cfg(Config& c, const std::string& path) {
  std::vector<uint8_t> buf;
  if (!read_file(path, buf) || buf.size() < kHeadBytes) return false;
  if (std::memcmp(buf.data(), MAGIC, 8) != 0) return false;
  const uint8_t* p = buf.data() + 8 + 4;
  int32_t v[11];
  std::memcpy(v, p, sizeof v);
  p += sizeof v;
  c.vocab = v[0]; c.d_model = v[1]; c.max_len = v[2]; c.n_heads = v[3];
  c.d_ff = v[4]; c.n_enc = v[5]; c.n_dec = v[6]; c.window = v[7];
  c.n_global = v[8]; c.feat = v[9]; c.nar_rounds = v[10];
  std::memcpy(&c.dropout, p, 4); std::memcpy(&c.mask_ratio, p + 4, 4);
  std::memcpy(&c.seed, p + 8, 8);
  return true;
}
bool WeightIO::load(LiteLM& m, const std::string& path) {
  std::vector<uint8_t> buf;
  if (!read_file(path, buf) || buf.size() < kHeadBytes) return false;
  if (std::memcmp(buf.data(), MAGIC, 8) != 0) return false;
  const uint8_t* base = buf.data();
  const uint8_t* p = base + 8 + 4;
  int32_t v[11];
  std::memcpy(v, p, sizeof v);
  p += sizeof v;
  Config c = m.cfg;
  c.vocab = v[0]; c.d_model = v[1]; c.max_len = v[2]; c.n_heads = v[3];
  c.d_ff = v[4]; c.n_enc = v[5]; c.n_dec = v[6]; c.window = v[7];
  c.n_global = v[8]; c.feat = v[9]; c.nar_rounds = v[10];
  std::memcpy(&c.dropout, p, 4); std::memcpy(&c.mask_ratio, p + 4, 4);
  std::memcpy(&c.seed, p + 8, 8);
  p += 16;
  // 重建结构：销毁后按文件里的 cfg 重新构造（评测/推理都先 read_cfg，二者一致）
  m.~LiteLM();
  new (&m) LiteLM(c);
  const uint8_t* endp = base + buf.size();
  uint64_t nb = 0;
  if (p + 8 > endp) return false;
  std::memcpy(&nb, p, 8); p += 8;
  for (uint64_t i = 0; i < nb && p + 4 <= endp; ++i) {
    int32_t nl = 0;
    std::memcpy(&nl, p, 4); p += 4;
    if (nl < 0 || (size_t)nl > (size_t)(endp - p)) return false;
    std::string name((const char*)p, (size_t)nl); p += nl;
    if (p + 8 > endp) return false;
    int32_t r = 0, cc = 0;
    std::memcpy(&r, p, 4); p += 4;
    std::memcpy(&cc, p, 4); p += 4;
    if (r < 0 || cc < 0) return false;
    size_t bytes = (size_t)r * (size_t)cc * 4;
    if ((size_t)(endp - p) < bytes) return false;
    Param* prm = m.reg.find(name);
    if (prm && prm->w.r == r && prm->w.c == cc)
      std::memcpy(prm->w.d.data(), p, bytes);
    p += bytes;
  }
  return true;
}
}  // namespace litelm
