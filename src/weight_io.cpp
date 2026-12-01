#include "litelt/weight_io.h"
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
namespace litelt {
static const char MAGIC[8] = {'L', 'I', 'T', 'E', 'L', 'T', '0', '1'};

// 只读映射整个文件；析构时自动释放。POSIX 走 mmap，Windows 走 CreateFileMapping。
namespace {
struct MappedFile {
  const uint8_t* data = nullptr;
  size_t size = 0;
#ifdef _WIN32
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE map = nullptr;
#else
  int fd = -1;
#endif
  ~MappedFile() { close(); }
  bool open(const std::string& path) {
#ifdef _WIN32
    file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(file, &sz) || sz.QuadPart <= 0) return false;
    size = (size_t)sz.QuadPart;
    map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) return false;
    data = (const uint8_t*)MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    return data != nullptr;
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) return false;
    size = (size_t)st.st_size;
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return false;
    data = (const uint8_t*)p;
    return true;
#endif
  }
  void close() {
#ifdef _WIN32
    if (data) UnmapViewOfFile(data);
    if (map) CloseHandle(map);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    data = nullptr;
    map = nullptr;
    file = INVALID_HANDLE_VALUE;
#else
    if (data) munmap((void*)data, size);
    if (fd >= 0) ::close(fd);
    data = nullptr;
    fd = -1;
#endif
  }
};
}  // namespace

static void put_i32(FILE* f, int32_t v) { fwrite(&v, 4, 1, f); }
static void put_f32(FILE* f, float v) { fwrite(&v, 4, 1, f); }
static void put_u64(FILE* f, uint64_t v) { fwrite(&v, 8, 1, f); }
bool WeightIO::save(const LiteLT& m, const std::string& path) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return false;
  const Config& c = m.cfg;
  fwrite(MAGIC, 1, 8, f);
  put_i32(f, 1);
  put_i32(f, c.vocab); put_i32(f, c.d_model); put_i32(f, c.max_len);
  put_i32(f, c.n_heads); put_i32(f, c.d_ff); put_i32(f, c.n_enc);
  put_i32(f, c.n_dec); put_i32(f, c.window); put_i32(f, c.n_global);
  put_i32(f, c.feat); put_i32(f, c.nar_rounds);
  put_f32(f, c.dropout); put_f32(f, c.mask_ratio); put_u64(f, c.seed);
  put_u64(f, m.reg.ps.size());
  for (auto& p : m.reg.ps) {
    put_i32(f, (int32_t)p->name.size());
    fwrite(p->name.data(), 1, p->name.size(), f);
    put_i32(f, p->w.r); put_i32(f, p->w.c);
    fwrite(p->w.d.data(), 4, p->w.d.size(), f);
  }
  fclose(f);
  return true;
}
bool WeightIO::read_cfg(Config& c, const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  char magic[8]; fread(magic, 1, 8, f);
  if (memcmp(magic, MAGIC, 8)) { fclose(f); return false; }
  int32_t ver; fread(&ver, 4, 1, f);
  int32_t v[11];
  fread(v, 4, 11, f);
  c.vocab = v[0]; c.d_model = v[1]; c.max_len = v[2]; c.n_heads = v[3];
  c.d_ff = v[4]; c.n_enc = v[5]; c.n_dec = v[6]; c.window = v[7];
  c.n_global = v[8]; c.feat = v[9]; c.nar_rounds = v[10];
  fread(&c.dropout, 4, 1, f); fread(&c.mask_ratio, 4, 1, f);
  fread(&c.seed, 8, 1, f);
  fclose(f);
  return true;
}
bool WeightIO::load(LiteLT& m, const std::string& path) {
  MappedFile f;
  if (!f.open(path)) return false;
  const uint8_t* p = f.data;
  const uint8_t* end = p + f.size;
  if (f.size < 8 + 4 + 44 || memcmp(p, MAGIC, 8)) return false;
  p += 8 + 4;
  int32_t v[11]; memcpy(v, p, 44); p += 44;
  Config c = m.cfg;
  c.vocab = v[0]; c.d_model = v[1]; c.max_len = v[2]; c.n_heads = v[3];
  c.d_ff = v[4]; c.n_enc = v[5]; c.n_dec = v[6]; c.window = v[7];
  c.n_global = v[8]; c.feat = v[9]; c.nar_rounds = v[10];
  p += 4 + 4 + 8;  // dropout, mask_ratio, seed
  // 重建结构
  m.~LiteLT();
  new (&m) LiteLT(c);
  if (p + 8 > end) return false;
  uint64_t nb; memcpy(&nb, p, 8); p += 8;
  for (uint64_t i = 0; i < nb && p + 4 <= end; ++i) {
    int32_t nl; memcpy(&nl, p, 4); p += 4;
    if (p + nl + 8 > end) return false;
    std::string name((const char*)p, (size_t)nl); p += nl;
    int32_t r, cc; memcpy(&r, p, 4); p += 4; memcpy(&cc, p, 4); p += 4;
    size_t bytes = (size_t)r * (size_t)cc * 4;
    if (p + bytes > end) return false;
    Param* prm = m.reg.find(name);
    if (prm && prm->w.r == r && prm->w.c == cc) {
      memcpy(prm->w.d.data(), p, bytes);
    }
    p += bytes;
  }
  return true;
}
}  // namespace litelt
