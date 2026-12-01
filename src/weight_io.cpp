#include "litelt/weight_io.h"

#include <cstdio>
#include <cstring>
#include <new>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace litelt {

static const char MAGIC[8] = {'L', 'I', 'T', 'E', 'L', 'T', '0', '1'};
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
  const uint8_t* base = nullptr;
  size_t size = 0;

#ifdef _WIN32
  // CreateFileMapping：NTFS 上是真映射（只读视图），非 NTFS 由系统降级
  HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hFile == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart < 12) { CloseHandle(hFile); return false; }
  HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hMap) { CloseHandle(hFile); return false; }
  base = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
  if (!base) { CloseHandle(hMap); CloseHandle(hFile); return false; }
  size = static_cast<size_t>(sz.QuadPart);
#else
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 12) { close(fd); return false; }
  void* mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) { close(fd); return false; }
  base = static_cast<const uint8_t*>(mapped);
  size = (size_t)st.st_size;
#endif

  bool ok = true;
  const uint8_t* p = base;
  const uint8_t* end = base + size;

  if (size < 12 || memcmp(p, MAGIC, 8)) ok = false;
  if (ok) p += 8 + 4;                       // magic + version
  int32_t v[11];
  if (ok) {
    if (p + 44 > end) ok = false;
    else { memcpy(v, p, 44); p += 44; }
  }
  Config c = m.cfg;
  if (ok) {
    c.vocab = v[0]; c.d_model = v[1]; c.max_len = v[2]; c.n_heads = v[3];
    c.d_ff = v[4]; c.n_enc = v[5]; c.n_dec = v[6]; c.window = v[7];
    c.n_global = v[8]; c.feat = v[9]; c.nar_rounds = v[10];
  }
  if (ok) {
    if (p + 4 + 4 + 8 > end) ok = false;
    else p += 4 + 4 + 8;                    // dropout, mask_ratio, seed
  }

  // 重建结构
  if (ok) {
    m.~LiteLT();
    new (&m) LiteLT(c);
  }

  uint64_t nb = 0;
  if (ok) {
    if (p + 8 > end) ok = false;
    else { memcpy(&nb, p, 8); p += 8; }
  }
  for (uint64_t i = 0; ok && i < nb; ++i) {
    if (p + 4 > end) { ok = false; break; }
    int32_t nl; memcpy(&nl, p, 4); p += 4;
    if (nl < 0 || p + nl + 8 > end) { ok = false; break; }
    std::string name((const char*)p, nl); p += nl;
    int32_t r, cc;
    memcpy(&r, p, 4); p += 4;
    memcpy(&cc, p, 4); p += 4;
    size_t bytes = (size_t)r * (size_t)cc * 4;
    if (r < 0 || cc < 0 || p + bytes > end) { ok = false; break; }
    Param* prm = m.reg.find(name);
    if (prm && prm->w.r == r && prm->w.c == cc) {
      memcpy(prm->w.d.data(), p, bytes);
    }
    p += bytes;
  }

#ifdef _WIN32
  UnmapViewOfFile(base);
  CloseHandle(hMap);
  CloseHandle(hFile);
#else
  munmap((void*)base, size);
  close(fd);
#endif
  return ok;
}

}  // namespace litelt
