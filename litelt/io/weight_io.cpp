// litelt/io/weight_io.cpp
#include "weight_io.h"
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <unordered_map>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace litelt {
namespace {

#pragma pack(push, 1)
struct FileHeader {
    char magic[4];       // "LTWT"
    uint16_t version;   // 1
    uint8_t endian;     // 0xEE = little
    uint8_t prec;       // 0 = f32
    uint32_t count;
};
#pragma pack(pop)

bool write_entry(std::ofstream& f, const std::string& name, const Tensor& t) {
    uint32_t nl = (uint32_t)name.size();
    f.write((const char*)&nl, 4);
    f.write(name.data(), nl);
    int64_t rows = t.rows(), cols = t.cols();
    f.write((const char*)&rows, 8);
    f.write((const char*)&cols, 8);
    // Tensor 默认列主序，data() 即列主序连续内存
    f.write((const char*)t.data(), sizeof(float) * t.size());
    return f.good();
}

} // namespace

bool WeightIO::save(const std::string& path, ParamRegistry<float>& reg,
                    const std::vector<ExtraTensor>& extras) {
    std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    FileHeader h{{'L','T','W','T'}, 1, 0xEE, 0, (uint32_t)(reg.all().size() + extras.size())};
    f.write((const char*)&h, sizeof(h));
    for (auto& kv : reg.all())
        if (!write_entry(f, kv.first, *kv.second.value)) return false;
    for (auto& e : extras)
        if (!write_entry(f, e.first, *e.second)) return false;
    f.close();

    // 原子落盘：防中断写坏文件
    if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) return false;
    return true;
}

bool WeightIO::load(const std::string& path, ParamRegistry<float>& reg,
                    const std::vector<ExtraTensor>& extras) {
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart < (LONGLONG)sizeof(FileHeader)) {
        CloseHandle(hFile); return false;
    }

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) { CloseHandle(hFile); return false; }

    const uint8_t* base = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hMap); CloseHandle(hFile); return false; }

    bool ok = true;
    const FileHeader* h = (const FileHeader*)base;
    if (memcmp(h->magic, "LTWT", 4) != 0 || h->endian != 0xEE || h->prec != 0) ok = false;

    // 名字 → 目标张量（参数表 + extras 合并）
    std::unordered_map<std::string, Tensor*> targets;
    if (ok) {
        for (auto& kv : reg.all()) targets[kv.first] = kv.second.value;
        for (auto& e : extras) targets[e.first] = e.second;
    }

    size_t off = sizeof(FileHeader);
    uint32_t loaded = 0;
    if (ok) {
        for (uint32_t i = 0; i < h->count && ok; ++i) {
            if (off + 4 > (size_t)sz.QuadPart) { ok = false; break; }
            uint32_t nl; memcpy(&nl, base + off, 4); off += 4;
            if (off + nl + 16 > (size_t)sz.QuadPart) { ok = false; break; }
            std::string name((const char*)base + off, nl); off += nl;
            int64_t rows, cols;
            memcpy(&rows, base + off, 8); off += 8;
            memcpy(&cols, base + off, 8); off += 8;
            size_t nbytes = sizeof(float) * (size_t)rows * (size_t)cols;
            if (off + nbytes > (size_t)sz.QuadPart) { ok = false; break; }
            auto it = targets.find(name);
            if (it == targets.end()) { ok = false; break; }          // 未知名字即失败
            Tensor& t = *it->second;
            if (t.rows() != rows || t.cols() != cols) { ok = false; break; }
            memcpy(t.data(), base + off, nbytes); off += nbytes;
            ++loaded;
        }
        if (loaded != h->count) ok = false;
    }

    UnmapViewOfFile(base);
    CloseHandle(hMap);
    CloseHandle(hFile);
    return ok;
}

}
