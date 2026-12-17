// q4e_repack.cuh: the load-time repacking of GGUF IQ superblocks into q4e's card layouts (q4e_iq.cuh). Moved out of
// q4e.cu so tests/test_iq_dec32.cu can exercise the exact production code (round-trip of raw GGUF superblocks).
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "q4e_kern.cuh"

namespace q4e {

// IQ3_S superblocks (110 bytes: d | qs[64] | qh[8] | signs[32] | scales[4]) into q4e's 112 (qs | signs | qh | scales | d | pad 2,
// q4e_iq.cuh): a quarter's bytes in aligned loads
std::vector<uint8_t> repack_iq3s(const std::vector<uint8_t>& in) {
    if (in.size() % 110) throw std::runtime_error("q4e: IQ3_S bytes not whole superblocks");
    const size_t n = in.size() / 110;
    std::vector<uint8_t> out(n * IQ3S_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + 110 * i;
        uint8_t* d = out.data() + IQ3S_SB * i;
        std::memcpy(d + IQ3S_QS, s + 2, 64);
        std::memcpy(d + IQ3S_SG, s + 74, 32);
        std::memcpy(d + IQ3S_QH, s + 66, 8);
        std::memcpy(d + IQ3S_SC, s + 106, 4);
        std::memcpy(d + IQ3S_D, s, 2);
    }
    return out;
}
// ISTA's low-bit experts (15 Dec 2026, compact 15 Dec): raw 66-98 byte superblocks into the compact layouts of q4e_iq.cuh
// (4-byte aligned, one superblock per record; the 16-byte quarter data first, then the shared auxiliary bytes once).
std::vector<uint8_t> repack_iq(int ty, const std::vector<uint8_t>& in) {
    const int raw = ty == T_IQ3_XXS ? 98 : ty == T_IQ2_XXS ? 66 : ty == T_IQ2_XS ? 74 : ty == T_IQ2_S ? 82 : ty == T_IQ1_M ? 56 : 0;
    if (!raw) throw std::runtime_error("repack_iq: not an IQ1_M/IQ2/IQ3_XXS type: " + std::to_string(ty));
    if (in.size() % raw) throw std::runtime_error("repack_iq: bytes not whole superblocks");
    const size_t n = in.size() / raw;
    const int sb = iq_sb_bytes(ty);
    std::vector<uint8_t> out(n * sb, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + raw * i;
        uint8_t* o = out.data() + sb * i;
        if (ty == T_IQ1_M) {
            uint16_t sc[4];
            for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) (s[48 + 2 * j] | (s[48 + 2 * j + 1] << 8));
            const uint16_t d16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
            for (int q = 0; q < 4; ++q) {
                uint8_t* r = o + 16 * q;
                std::memcpy(r + 0, s + 8 * q, 4);        // block 2q: qs[4]
                std::memcpy(r + 4, s + 8 * q + 4, 4);    // block 2q+1: qs[4]
                std::memcpy(r + 8, s + 32 + 4 * q, 4);   // qh[2] of both blocks
                const uint16_t scq = (uint16_t) (s[48 + 2 * q] | (s[48 + 2 * q + 1] << 8));
                r[12] = (uint8_t) (scq & 0xFF);
                r[13] = (uint8_t) (scq >> 8);
                r[14] = (uint8_t) (d16 & 0xFF);
                r[15] = (uint8_t) (d16 >> 8);
            }
        } else if (ty == T_IQ3_XXS) {   // 100 bytes: a[4] 16B | aux pairs 8B*4 | d16
            for (int q = 0; q < 4; ++q) {
                uint8_t* r = o + 16 * q;
                const int ib0 = 2 * q, ib1 = 2 * q + 1;
                std::memcpy(r + 0, s + 2 + 8 * ib0, 8);    // block 2q codes (a.x, a.y)
                std::memcpy(r + 8, s + 2 + 8 * ib1, 8);    // block 2q+1 codes (a.z, a.w)
                uint8_t* pa = o + 64 + 8 * q;
                std::memcpy(pa + 0, s + 66 + 4 * ib0, 4);  // aux block 2q
                std::memcpy(pa + 4, s + 66 + 4 * ib1, 4);  // aux block 2q+1
            }
            std::memcpy(o + 96, s, 2);                     // d
        } else if (ty == T_IQ2_XXS) {   // 68 bytes: a[4] 16B | d16
            for (int q = 0; q < 4; ++q) {
                uint8_t* r = o + 16 * q;
                const int ib0 = 2 * q, ib1 = 2 * q + 1;
                std::memcpy(r + 0, s + 2 + 8 * ib0, 4);    // block 2q code word (a.x)
                std::memcpy(r + 4, s + 2 + 8 * ib0 + 4, 4);   // block 2q aux (a.y)
                std::memcpy(r + 8, s + 2 + 8 * ib1, 4);    // block 2q+1 code word (a.z)
                std::memcpy(r + 12, s + 2 + 8 * ib1 + 4, 4);  // block 2q+1 aux (a.w)
            }
            std::memcpy(o + 64, s, 2);                     // d
        } else if (ty == T_IQ2_XS) {    // 76 bytes: a[4] 16B | scale pairs 2B*4 | d16
            for (int q = 0; q < 4; ++q) {
                uint8_t* r = o + 16 * q;
                const int ib0 = 2 * q, ib1 = 2 * q + 1;
                std::memcpy(r + 0, s + 2 + 8 * ib0, 8);    // block 2q's 4 entries
                std::memcpy(r + 8, s + 2 + 8 * ib1, 8);    // block 2q+1's 4 entries
                o[64 + 2 * q] = s[66 + ib0];
                o[64 + 2 * q + 1] = s[66 + ib1];
            }
            std::memcpy(o + 72, s, 2);                     // d
        } else {                        // IQ2_S, 84 bytes: a[4] 16B | qh[8] | sc[8] | d16
            for (int q = 0; q < 4; ++q) {
                uint8_t* r = o + 16 * q;
                const int ib0 = 2 * q, ib1 = 2 * q + 1;
                std::memcpy(r + 0, s + 2 + 4 * ib0, 4);    // block 2q index lows (a.x)
                std::memcpy(r + 4, s + 2 + 4 * ib1, 4);    // block 2q+1 index lows (a.y)
                std::memcpy(r + 8, s + 34 + 4 * ib0, 4);   // block 2q signs (a.z)
                std::memcpy(r + 12, s + 34 + 4 * ib1, 4);  // block 2q+1 signs (a.w)
            }
            std::memcpy(o + 64, s + 66, 8);                // qh[8]
            std::memcpy(o + 72, s + 74, 8);                // sc[8]
            std::memcpy(o + 80, s, 2);                     // d
        }
    }
    return out;
}

}  // namespace q4e
