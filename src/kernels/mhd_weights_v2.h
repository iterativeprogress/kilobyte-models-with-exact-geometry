#ifndef MHD_WEIGHTS_V2_H
#define MHD_WEIGHTS_V2_H

/*
 * mhd_weights_v2.h — Exact Zero-Padding .rodata.weights_v2 Structs & ABI
 *
 * Matches src/ARCHITECTURE_MATH_SPEC.md §3.3 and src/math_compiler_v2.md §8.3
 * with ZERO-float residual across all 6 Pareto capacity tiers:
 *   - MHD-512B :    128 f32 =     512 B (closed-form symbolic law)
 *   - MHD-4K   :    996 f32 =   3,984 B (4, 4, 4, 3; H=10; n_s=4; r_L=2, r_M=2)
 *   - MHD-32K  :  8,043 f32 =  32,172 B (15,15,15,8; H=26; n_s=8; r_L=4, r_M=4)
 *   - MHD-64K  : 16,198 f32 =  64,792 B (21,21,21,11; H=36; n_s=10; r_L=6, r_M=6) [Primary]
 *   - MHD-128K : 32,297 f32 = 129,188 B (30,30,30,16; H=48; n_s=12; r_L=8, r_M=8)
 *   - MHD-256K : 62,294 f32 = 249,176 B (40,40,40,24; H=64; n_s=16; r_L=10, r_M=10)
 *
 * Note: _Alignas(64) is placed on the OBJECT definition (NOT the typedef)
 * so sizeof(MhdWeights512B) == 512 and sizeof(MhdWeights4K) == 3984 remain exact!
 */

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define MHD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define MHD_ALIGNAS64 alignas(64)
#else
#define MHD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define MHD_ALIGNAS64 _Alignas(64)
#endif

#if defined(__APPLE__)
#define MHD_RODATA_V2_SECTION __attribute__((section("__TEXT,__rodata_v2"), used))
#else
#define MHD_RODATA_V2_SECTION __attribute__((section(".rodata.weights_v2"), used))
#endif

/* Exact active parameter counts & byte sizes */
#define MHD_512B_FLOATS   128
#define MHD_4K_FLOATS     996
#define MHD_32K_FLOATS   8043
#define MHD_64K_FLOATS  16198
#define MHD_128K_FLOATS 32297
#define MHD_256K_FLOATS 62294

#define MHD_512B_BYTES    (MHD_512B_FLOATS * 4)
#define MHD_4K_BYTES      (MHD_4K_FLOATS * 4)
#define MHD_32K_BYTES     (MHD_32K_FLOATS * 4)
#define MHD_64K_BYTES     (MHD_64K_FLOATS * 4)
#define MHD_128K_BYTES    (MHD_128K_FLOATS * 4)
#define MHD_256K_BYTES    (MHD_256K_FLOATS * 4)

/* Grade-pure input feature counts: 19/8/4/4 (+ sym-traceless passed separately if needed) */
#define MHD_FEAT_S_IN 19
#define MHD_FEAT_V_IN  8
#define MHD_FEAT_B_IN  4
#define MHD_FEAT_P_IN  4
#define MHD_FEAT_FLAT_FLOATS (MHD_FEAT_S_IN + 3 * MHD_FEAT_V_IN + 3 * MHD_FEAT_B_IN + MHD_FEAT_P_IN) /* 59 */

/* Tier IDs */
#define MHD_TIER_512B  0
#define MHD_TIER_4K    1
#define MHD_TIER_32K   2
#define MHD_TIER_64K   3
#define MHD_TIER_128K  4
#define MHD_TIER_256K  5

/* Phase A scratch channels (per voxel, SoA): Psi_rev[3], E_rev[3], nu_w_sym[6], eta_sym[6] */
#define MHD_PHASEA_CHANNELS 18
/* State channels (per voxel, SoA): ux, uy, uz, bx, by, bz, r */
#define MHD_STATE_CHANNELS   7
/* FP64 reduction slots: {n1, n2, I_loc, Dz_sq, max_tr, diss} */
#define MHD_RED6_COUNT       6

#ifdef __cplusplus
extern "C" {
#endif

/* Zero-copy GPU/CPU DNS coupling configuration matching math_compiler_v2.md §8.4 */
typedef struct {
    float nu;
    float eta;
    float dt;
    float h_grid;
    float delta_cut;
    float k_c;
    float eps_delta;
    float eps_nu;
    float eps_eta;
    float eps_r;
    int   Nx;
    int   Ny;
    int   Nz;
    int   tier_id;    /* 0=512B, 1=4K, 2=32K, 3=64K, 4=128K, 5=256K */
    int   fast_math;  /* 0=IEEE strict, 1=rcp+1NR */
} MhdClosureConfig;

/* Tier 0: MHD-512B (128 f32 = 512 B exact) — closed-form symbolic law */
typedef struct {
    float sym_emf_psi[16]; /* Germano skips, EMF alpha/beta/gamma/delta/zeta, Psi_rev lin */
    float sym_tau[24];     /* B_u[9], B_b[9], 6 scalar modulation weights */
    float pade[32];        /* 4 positive rational Padé curves (8 f32 each) */
    float shell[16];       /* 4 Chebyshev-3 radial shell coeff sets (S2b/S4) */
    float phys[16];        /* alpha_tilde, gamma_gyro, h_step, h_max_cap + 12 eq gains */
    float proj[24];        /* compact output residual projection */
} MhdWeights512B;

MHD_STATIC_ASSERT(sizeof(MhdWeights512B) == MHD_512B_BYTES, "MhdWeights512B must be exactly 512 bytes");

/* Tier 1: MHD-4K (4, 4, 4, 3; H=10; n_s=4; r_L=2, r_M=2) -> 996 f32 = 3,984 B exact */
typedef struct {
    float p_lift[136];
    float p_W[57];
    float p_gate[453];
    float p_Wloc[36];
    float p_spec[144];
    float p_gp[56];
    float p_out[114];
} MhdWeights4K;

MHD_STATIC_ASSERT(sizeof(MhdWeights4K) == MHD_4K_BYTES, "MhdWeights4K must be exactly 3984 bytes");

/* Tier 2: MHD-32K (15, 15, 15, 8; H=26; n_s=8; r_L=4, r_M=4) -> 8,043 f32 = 32,172 B exact */
typedef struct {
    float p_lift[497];
    float p_W[739];
    float p_gate[3371];
    float p_Wloc[396];
    float p_spec[1952];
    float p_gp[690];
    float p_out[398];
} MhdWeights32K;

MHD_STATIC_ASSERT(sizeof(MhdWeights32K) == MHD_32K_BYTES, "MhdWeights32K must be exactly 32172 bytes");

/* Tier 3: MHD-64K [Primary] (21, 21, 21, 11; H=36; n_s=10; r_L=6, r_M=6) -> 16,198 f32 = 64,792 B exact */
typedef struct {
    float p_lift[695];
    float p_W[1444];
    float p_gate[6322];
    float p_Wloc[759];
    float p_spec[5080];
    float p_gp[1344];
    float p_out[554];
} MhdWeights64K;

MHD_STATIC_ASSERT(sizeof(MhdWeights64K) == MHD_64K_BYTES, "MhdWeights64K must be exactly 64792 bytes");

/* Tier 4: MHD-128K (30, 30, 30, 16; H=48; n_s=12; r_L=8, r_M=8) -> 32,297 f32 = 129,188 B exact */
typedef struct {
    float p_lift[994];
    float p_W[2956];
    float p_gate[11698];
    float p_Wloc[1531];
    float p_spec[11568];
    float p_gp[2760];
    float p_out[790];
} MhdWeights128K;

MHD_STATIC_ASSERT(sizeof(MhdWeights128K) == MHD_128K_BYTES, "MhdWeights128K must be exactly 129188 bytes");

/* Tier 5: MHD-256K (40, 40, 40, 24; H=64; n_s=16; r_L=10, r_M=10) -> 62,294 f32 = 249,176 B exact */
typedef struct {
    float p_lift[1336];
    float p_W[5376];
    float p_gate[20976];
    float p_Wloc[2760];
    float p_spec[25664];
    float p_gp[5120];
    float p_out[1062];
} MhdWeights256K;

MHD_STATIC_ASSERT(sizeof(MhdWeights256K) == MHD_256K_BYTES, "MhdWeights256K must be exactly 249176 bytes");

#ifdef __cplusplus
}
#endif

#endif /* MHD_WEIGHTS_V2_H */
