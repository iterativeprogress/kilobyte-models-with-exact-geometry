/*
 * mhd_cl30_avx512.c — Bare-Metal 3D Helical MHD Metriplectic Cl(3,0) C11 Kernel
 *
 * Implements:
 *   1. Exact .rodata.weights_v2 (__TEXT,__rodata_v2 on macOS) default compiled tables:
 *      MHD-512B (512 B) + MHD-4K (3,984 B) = 4,496 B exact, 0 B writable .data/.bss.
 *   2. Square-root-free Variant C Cayley-Rodrigues rotor sandwich (7 mul + 15 fma + 1 div,
 *      0 vsqrtps, overflow-safe Householder guard for |Omega| >= 1e18).
 *   3. Single-point B=1..65,536 MHD-512B (< 1 us AVX-512 target) & MHD-4K evaluators
 *      (dual #ifdef __AVX512F__ + portable C11 scalar fallback, zero heap, zero expf/sqrtf).
 *   4. Zero-FFT full-grid Germano-Leonard (centered covariance, zero U_0/B_0 cancellation),
 *      central-FD curl_h / div_h, (S2a) Skew Relaxation-RK2, and (S3) curl-curl PSD
 *      (Lean-identical Lambda_max = (4/h_grid^2) max_x max(tr nu_w, tr eta), shared tau_eff,
 *      double[6] FP64 cancellation-free Delta_E_diss = tau_eff*I_loc - 0.5*tau_eff^2*Dz_sq,
 *      canonical non-negative r = +sqrt(2*e_sgs) >= 0).
 *   5. MHD Gate 0 discrete index/wrap/Nyquist helpers (exact bitwise parity with Python).
 */

#include "mhd_weights_v2.h"

#include <math.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic compiled default weights in dedicated read-only section.
 * Packed in a single composite struct (w512 at offset 0 [512 B = 8*64], w4k at offset 512 [3,984 B])
 * so GCC/Clang cannot reorder symbols or insert inter-symbol _Alignas(64) padding (exact 4,496 B!). */
typedef struct {
    MhdWeights512B w512;
    MhdWeights4K   w4k;
} MhdDefaultRodataPack;

MHD_STATIC_ASSERT(sizeof(MhdDefaultRodataPack) == (MHD_512B_BYTES + MHD_4K_BYTES),
                  "MhdDefaultRodataPack must be exactly 4496 bytes with zero padding");
MHD_STATIC_ASSERT(offsetof(MhdDefaultRodataPack, w4k) == MHD_512B_BYTES,
                  "w4k must start at 64-byte aligned offset 512");

MHD_ALIGNAS64 const MhdDefaultRodataPack mhd_default_rodata MHD_RODATA_V2_SECTION = {
    .w512 = {
    .sym_emf_psi = {
        5.00000000e-01f, 5.00000000e-01f, 2.50000000e-01f, 1.00000001e-01f, 1.19999997e-01f, 7.99999982e-02f,
        5.00000007e-02f, 1.99999996e-02f, 3.99999991e-02f, 2.99999993e-02f, 1.99999996e-02f, 5.00000007e-02f,
        5.00000007e-02f, 3.99999991e-02f, 5.99999987e-02f, 2.99999993e-02f
    },
    .sym_tau = {
        2.59056896e-01f, -3.10634933e-02f, 5.55282347e-02f, 6.04338665e-03f, 2.85997421e-01f, -4.80590155e-03f,
        -1.67861860e-02f, 1.00475049e-03f, 2.82848001e-01f, 1.99826688e-01f, -1.71389282e-02f, -1.95983946e-02f,
        -3.73782683e-03f, 1.74928024e-01f, 4.29220758e-02f, 3.67219094e-03f, 1.28751146e-02f, 2.17774525e-01f,
        1.50000006e-01f, 1.00000001e-01f, 5.00000007e-02f, 7.99999982e-02f, 3.99999991e-02f, 2.99999993e-02f
    },
    .pade = {
        9.99999978e-03f, 2.50000000e-01f, 1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f,
        1.00000000e+00f, 0.00000000e+00f, 9.99999978e-03f, 3.00000012e-01f, 1.19999997e-01f, 3.99999991e-02f,
        3.00000012e-01f, 1.00000001e-01f, 1.00000000e+00f, 0.00000000e+00f, 9.99999978e-03f, 3.49999994e-01f,
        1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f, 1.00000000e+00f, 0.00000000e+00f,
        9.99999978e-03f, 4.00000006e-01f, 1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f,
        1.00000000e+00f, 0.00000000e+00f
    },
    .shell = {
        -1.49879873e-01f, 5.50731272e-02f, 6.33164272e-02f, 4.43122983e-02f, -5.33418320e-02f, 8.13307539e-02f,
        7.70239457e-02f, 3.72497141e-02f, 7.78427050e-02f, -2.18417924e-02f, -3.51287425e-02f, -3.89912017e-02f,
        -1.31193340e-01f, -7.37611726e-02f, 9.79141816e-02f, -4.78054211e-03f
    },
    .phys = {
        2.39999995e-01f, 6.99999988e-01f, 1.80000007e-01f, 5.00000000e-01f, 1.68832541e-01f, 1.72133788e-01f,
        1.70877203e-01f, 5.20166345e-02f, 1.17465362e-01f, 2.04537809e-01f, 1.21451057e-01f, 1.62930220e-01f,
        1.86214730e-01f, 1.21115439e-01f, 1.37415096e-01f, 1.20410293e-01f
    },
    .proj = {
        2.37966888e-02f, -1.02494240e-01f, 8.67312402e-02f, -1.48248315e-01f, -6.23923093e-02f, 9.97754037e-02f,
        7.99555779e-02f, -1.27686456e-01f, 8.26981887e-02f, 2.73221992e-02f, 3.95962447e-02f, -9.39605460e-02f,
        1.23608306e-01f, -1.74947470e-01f, 1.91266008e-03f, -4.34007943e-02f, -9.92695913e-02f, -1.34874880e-01f,
        -4.47583012e-02f, 7.17856735e-02f, -1.56942040e-01f, -2.05323119e-02f, -1.18088821e-04f, 5.88234439e-02f
    }
    },
    .w4k = {
    .p_lift = {
        -1.80268198e-01f, 3.58224325e-02f, -1.31265268e-01f, -1.59410059e-01f, -4.21072394e-02f, 1.37760863e-01f,
        -1.79158643e-01f, -1.73383933e-02f, 1.12032175e-01f, -1.02043979e-01f, -3.07158567e-02f, 1.32792681e-01f,
        4.28695083e-02f, 8.68386701e-02f, 1.05492055e-01f, 7.66698718e-02f, -8.09828006e-03f, 1.50537044e-01f,
        -2.46076770e-02f, 8.91216025e-02f, 7.88672641e-02f, 9.59320217e-02f, 2.65742894e-02f, 1.73362240e-01f,
        -1.00080065e-01f, 4.98429947e-02f, -1.14766240e-01f, 5.32751065e-03f, 1.10884868e-01f, 1.25578582e-01f,
        -1.60064474e-02f, -3.75782661e-02f, 1.53874859e-01f, -9.21890512e-03f, 1.00280218e-01f, 9.16835591e-02f,
        -1.52718022e-01f, -1.21417874e-02f, -6.91826269e-02f, -1.93308089e-02f, -8.86616036e-02f, -1.09003559e-01f,
        -5.22224717e-02f, -6.78793192e-02f, 9.49241146e-02f, 8.05316865e-02f, 1.30738214e-01f, 9.97460857e-02f,
        7.01808557e-02f, -3.89318168e-02f, 7.64644518e-02f, -2.57247984e-02f, -1.42230138e-01f, 4.39857133e-02f,
        5.00474963e-03f, 3.73836718e-02f, -4.76351380e-02f, 2.50006597e-02f, -1.00424767e-01f, -2.39964679e-01f,
        1.48057714e-01f, 4.50086705e-02f, 1.23329781e-01f, 9.82361808e-02f, -7.22158104e-02f, 1.28018379e-01f,
        -5.14058582e-02f, 1.48529977e-01f, 1.76367074e-01f, -2.07884386e-02f, 3.19602378e-02f, -1.14192761e-01f,
        1.75325021e-01f, -1.60303146e-01f, 8.72079730e-02f, 1.01215422e-01f, 1.87806897e-02f, 6.57566711e-02f,
        -4.74855788e-02f, 7.38242120e-02f, -1.53350160e-01f, -4.46786880e-02f, 6.87429160e-02f, -8.26633652e-04f,
        -1.59546770e-02f, 7.50032514e-02f, 4.20881137e-02f, -1.18247025e-01f, 2.71535255e-02f, 1.16518557e-01f,
        -4.59607989e-02f, -9.99036059e-02f, -4.40641074e-04f, -1.03249215e-01f, 4.83437674e-03f, 5.08083366e-02f,
        1.74129248e-01f, 1.64329305e-01f, 9.34991315e-02f, 1.34411231e-01f, 8.70991945e-02f, 5.31211384e-02f,
        1.74245238e-02f, 2.20584944e-02f, 6.13780394e-02f, 6.03463948e-02f, -7.31655657e-02f, 2.35953275e-02f,
        1.00827813e-01f, 5.19515201e-03f, 5.66656180e-02f, -1.08278193e-01f, 7.19735920e-02f, -2.05189139e-01f,
        -1.25787809e-01f, 1.68708578e-01f, 1.13319002e-01f, 1.46993864e-02f, -3.92143130e-02f, 2.39541512e-02f,
        -8.73759687e-02f, 5.21089919e-02f, -1.00191437e-01f, 1.27168521e-01f, -1.56162931e-02f, -3.05263996e-02f,
        -2.12077908e-02f, -3.34647968e-02f, -3.53167839e-02f, 5.75667731e-02f, 2.95931488e-01f, 1.40672117e-01f,
        6.22049347e-02f, -3.54242027e-02f, -2.17436254e-03f, 2.88441516e-02f
    },
    .p_W = {
        -9.75245424e-03f, 2.95267571e-02f, -9.66988504e-03f, 1.85688943e-01f, -1.74304098e-02f, 1.75580621e-01f,
        1.96407400e-02f, -9.90898907e-02f, -2.44107377e-02f, 2.88665742e-02f, 4.19817828e-02f, 5.29299565e-02f,
        1.06464550e-01f, -1.46126628e-01f, -2.92262826e-02f, -2.19313890e-01f, 1.15660235e-01f, -1.01454109e-01f,
        -1.13651402e-01f, 1.19819701e-01f, -9.62158516e-02f, -2.14483544e-01f, 9.94304754e-03f, -7.71200331e-03f,
        1.72769232e-03f, 1.45741746e-01f, 2.48564810e-01f, 2.15046108e-04f, -1.05649114e-01f, -7.03374892e-02f,
        -2.61372030e-01f, 7.12790117e-02f, 1.77794755e-01f, 8.82546827e-02f, -1.54711023e-01f, -1.47542283e-01f,
        -2.10641876e-01f, 5.49165681e-02f, -5.55656515e-02f, 2.55623274e-02f, 8.14318061e-02f, 4.56247516e-02f,
        -2.38542594e-02f, -2.93702632e-02f, -2.13073138e-02f, 9.51095670e-02f, 9.05467197e-02f, -4.87403050e-02f,
        4.58292849e-02f, 2.24035889e-01f, -1.01747110e-01f, 1.02400802e-01f, -1.57827303e-01f, -6.73519149e-02f,
        -7.14357495e-02f, 6.75009415e-02f, -1.33234352e-01f
    },
    .p_gate = {
        1.43850684e-01f, -2.30104193e-01f, -7.24691572e-03f, -6.58224151e-02f, 2.80341376e-02f, 1.64328501e-01f,
        9.10652243e-03f, -1.24318928e-01f, -8.65058377e-02f, -2.25491107e-01f, 1.44497693e-01f, 1.13798983e-01f,
        -1.06680304e-01f, 3.60109024e-02f, 5.40956222e-02f, 3.30091417e-02f, -1.40435740e-01f, -1.22251056e-01f,
        4.46189046e-02f, -1.71077028e-01f, 3.01952541e-01f, -2.11333297e-02f, 7.90771246e-02f, -2.42524184e-02f,
        4.88672815e-02f, -1.51449423e-02f, 6.40922636e-02f, -6.98933899e-02f, -1.47977108e-02f, 9.44695144e-04f,
        -9.40692797e-02f, 7.03981370e-02f, 2.60937326e-02f, 6.85138181e-02f, -2.99763214e-02f, -1.61055312e-01f,
        8.24465156e-02f, -3.89908925e-02f, -2.11473972e-01f, 9.83525217e-02f, -2.00534612e-02f, 8.24127719e-02f,
        -9.15882885e-02f, 6.14924803e-02f, -1.01206876e-01f, 8.89574140e-02f, 7.31083751e-02f, -5.92584759e-02f,
        2.09795594e-01f, -7.56855235e-02f, -2.87784696e-01f, 1.82370827e-01f, -1.90188251e-02f, -1.93928052e-02f,
        -8.95895436e-03f, 7.11671859e-02f, 2.01946929e-01f, -4.57434990e-02f, 5.26051782e-03f, -3.32008675e-02f,
        4.30402197e-02f, -8.98193941e-02f, 1.05491549e-01f, -2.02752054e-01f, -3.93226556e-02f, 1.64284572e-01f,
        1.14639126e-01f, 3.85557738e-04f, 5.46137765e-02f, 5.63646741e-02f, -1.59622729e-01f, -4.07895930e-02f,
        1.90482840e-01f, -1.30231902e-01f, -1.95045978e-01f, 7.81939030e-02f, 1.43273607e-01f, -4.18121926e-02f,
        1.26527157e-02f, 6.82860836e-02f, -7.96615630e-02f, 1.73203319e-01f, 1.33329347e-01f, 4.93212193e-02f,
        6.34130463e-02f, -3.44846286e-02f, 5.12294210e-02f, 1.32468283e-01f, -1.06308527e-01f, 2.77457511e-05f,
        4.73464504e-02f, -3.71057205e-02f, 8.85115750e-03f, 5.70666529e-02f, -7.06497133e-02f, -1.75812259e-01f,
        -9.10971016e-02f, -1.75400451e-02f, 3.13433819e-02f, -6.09931862e-03f, -1.56225339e-01f, 6.77212328e-02f,
        -4.46429849e-02f, 1.05188929e-01f, -5.85915446e-02f, 1.79582182e-02f, -4.76604290e-02f, 9.86907631e-02f,
        4.12761942e-02f, 8.18820000e-02f, -1.06968105e-01f, 3.19089703e-02f, 4.08806913e-02f, -1.12230822e-01f,
        1.02531649e-01f, -4.75755483e-02f, 1.26580924e-01f, 9.38752890e-02f, -5.61795905e-02f, -2.13351458e-01f,
        5.69889508e-02f, -1.25877932e-01f, -1.20169379e-01f, -1.17528535e-01f, 1.98643133e-01f, 1.20083213e-01f,
        -1.69774130e-01f, 3.79875228e-02f, -8.16878974e-02f, -1.51720382e-02f, -1.61231503e-01f, -1.97658017e-02f,
        7.33489022e-02f, 1.17830299e-01f, 1.50147513e-01f, 1.43900290e-01f, -5.17438091e-02f, 3.08472991e-01f,
        -3.77798104e-03f, 3.30164912e-03f, -6.91495836e-02f, -2.60000408e-01f, 1.07733114e-02f, -2.69583821e-01f,
        2.29325816e-01f, -6.16294146e-02f, -7.90575072e-02f, 6.00302219e-02f, -5.23349307e-02f, 1.19880617e-01f,
        -3.40160839e-02f, -6.28620535e-02f, 1.42817169e-01f, 1.40910313e-01f, -1.29309058e-01f, 1.03550032e-01f,
        -2.03520417e-01f, -8.16129670e-02f, -7.59053454e-02f, 1.13387279e-01f, -1.32904738e-01f, 1.48637772e-01f,
        8.09146166e-02f, 2.12832555e-01f, 7.38169104e-02f, -1.42478002e-02f, -1.34612128e-01f, -1.32505417e-01f,
        1.15474612e-01f, -8.32865834e-02f, 8.10487643e-02f, -2.42768228e-02f, -2.14410022e-01f, -1.51776150e-02f,
        -1.05944257e-02f, -3.93170230e-02f, -1.64264902e-01f, -1.02316789e-01f, 1.76157318e-02f, 1.87733963e-01f,
        -6.36900514e-02f, 9.83798429e-02f, 8.58702511e-03f, -8.95044506e-02f, -1.39359221e-01f, 5.28353117e-02f,
        1.54877342e-02f, -7.03149363e-02f, 3.58039923e-02f, 2.39486337e-01f, 3.60687710e-02f, -7.58514330e-02f,
        3.82306755e-01f, 1.50839254e-01f, -1.32490933e-01f, 2.39141434e-02f, -1.55289128e-01f, 4.24511246e-02f,
        -1.39304817e-01f, 7.51873106e-02f, 9.15298611e-02f, 8.83570239e-02f, 1.37907773e-01f, 4.34882864e-02f,
        -2.11590245e-01f, -1.37889802e-01f, -2.14204490e-02f, -2.35150024e-01f, 1.00370564e-01f, -1.13639653e-01f,
        -7.40172192e-02f, 3.05852443e-02f, 1.68453038e-01f, -1.17883440e-02f, -4.32733893e-02f, 1.77793756e-01f,
        3.08094337e-03f, 4.95920256e-02f, -7.02001825e-02f, -4.63377237e-02f, -6.05245195e-02f, 8.18769932e-02f,
        -1.80619881e-02f, -1.03835300e-01f, -1.29324868e-01f, -1.95711002e-01f, 9.25155059e-02f, -1.08051561e-02f,
        -1.20636098e-01f, 1.24488780e-02f, -1.63718268e-01f, 2.00492404e-02f, 8.16834217e-04f, -1.85848638e-01f,
        -7.37540945e-02f, -1.72539160e-01f, -5.02329553e-03f, 1.73380766e-02f, -1.79915950e-01f, -1.17752425e-01f,
        -1.36060253e-01f, 2.93744020e-02f, 1.12114642e-02f, -1.23784307e-03f, 1.97332799e-02f, -2.45619431e-01f,
        -5.54121584e-02f, -1.15540512e-01f, -7.56869763e-02f, -1.40689448e-01f, 1.36921838e-01f, -2.71692097e-01f,
        -5.20155653e-02f, -2.48278007e-01f, 7.57290646e-02f, 8.69977623e-02f, -8.17253590e-02f, -4.11082641e-04f,
        1.38135836e-01f, -4.03907299e-02f, 1.69649392e-01f, 6.79419860e-02f, 6.28713220e-02f, 9.25381631e-02f,
        -1.95801370e-02f, -6.44470900e-02f, -1.51467934e-01f, -1.04961107e-02f, 1.34024575e-01f, 3.13201509e-02f,
        1.37497216e-01f, 8.33400115e-02f, -1.56841189e-01f, 1.45906851e-01f, -1.07063711e-01f, 3.19777243e-02f,
        -3.58561277e-02f, 1.13184117e-02f, -2.02188753e-02f, -5.66952080e-02f, -2.57101476e-01f, -1.32360294e-01f,
        1.29324663e-02f, -1.49482936e-01f, -9.15133506e-02f, 1.45077519e-02f, -1.43931434e-01f, -1.29229650e-01f,
        7.15279505e-02f, 1.12263635e-01f, 1.01844646e-01f, -1.92383990e-01f, 1.25994503e-01f, 1.78884566e-02f,
        -1.69378027e-01f, 2.15573654e-01f, -1.90636650e-01f, -1.61580238e-02f, 1.20461220e-02f, -1.55806720e-01f,
        -1.16297618e-01f, 1.19309612e-02f, -1.39683604e-01f, -5.58297709e-02f, 3.06428261e-02f, 4.52436544e-02f,
        3.75322178e-02f, -6.89515993e-02f, -5.95568232e-02f, 2.10238136e-02f, -6.98804706e-02f, -2.44791880e-01f,
        -4.38185036e-02f, -1.89460620e-01f, -5.92826400e-03f, -1.82568595e-01f, -1.34065151e-01f, -1.58941045e-01f,
        1.37525126e-01f, -2.75060236e-02f, 9.60531831e-02f, 9.05312300e-02f, 1.99335113e-01f, -8.71828347e-02f,
        -2.17686296e-01f, 3.18690464e-02f, -8.80895369e-03f, 1.90058798e-01f, 3.25694978e-02f, 1.03071883e-01f,
        6.59356490e-02f, 1.15035199e-01f, -6.12411946e-02f, -5.92857637e-02f, -7.80007616e-02f, 3.45113248e-01f,
        -6.06748648e-02f, -8.78713802e-02f, 9.83453393e-02f, -5.28475977e-02f, -1.03160404e-01f, 4.93855625e-02f,
        -5.43350726e-02f, 2.68957857e-02f, 6.46229312e-02f, 2.04864308e-01f, -5.13037220e-02f, -1.88317433e-01f,
        -8.39010254e-02f, 1.07273661e-01f, -1.63946170e-02f, -6.10778220e-02f, 1.99538432e-02f, -4.23433706e-02f,
        -4.32322696e-02f, -4.51337621e-02f, -6.76032826e-02f, -6.01878762e-02f, 3.70833799e-02f, -1.08370744e-02f,
        -2.48178348e-01f, 7.01416507e-02f, 1.28056437e-01f, 1.36900082e-01f, -1.35637969e-01f, 3.52609344e-02f,
        -8.61643478e-02f, 9.54060033e-02f, -2.99450960e-02f, 1.33106008e-01f, -6.06037900e-02f, -2.24369273e-01f,
        -3.38589288e-02f, -2.03859106e-01f, 5.79204187e-02f, -3.85307074e-01f, 5.54150790e-02f, 6.42049983e-02f,
        -1.85396507e-01f, -1.34036273e-01f, 1.18909284e-01f, 2.83769872e-02f, -9.14461464e-02f, 5.97200692e-02f,
        -1.31105736e-01f, 1.82124764e-01f, 1.25610173e-01f, -1.44224375e-01f, -8.58360380e-02f, -7.71797448e-02f,
        2.34199762e-02f, 1.61012188e-01f, -1.66616723e-01f, 8.89223963e-02f, -1.44965984e-02f, 2.28241667e-01f,
        -2.31480896e-02f, 1.21427961e-01f, 9.81110632e-02f, 4.27001975e-02f, 1.02274574e-01f, 6.93590790e-02f,
        2.35315487e-02f, 9.65364929e-03f, -9.09787938e-02f, -2.72118628e-01f, 4.31360416e-02f, -9.50714126e-02f,
        -6.37839809e-02f, -6.38074875e-02f, -9.43371281e-02f, -2.92423833e-02f, -2.42290460e-02f, 7.16906339e-02f,
        3.32856290e-02f, -1.43258199e-01f, 6.59753755e-03f, 4.09652712e-03f, 1.22391872e-01f, -8.48486926e-03f,
        1.29794121e-01f, 8.05281401e-02f, 1.04529589e-01f, -3.41518193e-01f, 2.72278965e-01f, 6.26255572e-02f,
        6.11487702e-02f, 2.20916364e-02f, 1.62161842e-01f, 8.86489302e-02f, -9.59297121e-02f, 6.21951260e-02f,
        1.18364409e-01f, 1.95463613e-01f, 7.89162144e-02f, -2.63803378e-02f, 1.16869524e-01f, 1.72285944e-01f,
        -1.06707096e-01f, -8.82815197e-02f, -1.63717978e-02f, 1.38000518e-01f, -1.46205410e-01f, -1.65259585e-01f,
        1.72777742e-01f, -3.97748724e-02f, 1.98498607e-01f, -3.59081589e-02f, 3.68628092e-03f, -7.24746883e-02f,
        -1.12159830e-03f, -1.67116597e-01f, -2.62368619e-01f
    },
    .p_Wloc = {
        -1.72553927e-01f, -1.25289783e-01f, -3.69753167e-02f, -4.18500341e-02f, 1.73324775e-02f, -9.38206017e-02f,
        5.40940464e-03f, -6.50550127e-02f, -5.85608929e-02f, -3.87154962e-03f, 2.14031354e-01f, 1.13746300e-01f,
        1.75795734e-01f, 8.10883865e-02f, 4.32937443e-02f, 7.08749443e-02f, -7.14267418e-02f, -6.87448457e-02f,
        -1.67682722e-01f, 1.78964529e-02f, 6.74788654e-03f, 1.42254114e-01f, -1.06138401e-02f, -2.15935707e-01f,
        -1.38155058e-01f, 2.10798204e-01f, -1.35079697e-01f, -1.94325147e-03f, 2.39315387e-02f, 9.58093032e-02f,
        5.24781421e-02f, -1.11002564e-01f, 4.07758318e-02f, 1.54421151e-01f, -1.66048273e-01f, -1.40683472e-01f
    },
    .p_spec = {
        -3.38051587e-01f, 1.09138936e-01f, 1.97049603e-02f, -1.05555117e-01f, 1.80232637e-02f, -2.43976370e-01f,
        1.34506449e-01f, -6.66258410e-02f, -5.19827232e-02f, 2.44224966e-01f, 7.27672055e-02f, 2.80025024e-02f,
        6.83183596e-02f, 4.13617082e-02f, 9.31223482e-03f, 3.45881850e-01f, -1.26978448e-02f, 3.39859605e-01f,
        -1.93744779e-01f, -5.52905351e-02f, -5.03582014e-05f, -1.61580108e-02f, -4.05407064e-02f, -1.56920776e-01f,
        -1.18272554e-03f, 2.72147059e-01f, 1.04900695e-01f, -7.53830299e-02f, 1.64954543e-01f, -2.75496185e-01f,
        -1.24347182e-02f, -7.85694942e-02f, 7.96182677e-02f, -3.39160822e-02f, -6.55392110e-02f, 1.02971718e-02f,
        -2.25485072e-01f, -7.18292817e-02f, 1.33407310e-01f, 3.30402493e-01f, -1.67615116e-01f, -1.30532622e-01f,
        9.02255327e-02f, -1.10709243e-01f, 8.75043273e-02f, -6.18000180e-02f, -4.27088402e-02f, 1.79836586e-01f,
        6.08306900e-02f, 1.95558846e-01f, 2.34294698e-01f, 4.53741066e-02f, 4.42311168e-03f, 2.48633161e-01f,
        -2.07260072e-01f, -5.99367246e-02f, 5.33304699e-02f, -3.85117158e-02f, -2.29468867e-01f, -4.89357486e-02f,
        8.28912761e-03f, 4.46700081e-02f, 1.90820858e-01f, 1.03173539e-01f, -1.83549896e-01f, 1.81266949e-01f,
        -1.36062399e-01f, 1.03204558e-02f, 1.63052827e-01f, -1.02652274e-01f, 1.29978508e-02f, -5.76108275e-03f,
        1.04017444e-01f, -8.98035094e-02f, 6.97996989e-02f, 3.85170840e-02f, -1.28908530e-01f, 8.26039165e-02f,
        2.16380004e-02f, 6.91216215e-02f, 2.77752019e-02f, -5.79369776e-02f, 4.26048599e-02f, -2.18770579e-01f,
        1.17186494e-01f, -3.20831835e-01f, 7.04864711e-02f, -6.30054697e-02f, -2.63997257e-01f, 7.62121528e-02f,
        -2.04543442e-01f, -1.42814919e-01f, -2.32206002e-01f, -2.12897733e-02f, 5.70662552e-03f, 1.38582394e-01f,
        5.08417748e-03f, 9.94252563e-02f, -5.81091829e-02f, 6.61191344e-02f, -8.59047994e-02f, -3.24141681e-02f,
        2.96882153e-01f, -6.43175468e-02f, -3.05501204e-02f, -1.50748342e-01f, 1.00483466e-02f, 1.11346506e-01f,
        1.39362589e-01f, 7.31880665e-02f, -6.10240474e-02f, -3.89905093e-04f, -1.12944767e-01f, -3.09071481e-01f,
        -1.98614553e-01f, -3.12513597e-02f, 3.24217230e-02f, 8.25186893e-02f, -8.54475349e-02f, 3.94223556e-02f,
        -9.96427014e-02f, 5.41397966e-02f, -1.06213570e-01f, 3.12917009e-02f, 2.29331046e-01f, -8.79024900e-03f,
        -4.11029384e-02f, 1.22236200e-01f, -2.09520161e-01f, -1.00725973e-02f, -1.41207904e-01f, 7.55309239e-02f,
        -4.33646701e-02f, 9.71878022e-02f, -7.33189434e-02f, -8.50621760e-02f, -1.06389493e-01f, -2.61007641e-02f,
        -1.13370597e-01f, -1.99635133e-01f, 3.46455127e-02f, 3.30449566e-02f, -5.96072972e-02f, -1.10769302e-01f
    },
    .p_gp = {
        7.79877556e-03f, -1.46874622e-01f, -7.27057979e-02f, -8.24028254e-02f, -9.89483520e-02f, 1.11353241e-01f,
        -3.00901473e-01f, -1.33290872e-01f, 1.34366587e-01f, -2.28227526e-01f, -3.30960639e-02f, 1.92967340e-01f,
        1.57549009e-01f, 1.68868244e-01f, 3.32907289e-02f, -4.52233590e-02f, -2.78162584e-02f, -5.50627857e-02f,
        1.61322922e-01f, 7.54954070e-02f, -8.82288441e-02f, 3.41864884e-01f, 2.25587144e-01f, -4.14280333e-02f,
        1.17976125e-02f, 5.03962003e-02f, -1.48855090e-01f, 6.48050159e-02f, -7.37869320e-03f, -6.36902824e-02f,
        1.75571799e-01f, -1.41684830e-01f, 8.16658512e-03f, -1.00306846e-01f, -1.14377484e-01f, -9.81547609e-02f,
        -1.33808538e-01f, -5.70681430e-02f, -6.30464312e-03f, 1.15470894e-01f, -1.16547942e-01f, 4.67769094e-02f,
        3.59458663e-02f, -8.95105451e-02f, -2.04767771e-02f, -1.63799822e-01f, -1.28572509e-01f, 2.28726324e-02f,
        5.86124212e-02f, -1.71767950e-01f, 1.74373001e-01f, -1.59912199e-01f, 1.36446301e-02f, -3.83106098e-02f,
        7.13124573e-02f, 5.08742556e-02f
    },
    .p_out = {
        -2.42412701e-01f, 1.02472685e-01f, -6.64484967e-03f, -3.19644362e-02f, -8.34655687e-02f, -1.85692862e-01f,
        1.06206194e-01f, -3.73708718e-02f, 6.51114732e-02f, -1.40521536e-02f, 1.96277261e-01f, -2.15430453e-01f,
        -3.37370373e-02f, 1.03168875e-01f, -9.22131687e-02f, 1.67370200e-01f, -1.29145056e-01f, -1.20609708e-01f,
        -1.56293735e-01f, 1.53531656e-02f, 4.23580874e-03f, 3.31570476e-01f, -8.47421288e-02f, -1.78790614e-01f,
        -2.29719520e-01f, -5.62570766e-02f, -1.88103877e-02f, -1.47900611e-01f, -9.03882161e-02f, 1.15634389e-01f,
        -1.69787973e-01f, -2.45564625e-01f, -4.03195582e-02f, 2.35178590e-01f, 2.67356751e-03f, 1.15950955e-02f,
        6.28726184e-02f, -1.85078532e-01f, 1.50516286e-01f, -2.06532434e-01f, -1.21830240e-01f, -6.41922057e-02f,
        1.52208835e-01f, 3.61682586e-02f, -9.44142565e-02f, -1.82475732e-03f, 5.68606444e-02f, -5.63562065e-02f,
        3.94421294e-02f, 7.34243914e-02f, -8.34612101e-02f, -5.98271601e-02f, -9.33035836e-03f, 7.90635571e-02f,
        1.38139527e-03f, 2.45098606e-01f, -9.99995880e-03f, 4.56108935e-02f, -1.76695749e-01f, -1.49500161e-01f,
        4.46454920e-02f, 1.18358983e-02f, -1.13263272e-01f, -7.52802566e-02f, -7.63230771e-02f, -1.59010008e-01f,
        1.54871613e-01f, -4.77581471e-02f, 1.12900220e-01f, 1.05571942e-02f, 6.91644475e-02f, -1.48105696e-01f,
        -3.68064120e-02f, 5.52574620e-02f, 1.77486971e-01f, 2.05640588e-02f, -9.36671793e-02f, -1.58136085e-01f,
        -5.78016900e-02f, 5.87273240e-02f, -6.38828278e-02f, -2.22396646e-02f, 5.39488420e-02f, -1.71327353e-01f,
        1.69892162e-01f, -7.65485093e-02f, 2.68031433e-02f, 3.75286154e-02f, 8.71157646e-03f, -1.88983455e-01f,
        1.32801905e-01f, 6.49182945e-02f, 2.19929907e-02f, -1.98652986e-02f, 4.78502034e-06f, -1.08045019e-01f,
        5.82643822e-02f, -3.96020189e-02f, 1.47590682e-01f, -1.05999753e-01f, 1.47936018e-02f, -2.45441142e-02f,
        1.71259582e-01f, -1.17565550e-01f, -3.32372822e-02f, 2.07618531e-02f, 2.15231091e-01f, 4.49443981e-03f,
        5.00000000e-01f, 5.00000000e-01f, 2.50000000e-01f, 1.00000001e-01f, 2.50000000e-01f, 2.19999999e-01f
    }
    }
};

#define mhd_weights_512b_rodata (mhd_default_rodata.w512)
#define mhd_weights_4k_rodata   (mhd_default_rodata.w4k)

/* ---------------- Discrete Gate-0 Helpers (Bitwise Parity) ---------------- */

int mhd_cl30_periodic_wrap_idx(int i, int N) {
    int r = i % N;
    return (r < 0) ? (r + N) : r;
}

float mhd_cl30_xi_norm(int kx, int ky, int kz, float k_c) {
    const float k2 = (float)(kx * kx + ky * ky + kz * kz);
    return (k_c > 0.0f) ? (sqrtf(k2) / k_c) : 0.0f;
}

/* Exact spectral Coulomb potential A_hat = i k x b_hat / |k|^2 on 0 < |k_a| <= k_c.
 * Checkerboard Nyquist modes (|k_a| == N/2) and DC (0,0,0) return exact 0.0f. */
void mhd_cl30_coulomb_A_mode(
    int kx, int ky, int kz, int N, float k_c,
    const float b_re[3], const float b_im[3],
    float a_re[3], float a_im[3])
{
    const int halfN = N / 2;
    const int akx = (kx < 0) ? -kx : kx;
    const int aky = (ky < 0) ? -ky : ky;
    const int akz = (kz < 0) ? -kz : kz;
    if ((kx == 0 && ky == 0 && kz == 0) ||
        akx >= halfN || aky >= halfN || akz >= halfN ||
        (float)akx > k_c || (float)aky > k_c || (float)akz > k_c) {
        a_re[0] = 0.0f; a_re[1] = 0.0f; a_re[2] = 0.0f;
        a_im[0] = 0.0f; a_im[1] = 0.0f; a_im[2] = 0.0f;
        return;
    }
    const float fk[3] = { (float)kx, (float)ky, (float)kz };
    const float inv_k2 = 1.0f / (fk[0] * fk[0] + fk[1] * fk[1] + fk[2] * fk[2]);
    a_re[0] = -(fk[1] * b_im[2] - fk[2] * b_im[1]) * inv_k2;
    a_re[1] = -(fk[2] * b_im[0] - fk[0] * b_im[2]) * inv_k2;
    a_re[2] = -(fk[0] * b_im[1] - fk[1] * b_im[0]) * inv_k2;
    a_im[0] =  (fk[1] * b_re[2] - fk[2] * b_re[1]) * inv_k2;
    a_im[1] =  (fk[2] * b_re[0] - fk[0] * b_re[2]) * inv_k2;
    a_im[2] =  (fk[0] * b_re[1] - fk[1] * b_re[0]) * inv_k2;
}

/* ---------------- Metadata & Weights Pointers ---------------- */

int mhd_cl30_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int mhd_cl30_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int mhd_cl30_tier_bytes(int tier_id) {
    switch (tier_id) {
        case MHD_TIER_512B: return MHD_512B_BYTES;
        case MHD_TIER_4K:   return MHD_4K_BYTES;
        case MHD_TIER_32K:  return MHD_32K_BYTES;
        case MHD_TIER_64K:  return MHD_64K_BYTES;
        case MHD_TIER_128K: return MHD_128K_BYTES;
        case MHD_TIER_256K: return MHD_256K_BYTES;
        default: return -1;
    }
}

const float *mhd_cl30_default_512b_ptr(void) {
    return (const float *)&mhd_weights_512b_rodata;
}

const float *mhd_cl30_default_4k_ptr(void) {
    return (const float *)&mhd_weights_4k_rodata;
}

/* ---------------- Variant C Square-Root-Free Cayley-Rodrigues ---------------- */

static inline void mhd_varc_overflow_fallback(
    float h, float ox, float oy, float oz,
    float mx, float my, float mz,
    float *omx, float *omy, float *omz)
{
    const double ax = fabs((double)ox);
    const double ay = fabs((double)oy);
    const double az = fabs((double)oz);
    double mmax = ax;
    if (ay > mmax) mmax = ay;
    if (az > mmax) mmax = az;
    if (mmax == 0.0) {
        *omx = mx; *omy = my; *omz = mz;
        return;
    }
    const double inv_m = 1.0 / mmax;
    double ux = (double)ox * inv_m;
    double uy = (double)oy * inv_m;
    double uz = (double)oz * inv_m;
    const double hm = (double)h * mmax;
    if (fabs(hm) > 1e18) {
        /* Exact theta -> pi Householder reflection: m' = 2*(u_hat . m)*u_hat - m */
        const double un2 = ux * ux + uy * uy + uz * uz;
        const double inv_un2 = 1.0 / un2;
        const double dot = ux * (double)mx + uy * (double)my + uz * (double)mz;
        const double s = 2.0 * dot * inv_un2;
        *omx = (float)(s * ux - (double)mx);
        *omy = (float)(s * uy - (double)my);
        *omz = (float)(s * uz - (double)mz);
    } else {
        const double vx = hm * ux;
        const double vy = hm * uy;
        const double vz = hm * uz;
        const double v2 = vx * vx + vy * vy + vz * vz;
        const double s = 2.0 / (1.0 + v2);
        const double tx = vy * (double)mz - vz * (double)my;
        const double ty = vz * (double)mx - vx * (double)mz;
        const double tz = vx * (double)my - vy * (double)mx;
        const double px = (double)mx + tx;
        const double py = (double)my + ty;
        const double pz = (double)mz + tz;
        *omx = (float)((double)mx + s * (vy * pz - vz * py));
        *omy = (float)((double)my + s * (vz * px - vx * pz));
        *omz = (float)((double)mz + s * (vx * py - vy * px));
    }
}

static inline void cl30_v2_cayley_rodrigues_varC_inline(
    float h, float h2, float two_h, float ovf_thresh,
    float ox, float oy, float oz,
    float mx, float my, float mz,
    float *omx, float *omy, float *omz)
{
    const float ax = fabsf(ox);
    const float ay = fabsf(oy);
    const float az = fabsf(oz);
    float mmax = (ax > ay) ? ax : ay;
    if (az > mmax) mmax = az;
    if (__builtin_expect(mmax >= ovf_thresh, 0)) {
        mhd_varc_overflow_fallback(h, ox, oy, oz, mx, my, mz, omx, omy, omz);
        return;
    }
    const float n2 = fmaf(oz, oz, fmaf(oy, oy, ox * ox));
    const float d  = fmaf(h2, n2, 1.0f);
    const float sh = two_h / d;
    const float tx = fmaf(oy, mz, -oz * my);
    const float ty = fmaf(oz, mx, -ox * mz);
    const float tz = fmaf(ox, my, -oy * mx);
    const float px = fmaf(h, tx, mx);
    const float py = fmaf(h, ty, my);
    const float pz = fmaf(h, tz, mz);
    const float qx = sh * ox;
    const float qy = sh * oy;
    const float qz = sh * oz;
    *omx = fmaf(qy, pz, fmaf(-qz, py, mx));
    *omy = fmaf(qz, px, fmaf(-qx, pz, my));
    *omz = fmaf(qx, py, fmaf(-qy, px, mz));
}

void cl30_v2_cayley_rodrigues_varC(
    float h, const float omega[3], const float m[3], float m_out[3])
{
    const float abs_h = fabsf(h);
    const float ovf_thresh = 1e18f / ((abs_h > 1.0f) ? abs_h : 1.0f);
    cl30_v2_cayley_rodrigues_varC_inline(
        h, h * h, 2.0f * h, ovf_thresh,
        omega[0], omega[1], omega[2],
        m[0], m[1], m[2],
        &m_out[0], &m_out[1], &m_out[2]);
}

#if defined(__AVX512F__)
static inline void cl30_v2_cayley_rodrigues_varC_avx512(
    float h, float h2, float two_h, float ovf_thresh,
    __m512 ox, __m512 oy, __m512 oz,
    __m512 mx, __m512 my, __m512 mz,
    __m512 *omx, __m512 *omy, __m512 *omz)
{
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512 ax = _mm512_and_ps(ox, sign_mask);
    const __m512 ay = _mm512_and_ps(oy, sign_mask);
    const __m512 az = _mm512_and_ps(oz, sign_mask);
    const __m512 mmax = _mm512_max_ps(_mm512_max_ps(ax, ay), az);
    const __mmask16 k_ovf = _mm512_cmp_ps_mask(mmax, _mm512_set1_ps(ovf_thresh), _CMP_GE_OQ);

    const __m512 vh = _mm512_set1_ps(h);
    const __m512 vh2 = _mm512_set1_ps(h2);
    const __m512 v2h = _mm512_set1_ps(two_h);
    const __m512 vone = _mm512_set1_ps(1.0f);

    const __m512 n2 = _mm512_fmadd_ps(oz, oz, _mm512_fmadd_ps(oy, oy, _mm512_mul_ps(ox, ox)));
    const __m512 d  = _mm512_fmadd_ps(vh2, n2, vone);
    const __m512 sh = _mm512_div_ps(v2h, d);

    const __m512 tx = _mm512_fmsub_ps(oy, mz, _mm512_mul_ps(oz, my));
    const __m512 ty = _mm512_fmsub_ps(oz, mx, _mm512_mul_ps(ox, mz));
    const __m512 tz = _mm512_fmsub_ps(ox, my, _mm512_mul_ps(oy, mx));
    const __m512 px = _mm512_fmadd_ps(vh, tx, mx);
    const __m512 py = _mm512_fmadd_ps(vh, ty, my);
    const __m512 pz = _mm512_fmadd_ps(vh, tz, mz);

    const __m512 qx = _mm512_mul_ps(sh, ox);
    const __m512 qy = _mm512_mul_ps(sh, oy);
    const __m512 qz = _mm512_mul_ps(sh, oz);

    __m512 rx = _mm512_fmadd_ps(qy, pz, _mm512_fnmadd_ps(qz, py, mx));
    __m512 ry = _mm512_fmadd_ps(qz, px, _mm512_fnmadd_ps(qx, pz, my));
    __m512 rz = _mm512_fmadd_ps(qx, py, _mm512_fnmadd_ps(qy, px, mz));

    if (__builtin_expect(k_ovf != 0, 0)) {
        alignas(64) float oxa[16], oya[16], oza[16], mxa[16], mya[16], mza[16];
        alignas(64) float rxa[16], rya[16], rza[16];
        _mm512_store_ps(oxa, ox); _mm512_store_ps(oya, oy); _mm512_store_ps(oza, oz);
        _mm512_store_ps(mxa, mx); _mm512_store_ps(mya, my); _mm512_store_ps(mza, mz);
        _mm512_store_ps(rxa, rx); _mm512_store_ps(rya, ry); _mm512_store_ps(rza, rz);
        for (int l = 0; l < 16; ++l) {
            if (k_ovf & (1u << l)) {
                mhd_varc_overflow_fallback(
                    h, oxa[l], oya[l], oza[l], mxa[l], mya[l], mza[l],
                    &rxa[l], &rya[l], &rza[l]);
            }
        }
        rx = _mm512_load_ps(rxa);
        ry = _mm512_load_ps(rya);
        rz = _mm512_load_ps(rza);
    }
    *omx = rx; *omy = ry; *omz = rz;
}
#endif

/* ---------------- Rational Activations (Zero expf/tanhf/sqrtf) ---------------- */

static inline float mhd_pade_pos(const float c[8], float u) {
    /* c = {eps, p0, p1, p2, q1, q2, scale, shift} */
    const float x = (u - c[7]) * c[6];
    const float p = fmaf(fmaf(c[3], x, c[2]), x, c[1]);
    const float q = fmaf(c[5], x, c[4]) * x;
    return c[0] + (p * p) / (1.0f + q * q);
}

static inline float mhd_softsign_gate(float x) {
    return 0.5f * (1.0f + x / (1.0f + fabsf(x)));
}

static inline float mhd_leaky_relu(float x) {
    return (x > 0.0f) ? x : (0.1f * x);
}

/* ---------------- Single-Point MHD-512B (Zero Heap, Zero sqrtf) ---------------- */

static inline void mhd_point_512b_scalar(
    const float f[MHD_FEAT_FLAT_FLOATS],
    float out[24],
    const MhdWeights512B * restrict w)
{
    const float *s = f;
    const float *v = f + 19;
    const float *b = f + 43;
    const float *p = f + 55;

    const float u_re = s[0], u_rm = s[1], u_pm = s[2], e_frac = s[3];
    const float s2 = s[6], j2 = s[8];

    const float sc_nu  = mhd_pade_pos(&w->pade[0],  u_re + e_frac);
    const float sc_eta = mhd_pade_pos(&w->pade[8],  u_rm + j2);
    const float sc_E   = mhd_pade_pos(&w->pade[16], s[16] + u_pm);
    const float sc_Psi = mhd_pade_pos(&w->pade[24], s2 + e_frac);

    float psi[3];
    for (int d = 0; d < 3; ++d) {
        psi[d] = sc_Psi * (
            w->sym_emf_psi[1]  * b[2 * 3 + d] +
            w->sym_emf_psi[2]  * b[3 * 3 + d] +
            w->sym_emf_psi[3]  * p[0] * v[7 * 3 + d] +
            w->sym_emf_psi[12] * b[0 * 3 + d] +
            w->sym_emf_psi[13] * b[1 * 3 + d] +
            w->sym_emf_psi[14] * v[5 * 3 + d] +
            w->sym_emf_psi[15] * v[6 * 3 + d]);
    }

    float emf[3];
    const float alpha_emf = w->sym_emf_psi[4] * p[1] + w->sym_emf_psi[8] * p[3] + w->sym_emf_psi[11] * u_pm * p[0];
    const float gamma_emf = w->sym_emf_psi[6] * p[2] + w->sym_emf_psi[9] * p[0];
    for (int d = 0; d < 3; ++d) {
        emf[d] = sc_E * (
            w->sym_emf_psi[0]  * v[7 * 3 + d] +
            alpha_emf          * b[0 * 3 + d] -
            w->sym_emf_psi[5]  * v[0 * 3 + d] +
            gamma_emf          * b[1 * 3 + d] +
            w->sym_emf_psi[7]  * v[6 * 3 + d] +
            w->sym_emf_psi[10] * v[5 * 3 + d]);
    }

    const float alpha_tilde = w->phys[0];
    const float gamma_gyro  = w->phys[1];
    const float h_step      = w->phys[2];
    const float abs_h = fabsf(h_step);
    const float ovf_thresh = 1e18f / ((abs_h > 1.0f) ? abs_h : 1.0f);

    const float hx = b[0] + w->phys[4] * b[3];
    const float hy = b[1] + w->phys[5] * b[4];
    const float hz = b[2] + w->phys[6] * b[5];
    const float ox = gamma_gyro * hx + alpha_tilde * (psi[1] * hz - psi[2] * hy);
    const float oy = gamma_gyro * hy + alpha_tilde * (psi[2] * hx - psi[0] * hz);
    const float oz = gamma_gyro * hz + alpha_tilde * (psi[0] * hy - psi[1] * hx);

    float psi_rot[3], emf_rot[3];
    cl30_v2_cayley_rodrigues_varC_inline(
        h_step, h_step * h_step, 2.0f * h_step, ovf_thresh,
        ox, oy, oz, psi[0], psi[1], psi[2],
        &psi_rot[0], &psi_rot[1], &psi_rot[2]);
    cl30_v2_cayley_rodrigues_varC_inline(
        h_step, h_step * h_step, 2.0f * h_step, ovf_thresh,
        ox, oy, oz, emf[0], emf[1], emf[2],
        &emf_rot[0], &emf_rot[1], &emf_rot[2]);

    for (int d = 0; d < 3; ++d) {
        out[d]     = psi_rot[d] + w->proj[d] * b[d] + w->proj[6 + d] * b[3 + d];
        out[3 + d] = emf_rot[d] + w->proj[3 + d] * v[d] + w->proj[9 + d] * v[3 + d];
    }

    const float mod_u = sc_nu  * (1.0f + w->sym_tau[18] * u_re + w->sym_tau[19] * s2 + w->sym_tau[20] * e_frac);
    const float mod_b = sc_eta * (1.0f + w->sym_tau[21] * u_rm + w->sym_tau[22] * j2 + w->sym_tau[23] * u_pm);
    for (int k = 0; k < 9; ++k) {
        out[6 + k]  = mod_u * (w->sym_tau[k]     + w->proj[12 + (k % 6)] * s[k % 4]);
        out[15 + k] = mod_b * (w->sym_tau[9 + k] + w->proj[18 + (k % 6)] * s[(k + 4) % 8]);
    }
}

void mhd_cl30_point_512b_1t(
    int B, const float * restrict feats, float * restrict out, const float * restrict weights)
{
    const MhdWeights512B *w = (weights != NULL) ? (const MhdWeights512B *)weights : &mhd_weights_512b_rodata;
#if defined(__AVX512F__)
    int b = 0;
    for (; b + 16 <= B; b += 16) {
        alignas(64) float p0[16], p1[16], p2[16], e0[16], e1[16], e2[16];
        alignas(64) float o0[16], o1[16], o2[16];
        const float alpha_tilde = w->phys[0];
        const float gamma_gyro  = w->phys[1];
        const float h_step      = w->phys[2];
        const float abs_h = fabsf(h_step);
        const float ovf_thresh = 1e18f / ((abs_h > 1.0f) ? abs_h : 1.0f);
        for (int l = 0; l < 16; ++l) {
            const float *f = feats + (size_t)(b + l) * MHD_FEAT_FLAT_FLOATS;
            const float *s = f, *v = f + 19, *bv = f + 43, *p = f + 55;
            const float sc_E   = mhd_pade_pos(&w->pade[16], s[16] + s[2]);
            const float sc_Psi = mhd_pade_pos(&w->pade[24], s[6] + s[3]);
            const float alpha_emf = w->sym_emf_psi[4] * p[1] + w->sym_emf_psi[8] * p[3] + w->sym_emf_psi[11] * s[2] * p[0];
            const float gamma_emf = w->sym_emf_psi[6] * p[2] + w->sym_emf_psi[9] * p[0];
            const float px = sc_Psi * (w->sym_emf_psi[1] * bv[6] + w->sym_emf_psi[2] * bv[9] + w->sym_emf_psi[3] * p[0] * v[21]
                           + w->sym_emf_psi[12] * bv[0] + w->sym_emf_psi[13] * bv[3] + w->sym_emf_psi[14] * v[15] + w->sym_emf_psi[15] * v[18]);
            const float py = sc_Psi * (w->sym_emf_psi[1] * bv[7] + w->sym_emf_psi[2] * bv[10] + w->sym_emf_psi[3] * p[0] * v[22]
                           + w->sym_emf_psi[12] * bv[1] + w->sym_emf_psi[13] * bv[4] + w->sym_emf_psi[14] * v[16] + w->sym_emf_psi[15] * v[19]);
            const float pz = sc_Psi * (w->sym_emf_psi[1] * bv[8] + w->sym_emf_psi[2] * bv[11] + w->sym_emf_psi[3] * p[0] * v[23]
                           + w->sym_emf_psi[12] * bv[2] + w->sym_emf_psi[13] * bv[5] + w->sym_emf_psi[14] * v[17] + w->sym_emf_psi[15] * v[20]);
            const float ex = sc_E * (w->sym_emf_psi[0] * v[21] + alpha_emf * bv[0] - w->sym_emf_psi[5] * v[0]
                           + gamma_emf * bv[3] + w->sym_emf_psi[7] * v[18] + w->sym_emf_psi[10] * v[15]);
            const float ey = sc_E * (w->sym_emf_psi[0] * v[22] + alpha_emf * bv[1] - w->sym_emf_psi[5] * v[1]
                           + gamma_emf * bv[4] + w->sym_emf_psi[7] * v[19] + w->sym_emf_psi[10] * v[16]);
            const float ez = sc_E * (w->sym_emf_psi[0] * v[23] + alpha_emf * bv[2] - w->sym_emf_psi[5] * v[2]
                           + gamma_emf * bv[5] + w->sym_emf_psi[7] * v[20] + w->sym_emf_psi[10] * v[17]);
            p0[l] = px; p1[l] = py; p2[l] = pz;
            e0[l] = ex; e1[l] = ey; e2[l] = ez;
            const float hx = bv[0] + w->phys[4] * bv[3];
            const float hy = bv[1] + w->phys[5] * bv[4];
            const float hz = bv[2] + w->phys[6] * bv[5];
            o0[l] = gamma_gyro * hx + alpha_tilde * (py * hz - pz * hy);
            o1[l] = gamma_gyro * hy + alpha_tilde * (pz * hx - px * hz);
            o2[l] = gamma_gyro * hz + alpha_tilde * (px * hy - py * hx);
        }
        __m512 vx = _mm512_load_ps(o0), vy = _mm512_load_ps(o1), vz = _mm512_load_ps(o2);
        __m512 rp0, rp1, rp2, re0, re1, re2;
        cl30_v2_cayley_rodrigues_varC_avx512(
            h_step, h_step * h_step, 2.0f * h_step, ovf_thresh,
            vx, vy, vz, _mm512_load_ps(p0), _mm512_load_ps(p1), _mm512_load_ps(p2), &rp0, &rp1, &rp2);
        cl30_v2_cayley_rodrigues_varC_avx512(
            h_step, h_step * h_step, 2.0f * h_step, ovf_thresh,
            vx, vy, vz, _mm512_load_ps(e0), _mm512_load_ps(e1), _mm512_load_ps(e2), &re0, &re1, &re2);
        _mm512_store_ps(p0, rp0); _mm512_store_ps(p1, rp1); _mm512_store_ps(p2, rp2);
        _mm512_store_ps(e0, re0); _mm512_store_ps(e1, re1); _mm512_store_ps(e2, re2);
        for (int l = 0; l < 16; ++l) {
            const float *f = feats + (size_t)(b + l) * MHD_FEAT_FLAT_FLOATS;
            const float *s = f, *v = f + 19, *bv = f + 43;
            float *o = out + (size_t)(b + l) * 24;
            const float sc_nu  = mhd_pade_pos(&w->pade[0], s[0] + s[3]);
            const float sc_eta = mhd_pade_pos(&w->pade[8], s[1] + s[8]);
            o[0] = p0[l] + w->proj[0] * bv[0] + w->proj[6] * bv[3];
            o[1] = p1[l] + w->proj[1] * bv[1] + w->proj[7] * bv[4];
            o[2] = p2[l] + w->proj[2] * bv[2] + w->proj[8] * bv[5];
            o[3] = e0[l] + w->proj[3] * v[0]  + w->proj[9] * v[3];
            o[4] = e1[l] + w->proj[4] * v[1]  + w->proj[10] * v[4];
            o[5] = e2[l] + w->proj[5] * v[2]  + w->proj[11] * v[5];
            const float mod_u = sc_nu  * (1.0f + w->sym_tau[18] * s[0] + w->sym_tau[19] * s[6] + w->sym_tau[20] * s[3]);
            const float mod_b = sc_eta * (1.0f + w->sym_tau[21] * s[1] + w->sym_tau[22] * s[8] + w->sym_tau[23] * s[2]);
            for (int k = 0; k < 9; ++k) {
                o[6 + k]  = mod_u * (w->sym_tau[k]     + w->proj[12 + (k % 6)] * s[k % 4]);
                o[15 + k] = mod_b * (w->sym_tau[9 + k] + w->proj[18 + (k % 6)] * s[(k + 4) % 8]);
            }
        }
    }
    for (; b < B; ++b) {
        mhd_point_512b_scalar(feats + (size_t)b * MHD_FEAT_FLAT_FLOATS, out + (size_t)b * 24, w);
    }
#else
    for (int b = 0; b < B; ++b) {
        mhd_point_512b_scalar(feats + (size_t)b * MHD_FEAT_FLAT_FLOATS, out + (size_t)b * 24, w);
    }
#endif
}

void mhd_cl30_point_512b_mt(
    int B, const float * restrict feats, float * restrict out, const float * restrict weights)
{
    const MhdWeights512B *w = (weights != NULL) ? (const MhdWeights512B *)weights : &mhd_weights_512b_rodata;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(B >= 256)
#endif
    for (int b = 0; b < B; ++b) {
        mhd_point_512b_scalar(feats + (size_t)b * MHD_FEAT_FLAT_FLOATS, out + (size_t)b * 24, w);
    }
}

/* ---------------- Single-Point MHD-4K (996 f32 = 3,984 B Exact) ---------------- */

static inline void mhd_point_4k_scalar(
    const float f[MHD_FEAT_FLAT_FLOATS],
    float out[24],
    const MhdWeights4K * restrict w)
{
    const float *s_in = f;
    const float *v_in = f + 19;
    const float *b_in = f + 43;
    const float *p_in = f + 55;

    const float *L0 = w->p_lift;
    const float *L1 = L0 + 76;
    const float *L2 = L1 + 32;
    const float *L3 = L2 + 16;

    float g0[4], g1[4][3], g2[4][3], g3[3];
    for (int c = 0; c < 4; ++c) {
        float acc = 0.0f;
        for (int j = 0; j < 19; ++j) acc = fmaf(L0[c * 19 + j], s_in[j], acc);
        g0[c] = acc;
        for (int d = 0; d < 3; ++d) {
            float av = 0.0f, ab = 0.0f;
            for (int j = 0; j < 8; ++j) av = fmaf(L1[c * 8 + j], v_in[j * 3 + d], av);
            for (int j = 0; j < 4; ++j) ab = fmaf(L2[c * 4 + j], b_in[j * 3 + d], ab);
            g1[c][d] = av;
            g2[c][d] = ab;
        }
    }
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) acc = fmaf(L3[c * 4 + j], p_in[j], acc);
        g3[c] = acc;
    }

    float gin[19];
    for (int c = 0; c < 4; ++c) gin[c] = g0[c];
    for (int c = 0; c < 4; ++c) gin[4 + c]  = g1[c][0] * g1[c][0] + g1[c][1] * g1[c][1] + g1[c][2] * g1[c][2];
    for (int c = 0; c < 4; ++c) gin[8 + c]  = g2[c][0] * g2[c][0] + g2[c][1] * g2[c][1] + g2[c][2] * g2[c][2];
    for (int c = 0; c < 3; ++c) gin[12 + c] = g3[c] * g3[c];
    gin[15] = s_in[0]; gin[16] = s_in[1]; gin[17] = s_in[2]; gin[18] = s_in[3];

    const float *gW1 = w->p_gate;
    const float *gb1 = gW1 + 190;
    const float *gW2 = gb1 + 10;
    const float *gb2 = gW2 + 230;
    float hid[10], gate[23];
    for (int h = 0; h < 10; ++h) {
        float acc = gb1[h];
        for (int j = 0; j < 19; ++j) acc = fmaf(gW1[h * 19 + j], gin[j], acc);
        hid[h] = mhd_leaky_relu(acc);
    }
    for (int k = 0; k < 23; ++k) {
        float acc = gb2[k];
        for (int h = 0; h < 10; ++h) acc = fmaf(gW2[k * 10 + h], hid[h], acc);
        gate[k] = mhd_softsign_gate(acc);
    }

    const float *W0 = w->p_W, *W1 = W0 + 16, *W2 = W1 + 16, *W3 = W2 + 16;
    const float *S0 = w->p_Wloc, *S1 = S0 + 10, *S2 = S1 + 10, *S3 = S2 + 10;
    const float *GP = w->p_gp;
    const float *GP_vb_to_b = GP;
    const float *GP_vb_to_v = GP + 16;
    const float *GP_bp_to_v = GP + 32;
    const float *GP_vp_to_b = GP + 44;

    const float h_eq = 0.15f;
    const float h2_eq = h_eq * h_eq;
    const float two_h_eq = 2.0f * h_eq;
    const float ovf_thresh = 1e18f;
    for (int step = 0; step < 4; ++step) {
        float n0[4], n1[4][3], n2[4][3], n3[3];
        for (int c = 0; c < 4; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int lo = (c < j) ? c : j;
                const int hi = (c < j) ? j : c;
                const int sym_idx = lo * 4 - lo * (lo - 1) / 2 + (hi - lo);
                acc = fmaf(W0[c * 4 + j] + S0[sym_idx], g0[j], acc);
            }
            n0[c] = g0[c] + 0.1f * gate[c] * (acc - g0[c]);
        }
        for (int c = 0; c < 3; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < 3; ++j) {
                const int lo = (c < j) ? c : j;
                const int hi = (c < j) ? j : c;
                const int sym_idx = lo * 3 - lo * (lo - 1) / 2 + (hi - lo);
                acc = fmaf(W3[c * 3 + j] + S3[sym_idx], g3[j], acc);
            }
            n3[c] = g3[c] + 0.1f * gate[12 + c] * (acc - g3[c]);
        }
        for (int c = 0; c < 4; ++c) {
            float hv[3] = {0.0f, 0.0f, 0.0f};
            float hb[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const int lo = (c < j) ? c : j;
                const int hi = (c < j) ? j : c;
                const int sym_idx = lo * 4 - lo * (lo - 1) / 2 + (hi - lo);
                const float cv = W1[c * 4 + j] + S1[sym_idx];
                const float cb = W2[c * 4 + j] + S2[sym_idx];
                const float g_vb = GP_vb_to_v[c * 4 + j];
                const float g_bv = GP_vb_to_b[c * 4 + j];
                hv[0] = fmaf(cv, g1[j][0], hv[0]); hv[1] = fmaf(cv, g1[j][1], hv[1]); hv[2] = fmaf(cv, g1[j][2], hv[2]);
                hb[0] = fmaf(cb, g2[j][0], hb[0]); hb[1] = fmaf(cb, g2[j][1], hb[1]); hb[2] = fmaf(cb, g2[j][2], hb[2]);
                hv[0] = fmaf(g_vb, g1[j][1] * g2[c][2] - g1[j][2] * g2[c][1], hv[0]);
                hv[1] = fmaf(g_vb, g1[j][2] * g2[c][0] - g1[j][0] * g2[c][2], hv[1]);
                hv[2] = fmaf(g_vb, g1[j][0] * g2[c][1] - g1[j][1] * g2[c][0], hv[2]);
                hb[0] = fmaf(g_bv, g1[j][1] * g2[c][2] - g1[j][2] * g2[c][1], hb[0]);
                hb[1] = fmaf(g_bv, g1[j][2] * g2[c][0] - g1[j][0] * g2[c][2], hb[1]);
                hb[2] = fmaf(g_bv, g1[j][0] * g2[c][1] - g1[j][1] * g2[c][0], hb[2]);
            }
            for (int j = 0; j < 3; ++j) {
                const float gv = GP_bp_to_v[c * 3 + j] * g3[j];
                const float gb = GP_vp_to_b[c * 3 + j] * g3[j];
                hv[0] = fmaf(gv, g2[c][0], hv[0]); hv[1] = fmaf(gv, g2[c][1], hv[1]); hv[2] = fmaf(gv, g2[c][2], hv[2]);
                hb[0] = fmaf(gb, g1[c][0], hb[0]); hb[1] = fmaf(gb, g1[c][1], hb[1]); hb[2] = fmaf(gb, g1[c][2], hb[2]);
            }
            const float a_v = 0.25f * gate[4 + c];
            const float a_b = 0.25f * gate[8 + c];
            const float ox_v = hv[0] + a_v * (g1[c][1] * hv[2] - g1[c][2] * hv[1]);
            const float oy_v = hv[1] + a_v * (g1[c][2] * hv[0] - g1[c][0] * hv[2]);
            const float oz_v = hv[2] + a_v * (g1[c][0] * hv[1] - g1[c][1] * hv[0]);
            const float ox_b = hb[0] + a_b * (g2[c][1] * hb[2] - g2[c][2] * hb[1]);
            const float oy_b = hb[1] + a_b * (g2[c][2] * hb[0] - g2[c][0] * hb[2]);
            const float oz_b = hb[2] + a_b * (g2[c][0] * hb[1] - g2[c][1] * hb[0]);
            cl30_v2_cayley_rodrigues_varC_inline(
                h_eq, h2_eq, two_h_eq, ovf_thresh, ox_v, oy_v, oz_v,
                g1[c][0], g1[c][1], g1[c][2], &n1[c][0], &n1[c][1], &n1[c][2]);
            cl30_v2_cayley_rodrigues_varC_inline(
                h_eq, h2_eq, two_h_eq, ovf_thresh, ox_b, oy_b, oz_b,
                g2[c][0], g2[c][1], g2[c][2], &n2[c][0], &n2[c][1], &n2[c][2]);
        }
        for (int c = 0; c < 4; ++c) {
            g0[c] = n0[c];
            for (int d = 0; d < 3; ++d) { g1[c][d] = n1[c][d]; g2[c][d] = n2[c][d]; }
        }
        for (int c = 0; c < 3; ++c) g3[c] = n3[c];
    }

    const float *O_s = w->p_out;
    const float *O_p = O_s + 64;
    const float *O_v = O_p + 12;
    const float *O_b = O_v + 16;
    const float *O_sk = O_b + 16;

    float b_u_mod[9], b_b_mod[9];
    for (int k = 0; k < 8; ++k) {
        float au = 0.0f, ab = 0.0f;
        for (int c = 0; c < 4; ++c) {
            au = fmaf(O_s[k * 4 + c], g0[c], au);
            ab = fmaf(O_s[(8 + k) * 4 + c], g0[c], ab);
        }
        b_u_mod[k] = au;
        b_b_mod[k] = ab;
    }
    b_u_mod[8] = O_sk[4] + w->p_spec[0];
    b_b_mod[8] = O_sk[5] + w->p_spec[1];

    float p_mod = 0.0f;
    for (int c = 0; c < 3; ++c) p_mod = fmaf(O_p[c], g3[c], p_mod);
    for (int d = 0; d < 3; ++d) {
        float ap = 0.0f, ae = 0.0f;
        for (int c = 0; c < 4; ++c) {
            ap = fmaf(O_b[c], g2[c][d], ap);
            ae = fmaf(O_v[c], g1[c][d], ae);
        }
        out[d]     = ap + O_sk[1] * b_in[2 * 3 + d] + O_sk[2] * b_in[3 * 3 + d] + O_sk[3] * p_in[0] * v_in[7 * 3 + d];
        out[3 + d] = ae + O_sk[0] * v_in[7 * 3 + d] + p_mod * b_in[d];
    }
    for (int k = 0; k < 9; ++k) {
        out[6 + k]  = b_u_mod[k] + ((k % 4 == 0) ? O_sk[4] : 0.0f);
        out[15 + k] = b_b_mod[k] + ((k % 4 == 0) ? O_sk[5] : 0.0f);
    }
}

void mhd_cl30_point_4k_1t(
    int B, const float * restrict feats, float * restrict out, const float * restrict weights)
{
    const MhdWeights4K *w = (weights != NULL) ? (const MhdWeights4K *)weights : &mhd_weights_4k_rodata;
    for (int b = 0; b < B; ++b) {
        mhd_point_4k_scalar(feats + (size_t)b * MHD_FEAT_FLAT_FLOATS, out + (size_t)b * 24, w);
    }
}

void mhd_cl30_point_4k_mt(
    int B, const float * restrict feats, float * restrict out, const float * restrict weights)
{
    const MhdWeights4K *w = (weights != NULL) ? (const MhdWeights4K *)weights : &mhd_weights_4k_rodata;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(B >= 256)
#endif
    for (int b = 0; b < B; ++b) {
        mhd_point_4k_scalar(feats + (size_t)b * MHD_FEAT_FLAT_FLOATS, out + (size_t)b * 24, w);
    }
}

/* ---------------- Zero-FFT 3D Periodic Stencil Kernels ---------------- */

static inline size_t mhd_idx(int ix, int iy, int iz, int Ny, int Nz) {
    return ((size_t)ix * (size_t)Ny + (size_t)iy) * (size_t)Nz + (size_t)iz;
}

void mhd_cl30_cpu_fd_curl(
    const float * restrict f, float * restrict out,
    int Nx, int Ny, int Nz, float h_grid)
{
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    const float *fx = f, *fy = f + N3, *fz = f + 2 * N3;
    float *ox = out, *oy = out + N3, *oz = out + 2 * N3;
    const float inv2h = 0.5f / h_grid;

    for (int ix = 0; ix < Nx; ++ix) {
        const int xm = (ix == 0) ? (Nx - 1) : (ix - 1);
        const int xp = (ix == Nx - 1) ? 0 : (ix + 1);
        for (int iy = 0; iy < Ny; ++iy) {
            const int ym = (iy == 0) ? (Ny - 1) : (iy - 1);
            const int yp = (iy == Ny - 1) ? 0 : (iy + 1);
            for (int iz = 0; iz < Nz; ++iz) {
                const int zm = (iz == 0) ? (Nz - 1) : (iz - 1);
                const int zp = (iz == Nz - 1) ? 0 : (iz + 1);
                const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                const size_t ixm = mhd_idx(xm, iy, iz, Ny, Nz), ixp = mhd_idx(xp, iy, iz, Ny, Nz);
                const size_t iym = mhd_idx(ix, ym, iz, Ny, Nz), iyp = mhd_idx(ix, yp, iz, Ny, Nz);
                const size_t izm = mhd_idx(ix, iy, zm, Ny, Nz), izp = mhd_idx(ix, iy, zp, Ny, Nz);
                ox[id] = ((fz[iyp] - fz[iym]) - (fy[izp] - fy[izm])) * inv2h;
                oy[id] = ((fx[izp] - fx[izm]) - (fz[ixp] - fz[ixm])) * inv2h;
                oz[id] = ((fy[ixp] - fy[ixm]) - (fx[iyp] - fx[iym])) * inv2h;
            }
        }
    }
}

void mhd_cl30_cpu_fd_div(
    const float * restrict f, float * restrict out,
    int Nx, int Ny, int Nz, float h_grid)
{
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    const float *fx = f, *fy = f + N3, *fz = f + 2 * N3;
    const float inv2h = 0.5f / h_grid;

    for (int ix = 0; ix < Nx; ++ix) {
        const int xm = (ix == 0) ? (Nx - 1) : (ix - 1);
        const int xp = (ix == Nx - 1) ? 0 : (ix + 1);
        for (int iy = 0; iy < Ny; ++iy) {
            const int ym = (iy == 0) ? (Ny - 1) : (iy - 1);
            const int yp = (iy == Ny - 1) ? 0 : (iy + 1);
            for (int iz = 0; iz < Nz; ++iz) {
                const int zm = (iz == 0) ? (Nz - 1) : (iz - 1);
                const int zp = (iz == Nz - 1) ? 0 : (iz + 1);
                const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                out[id] = ((fx[mhd_idx(xp, iy, iz, Ny, Nz)] - fx[mhd_idx(xm, iy, iz, Ny, Nz)])
                         + (fy[mhd_idx(ix, yp, iz, Ny, Nz)] - fy[mhd_idx(ix, ym, iz, Ny, Nz)])
                         + (fz[mhd_idx(ix, iy, zp, Ny, Nz)] - fz[mhd_idx(ix, iy, zm, Ny, Nz)])) * inv2h;
            }
        }
    }
}

void mhd_cl30_cpu_germano_lift(
    const float * restrict z_in,
    float * restrict L_u_out,
    float * restrict L_E_out,
    float * restrict q_germ_sq_out,
    float * restrict work,
    int Nx, int Ny, int Nz)
{
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    float *Gf = work;
    float *tmp = work + 6 * N3;

    for (int ch = 0; ch < 6; ++ch) {
        const float *src = z_in + (size_t)ch * N3;
        float *t1 = tmp + (size_t)ch * N3;
        float *dst = Gf + (size_t)ch * N3;

        for (int ix = 0; ix < Nx; ++ix) {
            for (int iy = 0; iy < Ny; ++iy) {
                for (int iz = 0; iz < Nz; ++iz) {
                    const int zm = (iz == 0) ? (Nz - 1) : (iz - 1);
                    const int zp = (iz == Nz - 1) ? 0 : (iz + 1);
                    const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                    dst[id] = 0.25f * src[mhd_idx(ix, iy, zm, Ny, Nz)]
                            + 0.50f * src[id]
                            + 0.25f * src[mhd_idx(ix, iy, zp, Ny, Nz)];
                }
            }
        }
        for (int ix = 0; ix < Nx; ++ix) {
            for (int iy = 0; iy < Ny; ++iy) {
                const int ym = (iy == 0) ? (Ny - 1) : (iy - 1);
                const int yp = (iy == Ny - 1) ? 0 : (iy + 1);
                for (int iz = 0; iz < Nz; ++iz) {
                    const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                    t1[id] = 0.25f * dst[mhd_idx(ix, ym, iz, Ny, Nz)]
                           + 0.50f * dst[id]
                           + 0.25f * dst[mhd_idx(ix, yp, iz, Ny, Nz)];
                }
            }
        }
        for (int ix = 0; ix < Nx; ++ix) {
            const int xm = (ix == 0) ? (Nx - 1) : (ix - 1);
            const int xp = (ix == Nx - 1) ? 0 : (ix + 1);
            for (int iy = 0; iy < Ny; ++iy) {
                for (int iz = 0; iz < Nz; ++iz) {
                    const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                    dst[id] = 0.25f * t1[mhd_idx(xm, iy, iz, Ny, Nz)]
                            + 0.50f * t1[id]
                            + 0.25f * t1[mhd_idx(xp, iy, iz, Ny, Nz)];
                }
            }
        }
    }

    static const float w1d[3] = { 0.25f, 0.50f, 0.25f };
    const float *ux = z_in, *uy = z_in + N3, *uz = z_in + 2 * N3;
    const float *bx = z_in + 3 * N3, *by = z_in + 4 * N3, *bz = z_in + 5 * N3;
    const float *gux = Gf, *guy = Gf + N3, *guz = Gf + 2 * N3;
    const float *gbx = Gf + 3 * N3, *gby = Gf + 4 * N3, *gbz = Gf + 5 * N3;

    for (int ix = 0; ix < Nx; ++ix) {
        for (int iy = 0; iy < Ny; ++iy) {
            for (int iz = 0; iz < Nz; ++iz) {
                const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                const float mx = gux[id], my = guy[id], mz = guz[id];
                const float mbx = gbx[id], mby = gby[id], mbz = gbz[id];
                float xx = 0.0f, xy = 0.0f, xz = 0.0f, yy = 0.0f, yz = 0.0f, zz = 0.0f;
                float ex = 0.0f, ey = 0.0f, ez = 0.0f, q2 = 0.0f;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int jx = mhd_cl30_periodic_wrap_idx(ix + dx, Nx);
                    const float wx = w1d[dx + 1];
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int jy = mhd_cl30_periodic_wrap_idx(iy + dy, Ny);
                        const float wxy = wx * w1d[dy + 1];
                        for (int dz = -1; dz <= 1; ++dz) {
                            const int jz = mhd_cl30_periodic_wrap_idx(iz + dz, Nz);
                            const float w = wxy * w1d[dz + 1];
                            const size_t jd = mhd_idx(jx, jy, jz, Ny, Nz);
                            const float du0 = ux[jd] - mx, du1 = uy[jd] - my, du2 = uz[jd] - mz;
                            const float db0 = bx[jd] - mbx, db1 = by[jd] - mby, db2 = bz[jd] - mbz;
                            xx += w * (du0 * du0 - db0 * db0);
                            xy += w * (du0 * du1 - db0 * db1);
                            xz += w * (du0 * du2 - db0 * db2);
                            yy += w * (du1 * du1 - db1 * db1);
                            yz += w * (du1 * du2 - db1 * db2);
                            zz += w * (du2 * du2 - db2 * db2);
                            ex += w * (du1 * db2 - du2 * db1);
                            ey += w * (du2 * db0 - du0 * db2);
                            ez += w * (du0 * db1 - du1 * db0);
                            q2 += w * (du0 * du0 + du1 * du1 + du2 * du2 + db0 * db0 + db1 * db1 + db2 * db2);
                        }
                    }
                }
                const float tr3 = (xx + yy + zz) * (1.0f / 3.0f);
                L_u_out[0 * N3 + id] = xx - tr3;
                L_u_out[1 * N3 + id] = xy;
                L_u_out[2 * N3 + id] = xz;
                L_u_out[3 * N3 + id] = yy - tr3;
                L_u_out[4 * N3 + id] = yz;
                L_u_out[5 * N3 + id] = zz - tr3;
                L_E_out[0 * N3 + id] = ex;
                L_E_out[1 * N3 + id] = ey;
                L_E_out[2 * N3 + id] = ez;
                q_germ_sq_out[id] = q2;
            }
        }
    }
}

static inline void mhd_sym3_mv(const float * restrict m, size_t N3, size_t id,
                               float vx, float vy, float vz,
                               float *ox, float *oy, float *oz)
{
    const float xx = m[0 * N3 + id], xy = m[1 * N3 + id], xz = m[2 * N3 + id];
    const float yy = m[3 * N3 + id], yz = m[4 * N3 + id], zz = m[5 * N3 + id];
    *ox = xx * vx + xy * vy + xz * vz;
    *oy = xy * vx + yy * vy + yz * vz;
    *oz = xz * vx + yz * vy + zz * vz;
}

static void mhd_apply_A_skew(
    const float * restrict z_src,
    float * restrict dst,
    const float * restrict phaseA,
    int Nx, int Ny, int Nz, float h_grid)
{
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    const float *Psi = phaseA;
    const float *Emf = phaseA + 3 * N3;
    const float *r_src = z_src + 6 * N3;

    mhd_cl30_cpu_fd_curl(z_src,          dst,          Nx, Ny, Nz, h_grid);
    mhd_cl30_cpu_fd_curl(z_src + 3 * N3, dst + 3 * N3, Nx, Ny, Nz, h_grid);
    for (size_t id = 0; id < N3; ++id) {
        const float dot_u = dst[0 * N3 + id] * Psi[0 * N3 + id]
                          + dst[1 * N3 + id] * Psi[1 * N3 + id]
                          + dst[2 * N3 + id] * Psi[2 * N3 + id];
        const float dot_b = dst[3 * N3 + id] * Emf[0 * N3 + id]
                          + dst[4 * N3 + id] * Emf[1 * N3 + id]
                          + dst[5 * N3 + id] * Emf[2 * N3 + id];
        dst[6 * N3 + id] = -(dot_u + dot_b);
    }

    const float inv2h = 0.5f / h_grid;
    for (int ix = 0; ix < Nx; ++ix) {
        const int xm = (ix == 0) ? (Nx - 1) : (ix - 1);
        const int xp = (ix == Nx - 1) ? 0 : (ix + 1);
        for (int iy = 0; iy < Ny; ++iy) {
            const int ym = (iy == 0) ? (Ny - 1) : (iy - 1);
            const int yp = (iy == Ny - 1) ? 0 : (iy + 1);
            for (int iz = 0; iz < Nz; ++iz) {
                const int zm = (iz == 0) ? (Nz - 1) : (iz - 1);
                const int zp = (iz == Nz - 1) ? 0 : (iz + 1);
                const size_t id = mhd_idx(ix, iy, iz, Ny, Nz);
                const size_t ixm = mhd_idx(xm, iy, iz, Ny, Nz), ixp = mhd_idx(xp, iy, iz, Ny, Nz);
                const size_t iym = mhd_idx(ix, ym, iz, Ny, Nz), iyp = mhd_idx(ix, yp, iz, Ny, Nz);
                const size_t izm = mhd_idx(ix, iy, zm, Ny, Nz), izp = mhd_idx(ix, iy, zp, Ny, Nz);
                const float rxm = r_src[ixm], rxp = r_src[ixp];
                const float rym = r_src[iym], ryp = r_src[iyp];
                const float rzm = r_src[izm], rzp = r_src[izp];

                dst[0 * N3 + id] = ((ryp * Psi[2 * N3 + iyp] - rym * Psi[2 * N3 + iym]) - (rzp * Psi[1 * N3 + izp] - rzm * Psi[1 * N3 + izm])) * inv2h;
                dst[1 * N3 + id] = ((rzp * Psi[0 * N3 + izp] - rzm * Psi[0 * N3 + izm]) - (rxp * Psi[2 * N3 + ixp] - rxm * Psi[2 * N3 + ixm])) * inv2h;
                dst[2 * N3 + id] = ((rxp * Psi[1 * N3 + ixp] - rxm * Psi[1 * N3 + ixm]) - (ryp * Psi[0 * N3 + iyp] - rym * Psi[0 * N3 + iym])) * inv2h;

                dst[3 * N3 + id] = ((ryp * Emf[2 * N3 + iyp] - rym * Emf[2 * N3 + iym]) - (rzp * Emf[1 * N3 + izp] - rzm * Emf[1 * N3 + izm])) * inv2h;
                dst[4 * N3 + id] = ((rzp * Emf[0 * N3 + izp] - rzm * Emf[0 * N3 + izm]) - (rxp * Emf[2 * N3 + ixp] - rxm * Emf[2 * N3 + ixm])) * inv2h;
                dst[5 * N3 + id] = ((rxp * Emf[1 * N3 + ixp] - rxm * Emf[1 * N3 + ixm]) - (ryp * Emf[0 * N3 + iyp] - rym * Emf[0 * N3 + iym])) * inv2h;
            }
        }
    }
}

int mhd_cl30_cpu_s2a_s3_from_phaseA(
    const MhdClosureConfig *cfg,
    const float * restrict z_in,
    float * restrict z_out,
    float * restrict v1_v2_scratch,
    const float * restrict phaseA,
    double * restrict red6)
{
    if (cfg == NULL || z_in == NULL || z_out == NULL || v1_v2_scratch == NULL ||
        phaseA == NULL || red6 == NULL || z_in == z_out) {
        return -1;
    }
    if (cfg->Nx <= 0 || cfg->Ny <= 0 || cfg->Nz <= 0 || cfg->h_grid <= 0.0f) {
        return -2;
    }
    const int Nx = cfg->Nx, Ny = cfg->Ny, Nz = cfg->Nz;
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    const size_t N7 = 7 * N3;
    const double h = (double)cfg->h_grid;
    const double dV = h * h * h;
    const double tau = (double)cfg->dt;

    float *v1 = v1_v2_scratch;
    float *v2 = v1_v2_scratch + N7;

    /* ---- Stage (S2a): 2-matvec Skew Relaxation-RK2 ---- */
    mhd_apply_A_skew(z_in, v1, phaseA, Nx, Ny, Nz, cfg->h_grid);
    mhd_apply_A_skew(v1,   v2, phaseA, Nx, Ny, Nz, cfg->h_grid);

    double n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < N7; ++i) {
        const double a = (double)v1[i];
        const double b = (double)v2[i];
        n1 += a * a;
        n2 += b * b;
    }
    n1 *= dV;
    n2 *= dV;
    const double gamma_rev = (n1 > 0.0) ? (n1 / (n1 + 0.25 * tau * tau * n2)) : 0.0;

    const double g_tau = gamma_rev * tau;
    const double g_tau2 = 0.5 * gamma_rev * tau * tau;
    for (size_t i = 0; i < N7; ++i) {
        z_out[i] = (float)((double)z_in[i] + g_tau * (double)v1[i] + g_tau2 * (double)v2[i]);
    }

    /* ---- Stage (S3): zero-FFT curl-curl PSD with shared tau_eff & FP64 cancellation-free diss ---- */
    const float *nu_w  = phaseA + 6 * N3;
    const float *eta_t = phaseA + 12 * N3;
    float *qu_qb = v2;
    float *d_loc_arr = v1 + 6 * N3;

    mhd_cl30_cpu_fd_curl(z_out,          v1,          Nx, Ny, Nz, cfg->h_grid);
    mhd_cl30_cpu_fd_curl(z_out + 3 * N3, v1 + 3 * N3, Nx, Ny, Nz, cfg->h_grid);

    double I_loc = 0.0, max_tr = 0.0;
    for (size_t id = 0; id < N3; ++id) {
        const float wx = v1[0 * N3 + id], wy = v1[1 * N3 + id], wz = v1[2 * N3 + id];
        const float jx = v1[3 * N3 + id], jy = v1[4 * N3 + id], jz = v1[5 * N3 + id];
        float qx, qy, qz, qbx, qby, qbz;
        mhd_sym3_mv(nu_w,  N3, id, wx, wy, wz, &qx,  &qy,  &qz);
        mhd_sym3_mv(eta_t, N3, id, jx, jy, jz, &qbx, &qby, &qbz);
        qu_qb[0 * N3 + id] = qx;  qu_qb[1 * N3 + id] = qy;  qu_qb[2 * N3 + id] = qz;
        qu_qb[3 * N3 + id] = qbx; qu_qb[4 * N3 + id] = qby; qu_qb[5 * N3 + id] = qbz;

        double dl = (double)wx * (double)qx + (double)wy * (double)qy + (double)wz * (double)qz
                  + (double)jx * (double)qbx + (double)jy * (double)qby + (double)jz * (double)qbz;
        if (dl < 0.0) dl = 0.0;
        d_loc_arr[id] = (float)dl;
        I_loc += dl;

        const double tr_u = (double)nu_w[0 * N3 + id]  + (double)nu_w[3 * N3 + id]  + (double)nu_w[5 * N3 + id];
        const double tr_b = (double)eta_t[0 * N3 + id] + (double)eta_t[3 * N3 + id] + (double)eta_t[5 * N3 + id];
        const double tm = (tr_u > tr_b) ? tr_u : tr_b;
        if (tm > max_tr) max_tr = tm;
    }
    I_loc *= dV;

    mhd_cl30_cpu_fd_curl(qu_qb,          v1,          Nx, Ny, Nz, cfg->h_grid);
    mhd_cl30_cpu_fd_curl(qu_qb + 3 * N3, v1 + 3 * N3, Nx, Ny, Nz, cfg->h_grid);

    double Dz_sq = 0.0;
    for (size_t i = 0; i < 6 * N3; ++i) {
        const double val = (double)v1[i];
        Dz_sq += val * val;
    }
    Dz_sq *= dV;

    const double Lambda_max = (4.0 / (h * h)) * max_tr;
    const double tau_eff = tau / (1.0 + tau * Lambda_max);
    double diss = tau_eff * I_loc - 0.5 * tau_eff * tau_eff * Dz_sq;
    if (diss < 0.0) diss = 0.0;
    const double rho_diss = (I_loc > 0.0) ? (diss / I_loc) : 0.0;

    for (size_t i = 0; i < 6 * N3; ++i) {
        z_out[i] = (float)((double)z_out[i] - tau_eff * (double)v1[i]);
    }
    for (size_t id = 0; id < N3; ++id) {
        const double r2 = (double)z_out[6 * N3 + id];
        double e_new = 0.5 * r2 * r2 + rho_diss * (double)d_loc_arr[id];
        if (e_new < 0.0) e_new = 0.0;
        z_out[6 * N3 + id] = (float)sqrt(2.0 * e_new);
    }

    red6[0] = n1;
    red6[1] = n2;
    red6[2] = I_loc;
    red6[3] = Dz_sq;
    red6[4] = max_tr;
    red6[5] = diss;
    return 0;
}

int mhd_cl30_cpu_s2a_s3_step_inplace(
    const MhdClosureConfig *cfg,
    float * restrict z_in,
    float * restrict z_out,
    float * restrict v1_v2_scratch,
    float * restrict phaseA_scratch,
    double * restrict red6,
    const float * restrict weights_v2)
{
    if (cfg == NULL || z_in == NULL || z_out == NULL || v1_v2_scratch == NULL ||
        phaseA_scratch == NULL || red6 == NULL || z_in == z_out) {
        return -1;
    }
    if (cfg->Nx <= 0 || cfg->Ny <= 0 || cfg->Nz <= 0 || cfg->h_grid <= 0.0f) {
        return -2;
    }
    const int Nx = cfg->Nx, Ny = cfg->Ny, Nz = cfg->Nz;
    const size_t N3 = (size_t)Nx * (size_t)Ny * (size_t)Nz;
    if (cfg->tier_id != MHD_TIER_512B && cfg->tier_id != MHD_TIER_4K) {
        return -3;
    }

    mhd_cl30_cpu_fd_curl(z_in,          z_out,          Nx, Ny, Nz, cfg->h_grid);
    mhd_cl30_cpu_fd_curl(z_in + 3 * N3, z_out + 3 * N3, Nx, Ny, Nz, cfg->h_grid);
    mhd_cl30_cpu_germano_lift(
        z_in, phaseA_scratch, phaseA_scratch + 6 * N3, phaseA_scratch + 9 * N3, v1_v2_scratch, Nx, Ny, Nz);

    for (size_t i = 0; i < 10 * N3; ++i) v1_v2_scratch[i] = phaseA_scratch[i];
    const float *Lu = v1_v2_scratch;
    const float *LE = v1_v2_scratch + 6 * N3;
    const float *q2 = v1_v2_scratch + 9 * N3;

    const float dc = cfg->delta_cut;
    const float hg = cfg->h_grid;
    const float inv_h2 = 1.0f / (hg * hg);
    const float pm = cfg->nu / (cfg->eta + cfg->eps_eta);
    const float s_pm = pm / (1.0f + pm);

    for (size_t id = 0; id < N3; ++id) {
        const float ux = z_in[0 * N3 + id], uy = z_in[1 * N3 + id], uz = z_in[2 * N3 + id];
        const float bx = z_in[3 * N3 + id], by = z_in[4 * N3 + id], bz = z_in[5 * N3 + id];
        const float r  = z_in[6 * N3 + id];
        const float wx = z_out[0 * N3 + id], wy = z_out[1 * N3 + id], wz = z_out[2 * N3 + id];
        const float jx = z_out[3 * N3 + id], jy = z_out[4 * N3 + id], jz = z_out[5 * N3 + id];
        const float e_sgs = 0.5f * r * r;
        const float qg = q2[id];
        const float w2 = wx * wx + wy * wy + wz * wz;
        const float j2 = jx * jx + jy * jy + jz * jz;
        const float wd = sqrtf(w2 + j2 + qg * inv_h2 + cfg->eps_delta * cfg->eps_delta);
        const float ud = sqrtf(e_sgs + dc * dc * wd * wd);
        const float inv_wd = 1.0f / wd, inv_ud = 1.0f / ud;
        const float inv_h2w2 = inv_h2 * inv_wd * inv_wd;
        const float pi_re = (dc * dc * wd) / (cfg->nu + cfg->eps_nu);
        const float pi_rm = (dc * dc * wd) / (cfg->eta + cfg->eps_eta);

        float feat[MHD_FEAT_FLAT_FLOATS];
        for (int k = 0; k < MHD_FEAT_FLAT_FLOATS; ++k) feat[k] = 0.0f;
        feat[0] = pi_re / (1.0f + pi_re);
        feat[1] = pi_rm / (1.0f + pi_rm);
        feat[2] = s_pm;
        feat[3] = e_sgs * inv_ud * inv_ud;
        feat[4] = (bx * bx + by * by + bz * bz) * inv_ud * inv_ud;
        feat[5] = (ux * ux + uy * uy + uz * uz) * inv_ud * inv_ud;
        feat[7] = w2 * inv_wd * inv_wd;
        feat[8] = j2 * inv_wd * inv_wd;
        feat[16] = qg * inv_h2w2;
        feat[18] = (LE[0 * N3 + id] * jx + LE[1 * N3 + id] * jy + LE[2 * N3 + id] * jz) * inv_h2w2 * inv_wd;
        feat[19] = jx * inv_wd; feat[20] = jy * inv_wd; feat[21] = jz * inv_wd;
        feat[22] = (jy * bz - jz * by) * inv_ud * inv_wd;
        feat[23] = (jz * bx - jx * bz) * inv_ud * inv_wd;
        feat[24] = (jx * by - jy * bx) * inv_ud * inv_wd;
        feat[25] = (wy * uz - wz * uy) * inv_ud * inv_wd;
        feat[26] = (wz * ux - wx * uz) * inv_ud * inv_wd;
        feat[27] = (wx * uy - wy * ux) * inv_ud * inv_wd;
        feat[40] = LE[0 * N3 + id] * inv_h2w2;
        feat[41] = LE[1 * N3 + id] * inv_h2w2;
        feat[42] = LE[2 * N3 + id] * inv_h2w2;
        feat[43] = bx * inv_ud; feat[44] = by * inv_ud; feat[45] = bz * inv_ud;
        feat[46] = wx * inv_wd; feat[47] = wy * inv_wd; feat[48] = wz * inv_wd;
        float luw0, luw1, luw2, lub0, lub1, lub2;
        mhd_sym3_mv(Lu, N3, id, wx, wy, wz, &luw0, &luw1, &luw2);
        mhd_sym3_mv(Lu, N3, id, bx, by, bz, &lub0, &lub1, &lub2);
        feat[49] = luw0 * inv_h2w2 * inv_wd; feat[50] = luw1 * inv_h2w2 * inv_wd; feat[51] = luw2 * inv_h2w2 * inv_wd;
        feat[52] = lub0 * inv_h2w2 * inv_ud; feat[53] = lub1 * inv_h2w2 * inv_ud; feat[54] = lub2 * inv_h2w2 * inv_ud;
        feat[55] = (jx * bx + jy * by + jz * bz) * inv_ud * inv_wd;
        feat[56] = (ux * wx + uy * wy + uz * wz) * inv_ud * inv_wd;
        feat[57] = (ux * bx + uy * by + uz * bz) * inv_ud * inv_ud;

        float po[24];
        if (cfg->tier_id == MHD_TIER_512B) {
            mhd_point_512b_scalar(feat, po, (weights_v2 != NULL) ? (const MhdWeights512B *)weights_v2 : &mhd_weights_512b_rodata);
        } else {
            mhd_point_4k_scalar(feat, po, (weights_v2 != NULL) ? (const MhdWeights4K *)weights_v2 : &mhd_weights_4k_rodata);
        }

        const float scale_rev = dc * wd;
        const float scale_vis = dc * dc * wd;
        for (int k = 0; k < 6; ++k) phaseA_scratch[k * N3 + id] = scale_rev * po[k];
        const float *Bu = po + 6, *Bb = po + 15;
        phaseA_scratch[6  * N3 + id] = scale_vis * (Bu[0]*Bu[0] + Bu[1]*Bu[1] + Bu[2]*Bu[2]);
        phaseA_scratch[7  * N3 + id] = scale_vis * (Bu[0]*Bu[3] + Bu[1]*Bu[4] + Bu[2]*Bu[5]);
        phaseA_scratch[8  * N3 + id] = scale_vis * (Bu[0]*Bu[6] + Bu[1]*Bu[7] + Bu[2]*Bu[8]);
        phaseA_scratch[9  * N3 + id] = scale_vis * (Bu[3]*Bu[3] + Bu[4]*Bu[4] + Bu[5]*Bu[5]);
        phaseA_scratch[10 * N3 + id] = scale_vis * (Bu[3]*Bu[6] + Bu[4]*Bu[7] + Bu[5]*Bu[8]);
        phaseA_scratch[11 * N3 + id] = scale_vis * (Bu[6]*Bu[6] + Bu[7]*Bu[7] + Bu[8]*Bu[8]);
        phaseA_scratch[12 * N3 + id] = scale_vis * (Bb[0]*Bb[0] + Bb[1]*Bb[1] + Bb[2]*Bb[2]);
        phaseA_scratch[13 * N3 + id] = scale_vis * (Bb[0]*Bb[3] + Bb[1]*Bb[4] + Bb[2]*Bb[5]);
        phaseA_scratch[14 * N3 + id] = scale_vis * (Bb[0]*Bb[6] + Bb[1]*Bb[7] + Bb[2]*Bb[8]);
        phaseA_scratch[15 * N3 + id] = scale_vis * (Bb[3]*Bb[3] + Bb[4]*Bb[4] + Bb[5]*Bb[5]);
        phaseA_scratch[16 * N3 + id] = scale_vis * (Bb[3]*Bb[6] + Bb[4]*Bb[7] + Bb[5]*Bb[8]);
        phaseA_scratch[17 * N3 + id] = scale_vis * (Bb[6]*Bb[6] + Bb[7]*Bb[7] + Bb[8]*Bb[8]);
    }

    return mhd_cl30_cpu_s2a_s3_from_phaseA(cfg, z_in, z_out, v1_v2_scratch, phaseA_scratch, red6);
}

#ifdef __cplusplus
}
#endif
