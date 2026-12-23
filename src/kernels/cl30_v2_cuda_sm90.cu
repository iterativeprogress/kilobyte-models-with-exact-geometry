/*
 * cl30_v2_cuda_sm90.cu — Fused Hopper sm_90 CUDA C++ Metriplectic Clifford v2 Kernel
 *
 * Features:
 *   - Register-resident multi-step metriplectic loop (k = 0..K-1) with ZERO
 *     intermediate HBM round-trips between steps.
 *   - Exact de Groote / Howell-Lafon 8-multiplication Cl+(3,0) product.
 *   - Exact rational quadratic Cayley rotor sandwich (zero sqrtf/rsqrtf).
 *   - Read-only __ldg parameter loads or compile-time __constant__ default weights
 *     matching cl30_v2_avx512.c bit-for-bit.
 *   - Exact IEEE fp32 compile flags (fast-math OFF by default in nvcc; enforce
 *     --prec-div=true --prec-sqrt=true):
 *       nvcc -O3 -std=c++17 -arch=sm_90 --prec-div=true --prec-sqrt=true \
 *            -Xcompiler -fPIC,-Wall,-Wextra -shared cl30_v2_cuda_sm90.cu -o libcl30_v2_cuda.so
 */

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

static constexpr int CL30_V2_S = 16;
static constexpr int CL30_V2_K_MAX = 64;
static constexpr int CL30_V2_PARAMS_COUNT = 1104;
static constexpr int CL30_V2_PARAMS_BYTES = CL30_V2_PARAMS_COUNT * static_cast<int>(sizeof(float));

static_assert(CL30_V2_PARAMS_BYTES == 4416, "Cl30V2Params CUDA table must be 4416 bytes");

/* Default compiled Principal-Axis weights in constant cache (bit-exact with CPU .rodata). */
__device__ __constant__ float CL30_V2_CUDA_DEFAULT_PARAMS[CL30_V2_PARAMS_COUNT] = {
    /* W_mix[3*16*16] = 768 floats */
    5.99999987e-02f, 3.36277336e-02f, -6.02071397e-02f, -2.40886025e-02f, 8.17096513e-03f, 1.40254162e-02f,
    -8.59420933e-03f, 1.11914119e-02f, 6.84865983e-04f, -2.63348576e-02f, 6.71530259e-04f, -1.65707208e-02f,
    1.12629216e-02f, -3.32977274e-03f, 6.23836648e-04f, 1.16407871e-03f, -4.92242239e-02f, 5.99999987e-02f,
    2.51277201e-02f, 1.23931263e-02f, 6.13410957e-03f, -1.60503630e-02f, 1.46332930e-03f, 2.57546920e-03f,
    -2.20648595e-03f, -4.45745001e-03f, -5.29844780e-03f, -1.06634041e-02f, 1.31477043e-03f, -1.06789600e-02f,
    4.43824707e-03f, 6.88720029e-03f, -2.50257943e-02f, 1.20668024e-01f, 5.99999987e-02f, -1.78834680e-03f,
    -8.57823237e-04f, 5.57089737e-03f, 2.81517790e-03f, -1.15927719e-02f, 8.07247963e-03f, 2.26392760e-03f,
    -8.52891803e-03f, -5.42858522e-03f, 7.00507732e-03f, -8.77046399e-03f, -2.41755834e-03f, -5.39326388e-03f,
    -9.34933126e-02f, -2.55922079e-02f, 1.85521562e-02f, 5.99999987e-02f, 1.30297579e-02f, 1.45676471e-02f,
    8.23394395e-03f, 8.36907513e-03f, 3.01512028e-03f, -1.05386889e-02f, -4.25034261e-04f, 6.87070657e-03f,
    -1.90903986e-04f, -1.63075444e-03f, -1.51589634e-02f, -9.43297148e-03f, -1.48995044e-02f, -4.90568904e-03f,
    8.57224222e-04f, -1.41478442e-02f, 5.99999987e-02f, -3.09686526e-03f, 3.91820744e-02f, -3.90740037e-02f,
    -1.09851062e-02f, -2.32271068e-05f, -6.96451915e-03f, 3.46278655e-03f, 1.78680103e-03f, -6.62755547e-03f,
    2.25570146e-03f, 1.04698557e-02f, 8.94580595e-03f, 2.18137726e-03f, 3.56583367e-03f, 2.68768775e-03f,
    -1.22874631e-02f, 5.99999987e-02f, 2.20794557e-03f, -1.12618037e-01f, -6.00934075e-03f, -4.24056733e-03f,
    3.42656532e-03f, -3.27850692e-03f, 8.59854370e-03f, -3.07208335e-04f, 7.67985685e-03f, 7.42564094e-04f,
    -5.51320752e-03f, -5.69599168e-03f, 1.44345565e-02f, -5.02718240e-03f, -5.36424145e-02f, -2.77839694e-02f,
    5.99999987e-02f, -6.23364039e-02f, 7.48000620e-03f, -5.21346461e-03f, -6.53386908e-03f, 5.33186784e-03f,
    5.73707232e-03f, -7.12130498e-03f, -1.46654295e-03f, -2.87117925e-03f, -1.18928393e-02f, -7.47548789e-03f,
    -1.43171530e-02f, 9.32546984e-03f, -7.16338307e-03f, 3.92473266e-02f, 3.35017871e-03f, 5.99999987e-02f,
    -6.13487139e-03f, -7.07649114e-03f, -5.19739091e-03f, 1.01097319e-02f, -1.58803770e-03f, 8.82466696e-03f,
    1.77945453e-03f, 1.62544567e-02f, -5.10559743e-03f, -6.79059932e-03f, 3.14521114e-03f, 8.10964312e-03f,
    -5.58846211e-03f, 6.98006665e-03f, -3.02165281e-03f, 4.02393239e-03f, 5.99999987e-02f, -2.11379174e-02f,
    -4.56925221e-02f, -3.28026973e-02f, 4.96920105e-03f, 1.33434965e-04f, 2.64702621e-03f, -6.61902223e-03f,
    -6.14747545e-03f, 7.19447294e-03f, -2.29303888e-03f, -3.16422991e-03f, -9.25864279e-03f, -6.19680434e-03f,
    9.97410249e-03f, 1.62149798e-02f, -8.52869898e-02f, 5.99999987e-02f, -4.56012785e-02f, 1.08812071e-01f,
    -1.22935073e-02f, -1.45714656e-02f, 4.95910132e-03f, 3.57399840e-04f, -9.23815090e-03f, 1.08525846e-02f,
    4.08832217e-03f, -1.77448720e-03f, 3.96206556e-03f, -3.06766568e-04f, 1.43315960e-02f, 2.79715681e-03f,
    -2.36443393e-02f, 4.93297800e-02f, 5.99999987e-02f, -4.35461365e-02f, 2.98183504e-03f, 1.10586807e-02f,
    2.16166768e-03f, -6.52240682e-03f, -1.33834006e-02f, 1.01420493e-03f, -1.07424231e-02f, -1.27593731e-03f,
    -2.10775668e-03f, -7.54939718e-03f, 1.17893368e-02f, 3.40364920e-03f, -1.06956977e-02f, 1.71619523e-02f,
    3.61550711e-02f, 5.99999987e-02f, -2.36563865e-04f, 5.71149075e-03f, 1.96902305e-02f, 1.74755615e-03f,
    -2.77187489e-03f, 9.28857643e-03f, 3.21262376e-03f, 3.71435541e-04f, 6.60103606e-03f, 1.47979741e-03f,
    5.71011007e-03f, 3.22095957e-03f, 1.18326340e-02f, 1.26571553e-02f, 2.74522416e-03f, -4.68533544e-04f,
    5.99999987e-02f, 4.84737717e-02f, -6.27329946e-02f, 4.06286493e-02f, -3.67390085e-03f, 3.14356829e-03f,
    -4.22311574e-03f, -5.19867009e-03f, 5.76480292e-03f, -6.08477625e-04f, 2.87010008e-03f, -3.46661313e-03f,
    1.49207620e-03f, -4.98420699e-03f, 3.92251043e-03f, -3.66580277e-03f, -6.50363136e-03f, 5.99999987e-02f,
    8.43889173e-03f, -5.90392165e-02f, 7.14236125e-03f, -5.37023088e-03f, -9.19803884e-03f, 3.23811383e-03f,
    -7.82324094e-03f, -5.00572938e-03f, -1.97519083e-04f, -6.08860003e-03f, -2.78562959e-03f, -3.14651686e-03f,
    9.88948159e-03f, -5.91266947e-03f, -7.05118198e-03f, -8.21433812e-02f, 5.99999987e-02f, -5.00905849e-02f,
    7.30111776e-03f, 6.58676028e-03f, -1.75913032e-02f, -8.51799361e-03f, 3.03923525e-03f, -4.56207618e-03f,
    4.58182767e-03f, -1.33812884e-02f, -9.29938816e-03f, -5.50003629e-03f, 5.59648545e-03f, 1.60504563e-03f,
    -1.74062196e-02f, -5.14981076e-02f, -4.14800495e-02f, 5.99999987e-02f, 7.99999982e-02f, -5.38928024e-02f,
    3.04040536e-02f, 5.09746233e-03f, 1.93867611e-03f, 7.60656374e-04f, 6.73840055e-04f, 2.26188637e-03f,
    -4.24003741e-03f, -1.82246021e-03f, -6.56675827e-03f, 5.58134234e-05f, -6.90154964e-03f, 3.42011824e-03f,
    3.54527635e-03f, -3.12979636e-03f, -5.14004529e-02f, 7.99999982e-02f, -3.89633477e-02f, 4.76390235e-02f,
    8.30398593e-03f, -5.12515102e-03f, 6.55995402e-03f, 9.12605412e-03f, 6.23121485e-03f, 5.71300089e-03f,
    -1.46582918e-02f, -1.13641971e-03f, -2.57267500e-03f, -5.71685471e-03f, 3.12247616e-03f, -5.69225522e-03f,
    -2.18056515e-02f, -1.13545582e-01f, 7.99999982e-02f, -1.04815669e-01f, 5.54448366e-03f, -5.07316831e-03f,
    -1.05382539e-02f, -7.67030334e-03f, 1.80406540e-04f, 6.30233809e-03f, 3.47590866e-03f, 1.43539514e-02f,
    -4.92263027e-03f, 1.82297011e-03f, -5.60601847e-03f, -5.61966700e-03f, 2.41190623e-02f, 1.36839459e-02f,
    -1.25943765e-01f, 7.99999982e-02f, -7.48129969e-04f, 1.24122677e-02f, -2.10364573e-02f, 2.66355742e-03f,
    1.07955141e-02f, -9.36636701e-03f, 9.33381729e-03f, 6.07132772e-03f, 3.14226071e-03f, -3.58884293e-03f,
    3.60723678e-03f, -4.16562846e-03f, -1.86543092e-02f, 6.44481787e-03f, -2.57732952e-03f, -6.14536833e-03f,
    7.99999982e-02f, -4.15937528e-02f, 2.75119282e-02f, -2.94118430e-02f, 1.12947414e-03f, -2.72640726e-03f,
    1.33694038e-02f, -1.23596052e-02f, 9.29874368e-03f, -4.35051136e-03f, 8.92742682e-05f, -4.52423701e-03f,
    6.87653339e-03f, 4.06935485e-03f, -1.53479353e-02f, -3.17931222e-03f, -2.57620253e-02f, 7.99999982e-02f,
    -5.94442785e-02f, -2.67414339e-02f, 4.96607367e-03f, 4.87660710e-03f, 2.09080652e-04f, 9.49877221e-03f,
    -4.75882692e-03f, -4.23729885e-03f, -1.00982320e-02f, -3.21665290e-03f, -2.32345215e-03f, 4.70659044e-03f,
    -5.15122386e-03f, -1.34051032e-02f, 4.23803590e-02f, -3.87161821e-02f, 7.99999982e-02f, -7.24709779e-02f,
    -4.32292372e-03f, -1.40187154e-02f, 6.50660647e-03f, -1.15077728e-02f, -6.19006297e-03f, -3.29140062e-03f,
    -3.44930799e-03f, -7.35187856e-03f, -2.94257398e-03f, 6.16263482e-04f, 7.51622999e-03f, 1.00378841e-02f,
    4.56774719e-02f, -8.98807570e-02f, -3.00579015e-02f, 7.99999982e-02f, -5.25815599e-03f, -8.99266452e-03f,
    -4.39497782e-03f, -4.72549815e-04f, -2.98478431e-03f, 2.83776596e-03f, -4.69310069e-03f, -1.71195902e-02f,
    2.35741562e-03f, -5.65024966e-04f, 1.94808841e-02f, 6.46781223e-03f, -1.46058062e-02f, -7.90854264e-03f,
    2.41189660e-03f, 1.01518426e-02f, 7.99999982e-02f, 7.09993839e-02f, -5.13134487e-02f, 5.38724586e-02f,
    -7.08407024e-03f, -3.48935393e-03f, 1.24555535e-03f, -7.12883333e-03f, -7.10006431e-03f, 6.23967079e-03f,
    -5.73947700e-03f, 8.11670814e-03f, 4.35514050e-03f, -4.68593417e-03f, -1.24427397e-02f, -4.41390416e-03f,
    -4.31040786e-02f, 7.99999982e-02f, -2.28246879e-02f, -9.69023779e-02f, -1.40670333e-02f, 9.46523156e-03f,
    5.99892111e-03f, -1.78497762e-03f, 5.14462264e-03f, 1.30947754e-02f, 1.48720969e-03f, 2.13327054e-02f,
    2.88491999e-03f, 3.32937646e-03f, 6.74813334e-03f, -2.80081527e-03f, -5.85082695e-02f, 1.55969337e-01f,
    7.99999982e-02f, 1.17724225e-01f, 1.32494629e-03f, -1.13329282e-02f, 5.37263323e-03f, -5.19804284e-03f,
    -9.91886947e-03f, 1.13248592e-02f, -8.72123404e-04f, 1.02833821e-03f, -7.88994541e-04f, 6.31584739e-03f,
    -1.07241059e-02f, 1.52386678e-03f, 5.75199425e-02f, 1.40358815e-02f, 5.18785343e-02f, 7.99999982e-02f,
    2.18160590e-03f, 9.83129721e-03f, 4.06331522e-03f, -1.44123798e-03f, 1.00184996e-02f, -6.29234314e-03f,
    7.61767151e-03f, -1.69076340e-03f, 7.55796721e-03f, 9.12339706e-03f, -1.12235639e-03f, -1.21295247e-02f,
    1.75203104e-02f, 5.94755169e-03f, 2.32676044e-03f, 1.71753373e-02f, 7.99999982e-02f, -8.42398778e-02f,
    -4.55278642e-02f, 1.04733068e-03f, -1.54003762e-02f, 5.81954792e-03f, -1.38481017e-02f, 5.05177863e-03f,
    -3.14087304e-03f, 1.99416047e-03f, -2.61352095e-03f, -2.78973510e-03f, -1.20605072e-02f, -5.43694058e-03f,
    1.09453138e-03f, 9.13791358e-03f, 2.89537925e-02f, 7.99999982e-02f, 8.54320899e-02f, -1.83015503e-02f,
    5.50264353e-03f, 3.44430539e-03f, 7.86828622e-03f, -5.25445212e-03f, 1.45439024e-03f, -2.49254168e-03f,
    9.71397571e-03f, -7.79189961e-03f, 1.25208194e-03f, 3.95533536e-03f, -4.56548238e-04f, 1.66979432e-02f,
    -1.92232430e-03f, 9.90474522e-02f, 7.99999982e-02f, 4.55490388e-02f, -6.09091390e-03f, -1.34275556e-02f,
    5.89112937e-03f, -6.60933182e-03f, -8.72906204e-03f, 4.06223786e-04f, -3.94030800e-03f, -7.49381306e-03f,
    -6.94274390e-03f, 9.60778072e-03f, -3.95213626e-03f, -8.73883907e-03f, 5.20169660e-02f, 5.76818222e-03f,
    6.08260632e-02f, 7.99999982e-02f, 1.00000001e-01f, 2.80142073e-02f, 6.84642568e-02f, -4.84241499e-03f,
    1.21172413e-03f, -9.49364621e-03f, -6.01027161e-03f, -1.78919837e-03f, -2.19865353e-03f, -1.08504680e-03f,
    4.43107588e-03f, 4.55167098e-03f, -9.52090137e-03f, 4.32595564e-03f, -1.00668911e-02f, -5.07431477e-03f,
    1.35188187e-02f, 1.00000001e-01f, -1.12472594e-01f, 4.51318473e-02f, -1.25921983e-02f, -5.83027676e-03f,
    -5.81724197e-03f, -1.06991809e-02f, 4.45285998e-03f, -3.59824090e-03f, 1.25866802e-02f, 1.63761049e-03f,
    -1.69193614e-02f, -2.47630116e-04f, -1.21388789e-02f, 1.15384934e-02f, -8.80205631e-02f, -6.07284382e-02f,
    1.00000001e-01f, -7.86384866e-02f, 2.88271857e-03f, 9.19399317e-03f, -5.66834956e-03f, -3.18187242e-03f,
    -4.77000931e-03f, -8.10132886e-04f, 5.35271922e-03f, -1.13081571e-03f, -3.29767168e-03f, -7.89082237e-03f,
    -3.61985900e-03f, -9.74880252e-03f, -1.79733522e-02f, 5.52943647e-02f, -1.56533485e-03f, 1.00000001e-01f,
    1.33487238e-02f, -4.93815681e-03f, 1.61849502e-02f, 9.06227870e-05f, -3.11933388e-03f, -2.35631014e-03f,
    -4.22459655e-03f, -7.63057731e-03f, 9.75686312e-03f, 6.12763688e-03f, -3.23236408e-03f, 6.78895693e-03f,
    -4.86053154e-03f, 6.85047824e-04f, 4.87070670e-03f, 1.28436862e-02f, 1.00000001e-01f, -1.25957727e-01f,
    2.58631399e-03f, -2.71093361e-02f, 9.48945247e-03f, 4.61900653e-03f, -1.55209098e-03f, 7.33045675e-03f,
    1.24775795e-02f, -3.52094881e-03f, 1.28442980e-02f, -1.44739319e-02f, -8.75680707e-03f, 2.35319952e-03f,
    4.94400924e-03f, 1.05102640e-02f, 3.27900201e-02f, 1.00000001e-01f, -2.97744311e-02f, 2.09246259e-02f,
    4.51733591e-03f, 1.85033660e-02f, 2.92311795e-03f, -8.56399070e-03f, 2.18722573e-03f, 9.28139407e-03f,
    5.74736390e-03f, 1.46834496e-02f, 2.61483277e-04f, 2.63395428e-04f, -7.85121601e-03f, 6.61517447e-03f,
    6.91342577e-02f, 1.27217537e-02f, 1.00000001e-01f, -6.24346472e-02f, -4.35953727e-03f, 9.12586413e-03f,
    1.23052299e-03f, 6.62970683e-03f, 2.01133080e-03f, 1.26999628e-03f, 1.04392609e-02f, 2.98979052e-04f,
    4.32387181e-03f, -1.89815660e-03f, 6.75241230e-03f, 8.15059617e-03f, -1.84463114e-02f, 6.37529045e-02f,
    6.60576811e-03f, 1.00000001e-01f, 1.82835106e-02f, -1.35383371e-03f, 4.98422189e-03f, -7.18778116e-04f,
    1.76968314e-02f, 2.33455491e-03f, 9.28695314e-03f, 8.73455033e-03f, -7.71434465e-03f, -5.00114448e-03f,
    -9.36686154e-03f, -1.06123742e-03f, 4.04197630e-03f, 2.92407395e-03f, -4.73765517e-03f, -2.61065597e-03f,
    1.00000001e-01f, 3.03242006e-03f, 1.92658249e-02f, 5.85054345e-02f, 7.25351693e-03f, 1.07994648e-02f,
    6.83967257e-03f, -6.77347416e-04f, 3.25582153e-03f, 1.27022248e-02f, -1.14757111e-02f, 2.60664034e-03f,
    9.02671181e-03f, -4.55349404e-03f, -8.72395653e-03f, 3.94510804e-03f, -8.06233287e-02f, 1.00000001e-01f,
    1.15392141e-01f, 1.64992157e-02f, 4.15887916e-04f, -8.66355200e-04f, -9.66575276e-03f, -3.83102125e-03f,
    -4.01246408e-03f, 2.87656463e-03f, 6.35524804e-04f, -7.39543559e-03f, 5.60369389e-03f, 3.10090370e-03f,
    1.03441067e-02f, -4.62561334e-03f, -9.21733305e-02f, -9.99248400e-02f, 1.00000001e-01f, -2.10216120e-02f,
    -4.34329454e-03f, -4.54991078e-03f, 7.85598438e-03f, 2.77385931e-03f, 7.33087445e-03f, -3.66364699e-03f,
    -1.18476863e-03f, -8.84326734e-03f, -3.03024333e-03f, 2.31455173e-03f, -3.61325266e-03f, -3.75619670e-03f,
    -1.62817329e-01f, 5.67437895e-02f, -1.48257185e-02f, 1.00000001e-01f, -2.31502671e-03f, -3.04665742e-03f,
    5.27101848e-03f, 1.35858022e-02f, -4.06124536e-03f, 8.55424907e-03f, 1.73420401e-03f, -8.97861924e-03f,
    -2.29870575e-03f, -6.18853664e-04f, -9.68270842e-03f, 1.68281177e-03f, 1.84886679e-02f, -1.43080624e-03f,
    1.67353940e-03f, 1.25406999e-02f, 1.00000001e-01f, 3.19248736e-02f, -1.01247511e-04f, -5.97493835e-02f,
    3.13587510e-03f, -9.97275207e-03f, 8.32434744e-03f, -1.02469872e-03f, 5.99150313e-03f, -9.28878132e-03f,
    -5.06714592e-03f, -7.60956202e-03f, 8.23369343e-03f, -5.43450424e-03f, -9.17820632e-03f, -9.64257680e-03f,
    -1.51191458e-01f, 1.00000001e-01f, -1.83041729e-02f, -1.59149244e-02f, -2.16562604e-03f, 7.01077702e-03f,
    4.94968332e-03f, -8.20303895e-03f, -2.87306379e-04f, -5.48163522e-03f, -2.39979988e-03f, -2.85769720e-03f,
    5.03498875e-03f, 1.91331208e-02f, -6.05398696e-03f, 5.83120203e-03f, -2.73252483e-02f, 3.19024436e-02f,
    1.00000001e-01f, 1.55993188e-02f, 1.16544566e-03f, -6.37807325e-03f, -1.36496443e-02f, -4.69602365e-03f,
    5.35870786e-04f, -8.39297567e-03f, -1.27913980e-02f, 1.69774257e-02f, 2.04446656e-03f, 1.61672011e-03f,
    1.20720463e-02f, 5.61923627e-03f, -1.23127818e-01f, 8.89292732e-02f, -1.02869431e-02f, 1.00000001e-01f,
    /* b_field[16*3] = 48 floats */
    -2.12880656e-01f, -8.40396062e-03f, 1.75919890e-01f, 6.26564920e-02f, -1.26034841e-01f, 2.10557222e-01f,
    3.96873832e-01f, 4.38231789e-02f, 1.06368706e-01f, -5.16842045e-02f, -6.88522086e-02f, 3.97857249e-01f,
    9.92011130e-02f, 1.05505861e-01f, -2.23032534e-02f, -2.32662167e-02f, -2.34656408e-02f, 4.55779731e-01f,
    -1.15089588e-01f, 1.57169700e-01f, 3.06368768e-01f, 5.17481677e-02f, -1.15998074e-01f, -2.67481208e-02f,
    -2.32716382e-01f, -5.87231517e-02f, 1.68011487e-01f, -9.62291807e-02f, 4.33189534e-02f, 4.41864491e-01f,
    1.08892046e-01f, 2.45768670e-02f, 2.45259732e-01f, 8.06935504e-02f, -5.35765328e-02f, 3.76281500e-01f,
    4.65901382e-02f, -4.54848679e-03f, 2.18474150e-01f, 1.19820781e-01f, 3.30080032e-01f, 5.04050255e-01f,
    1.35865688e-01f, -1.24691524e-01f, 2.98446268e-01f, 1.29147932e-01f, -2.43843019e-01f, 3.83503973e-01f,
    /* R_pre[16*4] = 64 floats */
    9.75560606e-01f, -9.82074887e-02f, 1.30638763e-01f, 1.46868214e-01f, 9.62913096e-01f, 2.65706569e-01f,
    3.50047136e-03f, 4.67577614e-02f, 7.91347980e-01f, -2.27412581e-01f, -5.66120028e-01f, 3.94967273e-02f,
    9.25778210e-01f, 2.64270097e-01f, -1.82598367e-01f, 1.99383587e-01f, 9.51770842e-01f, 2.04200342e-01f,
    -1.92394570e-01f, -1.24173090e-01f, 9.78419006e-01f, 1.69634238e-01f, 5.86946569e-02f, -1.02349423e-01f,
    9.97966886e-01f, 5.67775704e-02f, 2.89544538e-02f, 1.93310025e-05f, 9.80694950e-01f, 1.48907080e-01f,
    1.10539056e-01f, -6.20102920e-02f, 8.85953486e-01f, -1.65261067e-02f, -7.86551535e-02f, 4.56756741e-01f,
    8.82050097e-01f, -1.96549371e-01f, -4.24233615e-01f, 5.81526384e-02f, 9.54127848e-01f, 1.79966763e-01f,
    1.94914863e-01f, 1.38781756e-01f, 9.90065277e-01f, 6.60908818e-02f, -1.60534773e-03f, -1.24097832e-01f,
    9.71518993e-01f, 1.21194646e-01f, 1.52720630e-01f, -1.34681106e-01f, 9.33076322e-01f, 2.87307799e-01f,
    2.13499635e-01f, -3.52239460e-02f, 9.50442731e-01f, -2.81626880e-01f, -1.20377183e-01f, 5.34252450e-02f,
    9.62668002e-01f, 1.16252534e-01f, -2.70108622e-03f, -2.44435042e-01f,
    /* R_post[16*4] = 64 floats */
    9.80458021e-01f, -1.79006666e-01f, 2.58940496e-02f, -7.73837194e-02f, 9.93801713e-01f, -2.94284653e-02f,
    5.17097153e-02f, 9.39050615e-02f, 9.77234840e-01f, -7.19390251e-03f, 2.11577490e-01f, 1.39736691e-02f,
    9.81876969e-01f, -1.32910371e-01f, -1.34984627e-01f, -5.61508210e-03f, 9.95016038e-01f, 7.89520964e-02f,
    -5.87459169e-02f, -1.60820596e-02f, 9.73660767e-01f, -1.03195503e-01f, -4.97010071e-03f, 2.03250766e-01f,
    9.55390036e-01f, 1.12428382e-01f, -1.00709915e-01f, 2.53864497e-01f, 9.37226295e-01f, 6.50840476e-02f,
    1.89300075e-01f, -2.85545677e-01f, 9.66780782e-01f, 2.13487983e-01f, -7.57181719e-02f, -1.18425131e-01f,
    9.88338590e-01f, 6.83553219e-02f, 5.42240823e-03f, -1.35959387e-01f, 9.71243083e-01f, 2.17517853e-01f,
    5.51253818e-02f, -7.95867592e-02f, 9.43382382e-01f, -2.59398013e-01f, -1.57945871e-01f, -1.33399531e-01f,
    9.72741425e-01f, 1.68025658e-01f, 6.43419474e-02f, 1.46292716e-01f, 9.84360754e-01f, 1.75579756e-01f,
    -3.41289863e-03f, -1.39252692e-02f, 9.90159988e-01f, 1.29439741e-01f, 3.57629620e-02f, -3.93648036e-02f,
    9.53453720e-01f, 1.01973735e-01f, -2.51959860e-01f, -1.30551338e-01f,
    /* gamma[16] = 16 floats */
    6.49999976e-01f, 8.43265295e-01f, 9.45634902e-01f, 9.08962786e-01f, 7.50496447e-01f, 5.44765055e-01f,
    3.88527274e-01f, 3.55264217e-01f, 4.60620016e-01f, 6.55044198e-01f, 8.47095966e-01f, 9.46450472e-01f,
    9.06379700e-01f, 7.45729506e-01f, 5.40056288e-01f, 3.86091262e-01f,
    /* alpha_base[16] = 16 floats */
    1.80000007e-01f, 1.72654957e-01f, 1.52418137e-01f, 1.24244235e-01f, 9.50311869e-02f, 7.19313845e-02f,
    6.06004484e-02f, 6.38125986e-02f, 8.07813853e-02f, 1.07352249e-01f, 1.37019739e-01f, 1.62520185e-01f,
    1.77610219e-01f, 1.78595260e-01f, 1.65234134e-01f, 1.40798122e-01f,
    /* alpha_k[64] = 64 floats */
    1.20000005e+00f, 1.17879462e+00f, 1.15887392e+00f, 1.14016020e+00f, 1.12258029e+00f, 1.10606551e+00f,
    1.09055126e+00f, 1.07597697e+00f, 1.06228578e+00f, 1.04942405e+00f, 1.03734159e+00f, 1.02599108e+00f,
    1.01532829e+00f, 1.00531161e+00f, 9.95901704e-01f, 9.87061977e-01f, 9.78757858e-01f, 9.70956802e-01f,
    9.63628411e-01f, 9.56744015e-01f, 9.50276732e-01f, 9.44201231e-01f, 9.38493848e-01f, 9.33132291e-01f,
    9.28095579e-01f, 9.23363984e-01f, 9.18919086e-01f, 9.14743543e-01f, 9.10820901e-01f, 9.07135963e-01f,
    9.03674245e-01f, 9.00422335e-01f, 8.97367358e-01f, 8.94497514e-01f, 8.91801536e-01f, 8.89268935e-01f,
    8.86889756e-01f, 8.84654701e-01f, 8.82555068e-01f, 8.80582690e-01f, 8.78729761e-01f, 8.76989126e-01f,
    8.75353932e-01f, 8.73817801e-01f, 8.72374773e-01f, 8.71019185e-01f, 8.69745672e-01f, 8.68549347e-01f,
    8.67425501e-01f, 8.66369724e-01f, 8.65377963e-01f, 8.64446223e-01f, 8.63570988e-01f, 8.62748802e-01f,
    8.61976385e-01f, 8.61250758e-01f, 8.60569119e-01f, 8.59928787e-01f, 8.59327197e-01f, 8.58762085e-01f,
    8.58231246e-01f, 8.57732534e-01f, 8.57264042e-01f, 8.56823921e-01f,
    /* dt_k[64] = 64 floats */
    2.19999999e-01f, 2.15918943e-01f, 2.12004438e-01f, 2.08249688e-01f, 2.04648167e-01f, 2.01193631e-01f,
    1.97880074e-01f, 1.94701746e-01f, 1.91653132e-01f, 1.88728929e-01f, 1.85924068e-01f, 1.83233663e-01f,
    1.80653065e-01f, 1.78177774e-01f, 1.75803512e-01f, 1.73526138e-01f, 1.71341717e-01f, 1.69246435e-01f,
    1.67236656e-01f, 1.65308893e-01f, 1.63459823e-01f, 1.61686197e-01f, 1.59984961e-01f, 1.58353150e-01f,
    1.56787947e-01f, 1.55286610e-01f, 1.53846532e-01f, 1.52465239e-01f, 1.51140317e-01f, 1.49869472e-01f,
    1.48650482e-01f, 1.47481233e-01f, 1.46359712e-01f, 1.45283952e-01f, 1.44252107e-01f, 1.43262357e-01f,
    1.42313018e-01f, 1.41402408e-01f, 1.40528962e-01f, 1.39691159e-01f, 1.38887554e-01f, 1.38116747e-01f,
    1.37377396e-01f, 1.36668205e-01f, 1.35987967e-01f, 1.35335490e-01f, 1.34709641e-01f, 1.34109333e-01f,
    1.33533522e-01f, 1.32981211e-01f, 1.32451445e-01f, 1.31943300e-01f, 1.31455883e-01f, 1.30988359e-01f,
    1.30539924e-01f, 1.30109772e-01f, 1.29697189e-01f, 1.29301444e-01f, 1.28921852e-01f, 1.28557742e-01f,
    1.28208503e-01f, 1.27873510e-01f, 1.27552181e-01f, 1.27243966e-01f
};

__device__ __forceinline__ void cl30_v2_cu_mul_degroote8(
    float as, float ax, float ay, float az,
    float bs, float bx, float by, float bz,
    float *os, float *ox, float *oy, float *oz)
{
    const float A = (as + ax) * (bs + bx);
    const float B = (az - ay) * (by - bz);
    const float C = (as - ax) * (by + bz);
    const float D = (ay + az) * (bs - bx);
    const float E = (ax + az) * (bx + by);
    const float F = (ax - az) * (bx - by);
    const float G = (as + ay) * (bs - bz);
    const float H = (as - ay) * (bs + bz);

    const float sum_ef = E + F;
    const float dif_ef = E - F;
    const float sum_gh = G + H;
    const float dif_gh = G - H;

    *os = fmaf(sum_gh - sum_ef, 0.5f, B);
    *ox = fmaf(-(sum_ef + sum_gh), 0.5f, A);
    *oy = fmaf(dif_ef + dif_gh, 0.5f, C);
    *oz = fmaf(dif_ef - dif_gh, 0.5f, D);
}

__device__ __forceinline__ void cl30_v2_cu_sandwich_rational(
    float rs, float rx, float ry, float rz,
    float ms, float mx, float my, float mz,
    float *os, float *ox, float *oy, float *oz)
{
    const float nsq = fmaf(rz, rz, fmaf(ry, ry, fmaf(rx, rx, rs * rs)));
    if (nsq > 0.0f) {
        const float inv_s = 1.0f / nsq;
        float ts, tx, ty, tz;
        float qs, qx, qy, qz;
        cl30_v2_cu_mul_degroote8(rs, rx, ry, rz, ms, mx, my, mz, &ts, &tx, &ty, &tz);
        cl30_v2_cu_mul_degroote8(ts, tx, ty, tz, rs, -rx, -ry, -rz, &qs, &qx, &qy, &qz);
        *os = qs * inv_s;
        *ox = qx * inv_s;
        *oy = qy * inv_s;
        *oz = qz * inv_s;
    } else {
        *os = ms;
        *ox = mx;
        *oy = my;
        *oz = mz;
    }
}

/* Template avoids dynamic branches inside the hot parameter-read loop. */
template <bool USE_CONST>
__device__ __forceinline__ float cl30_v2_load_param(const float * __restrict__ params, int idx) {
    return USE_CONST ? CL30_V2_CUDA_DEFAULT_PARAMS[idx] : __ldg(&params[idx]);
}

template <bool USE_CONST>
__global__ __launch_bounds__(128) void cl30_v2_fused_sm90_kernel(
    int B,
    int K,
    const float * __restrict__ x_in,
    float * __restrict__ x_out,
    const float * __restrict__ params)
{
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (b >= B) return;

    /* Parameter offsets matching Cl30V2Params (4416 B). */
    constexpr int OFF_WX = 0;
    constexpr int OFF_WY = 256;
    constexpr int OFF_WZ = 512;
    constexpr int OFF_BFIELD = 768;
    constexpr int OFF_RPRE = 816;
    constexpr int OFF_RPOST = 880;
    constexpr int OFF_GAMMA = 944;
    constexpr int OFF_ALPHA_BASE = 960;
    constexpr int OFF_ALPHA_K = 976;
    constexpr int OFF_DT_K = 1040;

    float ms[CL30_V2_S], mx[CL30_V2_S], my[CL30_V2_S], mz[CL30_V2_S];
    const float *in = x_in + static_cast<size_t>(b) * (CL30_V2_S * 4);

    /* Load input & apply pre-loop rational rotor (register-resident state). */
    #pragma unroll
    for (int i = 0; i < CL30_V2_S; ++i) {
        const float rs = cl30_v2_load_param<USE_CONST>(params, OFF_RPRE + i * 4 + 0);
        const float rx = cl30_v2_load_param<USE_CONST>(params, OFF_RPRE + i * 4 + 1);
        const float ry = cl30_v2_load_param<USE_CONST>(params, OFF_RPRE + i * 4 + 2);
        const float rz = cl30_v2_load_param<USE_CONST>(params, OFF_RPRE + i * 4 + 3);
        cl30_v2_cu_sandwich_rational(
            rs, rx, ry, rz,
            in[i * 4 + 0], in[i * 4 + 1], in[i * 4 + 2], in[i * 4 + 3],
            &ms[i], &mx[i], &my[i], &mz[i]);
    }

    /* Register-resident multi-step metriplectic loop (zero HBM round-trips). */
    for (int step = 0; step < K; ++step) {
        const int k_idx = (step < CL30_V2_K_MAX) ? step : (CL30_V2_K_MAX - 1);
        const float two_ak = 2.0f * cl30_v2_load_param<USE_CONST>(params, OFF_ALPHA_K + k_idx);
        const float dt = cl30_v2_load_param<USE_CONST>(params, OFF_DT_K + k_idx);

        float ns[CL30_V2_S], nx[CL30_V2_S], ny[CL30_V2_S], nz[CL30_V2_S];
        #pragma unroll
        for (int i = 0; i < CL30_V2_S; ++i) {
            float bx = cl30_v2_load_param<USE_CONST>(params, OFF_BFIELD + i * 3 + 0);
            float by = cl30_v2_load_param<USE_CONST>(params, OFF_BFIELD + i * 3 + 1);
            float bz = cl30_v2_load_param<USE_CONST>(params, OFF_BFIELD + i * 3 + 2);
            #pragma unroll
            for (int j = 0; j < CL30_V2_S; ++j) {
                bx = fmaf(cl30_v2_load_param<USE_CONST>(params, OFF_WX + i * CL30_V2_S + j), mx[j], bx);
                by = fmaf(cl30_v2_load_param<USE_CONST>(params, OFF_WY + i * CL30_V2_S + j), my[j], by);
                bz = fmaf(cl30_v2_load_param<USE_CONST>(params, OFF_WZ + i * CL30_V2_S + j), mz[j], bz);
            }

            const float mxi = mx[i], myi = my[i], mzi = mz[i];
            const float cx = fmaf(myi, bz, -mzi * by);
            const float cy = fmaf(mzi, bx, -mxi * bz);
            const float cz = fmaf(mxi, by, -myi * bx);

            const float g = cl30_v2_load_param<USE_CONST>(params, OFF_GAMMA + i);
            const float a2 = two_ak * cl30_v2_load_param<USE_CONST>(params, OFF_ALPHA_BASE + i);

            const float vx = dt * fmaf(a2, cx, g * bx);
            const float vy = dt * fmaf(a2, cy, g * by);
            const float vz = dt * fmaf(a2, cz, g * bz);

            const float s = fmaf(vz, vz, fmaf(vy, vy, fmaf(vx, vx, 1.0f)));
            const float inv_s = 1.0f / s;
            float ts, tx, ty, tz;
            float qs, qx, qy, qz;
            cl30_v2_cu_mul_degroote8(1.0f, vx, vy, vz, ms[i], mxi, myi, mzi, &ts, &tx, &ty, &tz);
            cl30_v2_cu_mul_degroote8(ts, tx, ty, tz, 1.0f, -vx, -vy, -vz, &qs, &qx, &qy, &qz);
            ns[i] = qs * inv_s;
            nx[i] = qx * inv_s;
            ny[i] = qy * inv_s;
            nz[i] = qz * inv_s;
        }
        #pragma unroll
        for (int i = 0; i < CL30_V2_S; ++i) {
            ms[i] = ns[i];
            mx[i] = nx[i];
            my[i] = ny[i];
            mz[i] = nz[i];
        }
    }

    /* Post-loop rational rotor sandwich & single coalesced-style output write. */
    float *out = x_out + static_cast<size_t>(b) * (CL30_V2_S * 4);
    #pragma unroll
    for (int i = 0; i < CL30_V2_S; ++i) {
        const float rs = cl30_v2_load_param<USE_CONST>(params, OFF_RPOST + i * 4 + 0);
        const float rx = cl30_v2_load_param<USE_CONST>(params, OFF_RPOST + i * 4 + 1);
        const float ry = cl30_v2_load_param<USE_CONST>(params, OFF_RPOST + i * 4 + 2);
        const float rz = cl30_v2_load_param<USE_CONST>(params, OFF_RPOST + i * 4 + 3);
        cl30_v2_cu_sandwich_rational(
            rs, rx, ry, rz,
            ms[i], mx[i], my[i], mz[i],
            &out[i * 4 + 0], &out[i * 4 + 1], &out[i * 4 + 2], &out[i * 4 + 3]);
    }
}

static inline int cl30_v2_pick_threads(int B) {
    if (B < 32) return 32;
    if (B < 128) return (B + 31) & ~31;
    return 128;
}

extern "C" {

int cl30_v2_cuda_params_bytes(void) {
    return CL30_V2_PARAMS_BYTES;
}

int cl30_v2_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;
    return count;
}

int cl30_v2_cuda_copy_default_weights_to_host(float *h_out) {
    cudaError_t err = cudaMemcpyFromSymbol(
        h_out, CL30_V2_CUDA_DEFAULT_PARAMS, static_cast<size_t>(CL30_V2_PARAMS_BYTES));
    return static_cast<int>(err);
}

int cl30_v2_cuda_alloc_f32(size_t n_elems, float **d_ptr_out) {
    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(d_ptr_out), n_elems * sizeof(float));
    return static_cast<int>(err);
}

int cl30_v2_cuda_free(void *d_ptr) {
    if (d_ptr == nullptr) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaFree(d_ptr));
}

int cl30_v2_cuda_memcpy_h2d(float *d_dst, const float *h_src, size_t n_elems) {
    return static_cast<int>(cudaMemcpy(d_dst, h_src, n_elems * sizeof(float), cudaMemcpyHostToDevice));
}

int cl30_v2_cuda_memcpy_d2h(float *h_dst, const float *d_src, size_t n_elems) {
    return static_cast<int>(cudaMemcpy(h_dst, d_src, n_elems * sizeof(float), cudaMemcpyDeviceToHost));
}

int cl30_v2_cuda_launch(
    int B, int K,
    const float *d_in,
    float *d_out,
    const float *d_params,
    int sync)
{
    if (B <= 0 || K < 0) return static_cast<int>(cudaErrorInvalidValue);
    const int threads = cl30_v2_pick_threads(B);
    const int blocks = (B + threads - 1) / threads;
    if (d_params == nullptr) {
        cl30_v2_fused_sm90_kernel<true><<<blocks, threads>>>(B, K, d_in, d_out, nullptr);
    } else {
        cl30_v2_fused_sm90_kernel<false><<<blocks, threads>>>(B, K, d_in, d_out, d_params);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    if (sync) {
        err = cudaDeviceSynchronize();
    }
    return static_cast<int>(err);
}

int cl30_v2_cuda_e2e(
    int B, int K,
    const float *h_in,
    float *h_out,
    float *d_in,
    float *d_out,
    const float *d_params)
{
    if (B <= 0 || K < 0) return static_cast<int>(cudaErrorInvalidValue);
    const size_t nbytes = static_cast<size_t>(B) * (CL30_V2_S * 4) * sizeof(float);
    cudaError_t err = cudaMemcpy(d_in, h_in, nbytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return static_cast<int>(err);

    int lrc = cl30_v2_cuda_launch(B, K, d_in, d_out, d_params, 0);
    if (lrc != 0) return lrc;

    err = cudaMemcpy(h_out, d_out, nbytes, cudaMemcpyDeviceToHost);
    return static_cast<int>(err);
}

int cl30_v2_cuda_launch_timed_ms(
    int B, int K,
    const float *d_in,
    float *d_out,
    const float *d_params,
    int warmup,
    int iters,
    float *times_ms_out)
{
    if (B <= 0 || K < 0 || iters <= 0 || times_ms_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (int w = 0; w < warmup; ++w) {
        int lrc = cl30_v2_cuda_launch(B, K, d_in, d_out, d_params, 0);
        if (lrc != 0) return lrc;
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    err = cudaEventCreate(&ev0);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaEventCreate(&ev1);
    if (err != cudaSuccess) {
        cudaEventDestroy(ev0);
        return static_cast<int>(err);
    }

    for (int i = 0; i < iters; ++i) {
        err = cudaEventRecord(ev0, 0);
        if (err != cudaSuccess) break;
        int lrc = cl30_v2_cuda_launch(B, K, d_in, d_out, d_params, 0);
        if (lrc != 0) {
            err = static_cast<cudaError_t>(lrc);
            break;
        }
        err = cudaEventRecord(ev1, 0);
        if (err != cudaSuccess) break;
        err = cudaEventSynchronize(ev1);
        if (err != cudaSuccess) break;
        err = cudaEventElapsedTime(&times_ms_out[i], ev0, ev1);
        if (err != cudaSuccess) break;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<int>(err);
}

}  // extern "C"
