/*
 * mhd_cl30_cuda_sm90.cu — Fused Hopper sm_90 Cooperative CUDA Kernel for 3D Helical MHD
 *
 * Compile (H100 sm_90, IEEE exact fp32 default):
 *   nvcc -O3 -std=c++17 -arch=sm_90 --prec-div=true --prec-sqrt=true \
 *        -Xcompiler -fPIC,-Wall,-Wextra -shared mhd_cl30_cuda_sm90.cu -o libmhd_cl30_sm90.so
 */

#include "mhd_weights_v2.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace cg = cooperative_groups;

__device__ __constant__ float MHD_CU_WEIGHTS_512B[MHD_512B_FLOATS] = {
        5.00000000e-01f, 5.00000000e-01f, 2.50000000e-01f, 1.00000001e-01f, 1.19999997e-01f, 7.99999982e-02f,
        5.00000007e-02f, 1.99999996e-02f, 3.99999991e-02f, 2.99999993e-02f, 1.99999996e-02f, 5.00000007e-02f,
        5.00000007e-02f, 3.99999991e-02f, 5.99999987e-02f, 2.99999993e-02f, 2.59056896e-01f, -3.10634933e-02f,
        5.55282347e-02f, 6.04338665e-03f, 2.85997421e-01f, -4.80590155e-03f, -1.67861860e-02f, 1.00475049e-03f,
        2.82848001e-01f, 1.99826688e-01f, -1.71389282e-02f, -1.95983946e-02f, -3.73782683e-03f, 1.74928024e-01f,
        4.29220758e-02f, 3.67219094e-03f, 1.28751146e-02f, 2.17774525e-01f, 1.50000006e-01f, 1.00000001e-01f,
        5.00000007e-02f, 7.99999982e-02f, 3.99999991e-02f, 2.99999993e-02f, 9.99999978e-03f, 2.50000000e-01f,
        1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f, 1.00000000e+00f, 0.00000000e+00f,
        9.99999978e-03f, 3.00000012e-01f, 1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f,
        1.00000000e+00f, 0.00000000e+00f, 9.99999978e-03f, 3.49999994e-01f, 1.19999997e-01f, 3.99999991e-02f,
        3.00000012e-01f, 1.00000001e-01f, 1.00000000e+00f, 0.00000000e+00f, 9.99999978e-03f, 4.00000006e-01f,
        1.19999997e-01f, 3.99999991e-02f, 3.00000012e-01f, 1.00000001e-01f, 1.00000000e+00f, 0.00000000e+00f,
        -1.49879873e-01f, 5.50731272e-02f, 6.33164272e-02f, 4.43122983e-02f, -5.33418320e-02f, 8.13307539e-02f,
        7.70239457e-02f, 3.72497141e-02f, 7.78427050e-02f, -2.18417924e-02f, -3.51287425e-02f, -3.89912017e-02f,
        -1.31193340e-01f, -7.37611726e-02f, 9.79141816e-02f, -4.78054211e-03f, 2.39999995e-01f, 6.99999988e-01f,
        1.80000007e-01f, 5.00000000e-01f, 1.68832541e-01f, 1.72133788e-01f, 1.70877203e-01f, 5.20166345e-02f,
        1.17465362e-01f, 2.04537809e-01f, 1.21451057e-01f, 1.62930220e-01f, 1.86214730e-01f, 1.21115439e-01f,
        1.37415096e-01f, 1.20410293e-01f, 2.37966888e-02f, -1.02494240e-01f, 8.67312402e-02f, -1.48248315e-01f,
        -6.23923093e-02f, 9.97754037e-02f, 7.99555779e-02f, -1.27686456e-01f, 8.26981887e-02f, 2.73221992e-02f,
        3.95962447e-02f, -9.39605460e-02f, 1.23608306e-01f, -1.74947470e-01f, 1.91266008e-03f, -4.34007943e-02f,
        -9.92695913e-02f, -1.34874880e-01f, -4.47583012e-02f, 7.17856735e-02f, -1.56942040e-01f, -2.05323119e-02f,
        -1.18088821e-04f, 5.88234439e-02f
};

__device__ __constant__ float MHD_CU_WEIGHTS_4K[MHD_4K_FLOATS] = {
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
        6.22049347e-02f, -3.54242027e-02f, -2.17436254e-03f, 2.88441516e-02f, -9.75245424e-03f, 2.95267571e-02f,
        -9.66988504e-03f, 1.85688943e-01f, -1.74304098e-02f, 1.75580621e-01f, 1.96407400e-02f, -9.90898907e-02f,
        -2.44107377e-02f, 2.88665742e-02f, 4.19817828e-02f, 5.29299565e-02f, 1.06464550e-01f, -1.46126628e-01f,
        -2.92262826e-02f, -2.19313890e-01f, 1.15660235e-01f, -1.01454109e-01f, -1.13651402e-01f, 1.19819701e-01f,
        -9.62158516e-02f, -2.14483544e-01f, 9.94304754e-03f, -7.71200331e-03f, 1.72769232e-03f, 1.45741746e-01f,
        2.48564810e-01f, 2.15046108e-04f, -1.05649114e-01f, -7.03374892e-02f, -2.61372030e-01f, 7.12790117e-02f,
        1.77794755e-01f, 8.82546827e-02f, -1.54711023e-01f, -1.47542283e-01f, -2.10641876e-01f, 5.49165681e-02f,
        -5.55656515e-02f, 2.55623274e-02f, 8.14318061e-02f, 4.56247516e-02f, -2.38542594e-02f, -2.93702632e-02f,
        -2.13073138e-02f, 9.51095670e-02f, 9.05467197e-02f, -4.87403050e-02f, 4.58292849e-02f, 2.24035889e-01f,
        -1.01747110e-01f, 1.02400802e-01f, -1.57827303e-01f, -6.73519149e-02f, -7.14357495e-02f, 6.75009415e-02f,
        -1.33234352e-01f, 1.43850684e-01f, -2.30104193e-01f, -7.24691572e-03f, -6.58224151e-02f, 2.80341376e-02f,
        1.64328501e-01f, 9.10652243e-03f, -1.24318928e-01f, -8.65058377e-02f, -2.25491107e-01f, 1.44497693e-01f,
        1.13798983e-01f, -1.06680304e-01f, 3.60109024e-02f, 5.40956222e-02f, 3.30091417e-02f, -1.40435740e-01f,
        -1.22251056e-01f, 4.46189046e-02f, -1.71077028e-01f, 3.01952541e-01f, -2.11333297e-02f, 7.90771246e-02f,
        -2.42524184e-02f, 4.88672815e-02f, -1.51449423e-02f, 6.40922636e-02f, -6.98933899e-02f, -1.47977108e-02f,
        9.44695144e-04f, -9.40692797e-02f, 7.03981370e-02f, 2.60937326e-02f, 6.85138181e-02f, -2.99763214e-02f,
        -1.61055312e-01f, 8.24465156e-02f, -3.89908925e-02f, -2.11473972e-01f, 9.83525217e-02f, -2.00534612e-02f,
        8.24127719e-02f, -9.15882885e-02f, 6.14924803e-02f, -1.01206876e-01f, 8.89574140e-02f, 7.31083751e-02f,
        -5.92584759e-02f, 2.09795594e-01f, -7.56855235e-02f, -2.87784696e-01f, 1.82370827e-01f, -1.90188251e-02f,
        -1.93928052e-02f, -8.95895436e-03f, 7.11671859e-02f, 2.01946929e-01f, -4.57434990e-02f, 5.26051782e-03f,
        -3.32008675e-02f, 4.30402197e-02f, -8.98193941e-02f, 1.05491549e-01f, -2.02752054e-01f, -3.93226556e-02f,
        1.64284572e-01f, 1.14639126e-01f, 3.85557738e-04f, 5.46137765e-02f, 5.63646741e-02f, -1.59622729e-01f,
        -4.07895930e-02f, 1.90482840e-01f, -1.30231902e-01f, -1.95045978e-01f, 7.81939030e-02f, 1.43273607e-01f,
        -4.18121926e-02f, 1.26527157e-02f, 6.82860836e-02f, -7.96615630e-02f, 1.73203319e-01f, 1.33329347e-01f,
        4.93212193e-02f, 6.34130463e-02f, -3.44846286e-02f, 5.12294210e-02f, 1.32468283e-01f, -1.06308527e-01f,
        2.77457511e-05f, 4.73464504e-02f, -3.71057205e-02f, 8.85115750e-03f, 5.70666529e-02f, -7.06497133e-02f,
        -1.75812259e-01f, -9.10971016e-02f, -1.75400451e-02f, 3.13433819e-02f, -6.09931862e-03f, -1.56225339e-01f,
        6.77212328e-02f, -4.46429849e-02f, 1.05188929e-01f, -5.85915446e-02f, 1.79582182e-02f, -4.76604290e-02f,
        9.86907631e-02f, 4.12761942e-02f, 8.18820000e-02f, -1.06968105e-01f, 3.19089703e-02f, 4.08806913e-02f,
        -1.12230822e-01f, 1.02531649e-01f, -4.75755483e-02f, 1.26580924e-01f, 9.38752890e-02f, -5.61795905e-02f,
        -2.13351458e-01f, 5.69889508e-02f, -1.25877932e-01f, -1.20169379e-01f, -1.17528535e-01f, 1.98643133e-01f,
        1.20083213e-01f, -1.69774130e-01f, 3.79875228e-02f, -8.16878974e-02f, -1.51720382e-02f, -1.61231503e-01f,
        -1.97658017e-02f, 7.33489022e-02f, 1.17830299e-01f, 1.50147513e-01f, 1.43900290e-01f, -5.17438091e-02f,
        3.08472991e-01f, -3.77798104e-03f, 3.30164912e-03f, -6.91495836e-02f, -2.60000408e-01f, 1.07733114e-02f,
        -2.69583821e-01f, 2.29325816e-01f, -6.16294146e-02f, -7.90575072e-02f, 6.00302219e-02f, -5.23349307e-02f,
        1.19880617e-01f, -3.40160839e-02f, -6.28620535e-02f, 1.42817169e-01f, 1.40910313e-01f, -1.29309058e-01f,
        1.03550032e-01f, -2.03520417e-01f, -8.16129670e-02f, -7.59053454e-02f, 1.13387279e-01f, -1.32904738e-01f,
        1.48637772e-01f, 8.09146166e-02f, 2.12832555e-01f, 7.38169104e-02f, -1.42478002e-02f, -1.34612128e-01f,
        -1.32505417e-01f, 1.15474612e-01f, -8.32865834e-02f, 8.10487643e-02f, -2.42768228e-02f, -2.14410022e-01f,
        -1.51776150e-02f, -1.05944257e-02f, -3.93170230e-02f, -1.64264902e-01f, -1.02316789e-01f, 1.76157318e-02f,
        1.87733963e-01f, -6.36900514e-02f, 9.83798429e-02f, 8.58702511e-03f, -8.95044506e-02f, -1.39359221e-01f,
        5.28353117e-02f, 1.54877342e-02f, -7.03149363e-02f, 3.58039923e-02f, 2.39486337e-01f, 3.60687710e-02f,
        -7.58514330e-02f, 3.82306755e-01f, 1.50839254e-01f, -1.32490933e-01f, 2.39141434e-02f, -1.55289128e-01f,
        4.24511246e-02f, -1.39304817e-01f, 7.51873106e-02f, 9.15298611e-02f, 8.83570239e-02f, 1.37907773e-01f,
        4.34882864e-02f, -2.11590245e-01f, -1.37889802e-01f, -2.14204490e-02f, -2.35150024e-01f, 1.00370564e-01f,
        -1.13639653e-01f, -7.40172192e-02f, 3.05852443e-02f, 1.68453038e-01f, -1.17883440e-02f, -4.32733893e-02f,
        1.77793756e-01f, 3.08094337e-03f, 4.95920256e-02f, -7.02001825e-02f, -4.63377237e-02f, -6.05245195e-02f,
        8.18769932e-02f, -1.80619881e-02f, -1.03835300e-01f, -1.29324868e-01f, -1.95711002e-01f, 9.25155059e-02f,
        -1.08051561e-02f, -1.20636098e-01f, 1.24488780e-02f, -1.63718268e-01f, 2.00492404e-02f, 8.16834217e-04f,
        -1.85848638e-01f, -7.37540945e-02f, -1.72539160e-01f, -5.02329553e-03f, 1.73380766e-02f, -1.79915950e-01f,
        -1.17752425e-01f, -1.36060253e-01f, 2.93744020e-02f, 1.12114642e-02f, -1.23784307e-03f, 1.97332799e-02f,
        -2.45619431e-01f, -5.54121584e-02f, -1.15540512e-01f, -7.56869763e-02f, -1.40689448e-01f, 1.36921838e-01f,
        -2.71692097e-01f, -5.20155653e-02f, -2.48278007e-01f, 7.57290646e-02f, 8.69977623e-02f, -8.17253590e-02f,
        -4.11082641e-04f, 1.38135836e-01f, -4.03907299e-02f, 1.69649392e-01f, 6.79419860e-02f, 6.28713220e-02f,
        9.25381631e-02f, -1.95801370e-02f, -6.44470900e-02f, -1.51467934e-01f, -1.04961107e-02f, 1.34024575e-01f,
        3.13201509e-02f, 1.37497216e-01f, 8.33400115e-02f, -1.56841189e-01f, 1.45906851e-01f, -1.07063711e-01f,
        3.19777243e-02f, -3.58561277e-02f, 1.13184117e-02f, -2.02188753e-02f, -5.66952080e-02f, -2.57101476e-01f,
        -1.32360294e-01f, 1.29324663e-02f, -1.49482936e-01f, -9.15133506e-02f, 1.45077519e-02f, -1.43931434e-01f,
        -1.29229650e-01f, 7.15279505e-02f, 1.12263635e-01f, 1.01844646e-01f, -1.92383990e-01f, 1.25994503e-01f,
        1.78884566e-02f, -1.69378027e-01f, 2.15573654e-01f, -1.90636650e-01f, -1.61580238e-02f, 1.20461220e-02f,
        -1.55806720e-01f, -1.16297618e-01f, 1.19309612e-02f, -1.39683604e-01f, -5.58297709e-02f, 3.06428261e-02f,
        4.52436544e-02f, 3.75322178e-02f, -6.89515993e-02f, -5.95568232e-02f, 2.10238136e-02f, -6.98804706e-02f,
        -2.44791880e-01f, -4.38185036e-02f, -1.89460620e-01f, -5.92826400e-03f, -1.82568595e-01f, -1.34065151e-01f,
        -1.58941045e-01f, 1.37525126e-01f, -2.75060236e-02f, 9.60531831e-02f, 9.05312300e-02f, 1.99335113e-01f,
        -8.71828347e-02f, -2.17686296e-01f, 3.18690464e-02f, -8.80895369e-03f, 1.90058798e-01f, 3.25694978e-02f,
        1.03071883e-01f, 6.59356490e-02f, 1.15035199e-01f, -6.12411946e-02f, -5.92857637e-02f, -7.80007616e-02f,
        3.45113248e-01f, -6.06748648e-02f, -8.78713802e-02f, 9.83453393e-02f, -5.28475977e-02f, -1.03160404e-01f,
        4.93855625e-02f, -5.43350726e-02f, 2.68957857e-02f, 6.46229312e-02f, 2.04864308e-01f, -5.13037220e-02f,
        -1.88317433e-01f, -8.39010254e-02f, 1.07273661e-01f, -1.63946170e-02f, -6.10778220e-02f, 1.99538432e-02f,
        -4.23433706e-02f, -4.32322696e-02f, -4.51337621e-02f, -6.76032826e-02f, -6.01878762e-02f, 3.70833799e-02f,
        -1.08370744e-02f, -2.48178348e-01f, 7.01416507e-02f, 1.28056437e-01f, 1.36900082e-01f, -1.35637969e-01f,
        3.52609344e-02f, -8.61643478e-02f, 9.54060033e-02f, -2.99450960e-02f, 1.33106008e-01f, -6.06037900e-02f,
        -2.24369273e-01f, -3.38589288e-02f, -2.03859106e-01f, 5.79204187e-02f, -3.85307074e-01f, 5.54150790e-02f,
        6.42049983e-02f, -1.85396507e-01f, -1.34036273e-01f, 1.18909284e-01f, 2.83769872e-02f, -9.14461464e-02f,
        5.97200692e-02f, -1.31105736e-01f, 1.82124764e-01f, 1.25610173e-01f, -1.44224375e-01f, -8.58360380e-02f,
        -7.71797448e-02f, 2.34199762e-02f, 1.61012188e-01f, -1.66616723e-01f, 8.89223963e-02f, -1.44965984e-02f,
        2.28241667e-01f, -2.31480896e-02f, 1.21427961e-01f, 9.81110632e-02f, 4.27001975e-02f, 1.02274574e-01f,
        6.93590790e-02f, 2.35315487e-02f, 9.65364929e-03f, -9.09787938e-02f, -2.72118628e-01f, 4.31360416e-02f,
        -9.50714126e-02f, -6.37839809e-02f, -6.38074875e-02f, -9.43371281e-02f, -2.92423833e-02f, -2.42290460e-02f,
        7.16906339e-02f, 3.32856290e-02f, -1.43258199e-01f, 6.59753755e-03f, 4.09652712e-03f, 1.22391872e-01f,
        -8.48486926e-03f, 1.29794121e-01f, 8.05281401e-02f, 1.04529589e-01f, -3.41518193e-01f, 2.72278965e-01f,
        6.26255572e-02f, 6.11487702e-02f, 2.20916364e-02f, 1.62161842e-01f, 8.86489302e-02f, -9.59297121e-02f,
        6.21951260e-02f, 1.18364409e-01f, 1.95463613e-01f, 7.89162144e-02f, -2.63803378e-02f, 1.16869524e-01f,
        1.72285944e-01f, -1.06707096e-01f, -8.82815197e-02f, -1.63717978e-02f, 1.38000518e-01f, -1.46205410e-01f,
        -1.65259585e-01f, 1.72777742e-01f, -3.97748724e-02f, 1.98498607e-01f, -3.59081589e-02f, 3.68628092e-03f,
        -7.24746883e-02f, -1.12159830e-03f, -1.67116597e-01f, -2.62368619e-01f, -1.72553927e-01f, -1.25289783e-01f,
        -3.69753167e-02f, -4.18500341e-02f, 1.73324775e-02f, -9.38206017e-02f, 5.40940464e-03f, -6.50550127e-02f,
        -5.85608929e-02f, -3.87154962e-03f, 2.14031354e-01f, 1.13746300e-01f, 1.75795734e-01f, 8.10883865e-02f,
        4.32937443e-02f, 7.08749443e-02f, -7.14267418e-02f, -6.87448457e-02f, -1.67682722e-01f, 1.78964529e-02f,
        6.74788654e-03f, 1.42254114e-01f, -1.06138401e-02f, -2.15935707e-01f, -1.38155058e-01f, 2.10798204e-01f,
        -1.35079697e-01f, -1.94325147e-03f, 2.39315387e-02f, 9.58093032e-02f, 5.24781421e-02f, -1.11002564e-01f,
        4.07758318e-02f, 1.54421151e-01f, -1.66048273e-01f, -1.40683472e-01f, -3.38051587e-01f, 1.09138936e-01f,
        1.97049603e-02f, -1.05555117e-01f, 1.80232637e-02f, -2.43976370e-01f, 1.34506449e-01f, -6.66258410e-02f,
        -5.19827232e-02f, 2.44224966e-01f, 7.27672055e-02f, 2.80025024e-02f, 6.83183596e-02f, 4.13617082e-02f,
        9.31223482e-03f, 3.45881850e-01f, -1.26978448e-02f, 3.39859605e-01f, -1.93744779e-01f, -5.52905351e-02f,
        -5.03582014e-05f, -1.61580108e-02f, -4.05407064e-02f, -1.56920776e-01f, -1.18272554e-03f, 2.72147059e-01f,
        1.04900695e-01f, -7.53830299e-02f, 1.64954543e-01f, -2.75496185e-01f, -1.24347182e-02f, -7.85694942e-02f,
        7.96182677e-02f, -3.39160822e-02f, -6.55392110e-02f, 1.02971718e-02f, -2.25485072e-01f, -7.18292817e-02f,
        1.33407310e-01f, 3.30402493e-01f, -1.67615116e-01f, -1.30532622e-01f, 9.02255327e-02f, -1.10709243e-01f,
        8.75043273e-02f, -6.18000180e-02f, -4.27088402e-02f, 1.79836586e-01f, 6.08306900e-02f, 1.95558846e-01f,
        2.34294698e-01f, 4.53741066e-02f, 4.42311168e-03f, 2.48633161e-01f, -2.07260072e-01f, -5.99367246e-02f,
        5.33304699e-02f, -3.85117158e-02f, -2.29468867e-01f, -4.89357486e-02f, 8.28912761e-03f, 4.46700081e-02f,
        1.90820858e-01f, 1.03173539e-01f, -1.83549896e-01f, 1.81266949e-01f, -1.36062399e-01f, 1.03204558e-02f,
        1.63052827e-01f, -1.02652274e-01f, 1.29978508e-02f, -5.76108275e-03f, 1.04017444e-01f, -8.98035094e-02f,
        6.97996989e-02f, 3.85170840e-02f, -1.28908530e-01f, 8.26039165e-02f, 2.16380004e-02f, 6.91216215e-02f,
        2.77752019e-02f, -5.79369776e-02f, 4.26048599e-02f, -2.18770579e-01f, 1.17186494e-01f, -3.20831835e-01f,
        7.04864711e-02f, -6.30054697e-02f, -2.63997257e-01f, 7.62121528e-02f, -2.04543442e-01f, -1.42814919e-01f,
        -2.32206002e-01f, -2.12897733e-02f, 5.70662552e-03f, 1.38582394e-01f, 5.08417748e-03f, 9.94252563e-02f,
        -5.81091829e-02f, 6.61191344e-02f, -8.59047994e-02f, -3.24141681e-02f, 2.96882153e-01f, -6.43175468e-02f,
        -3.05501204e-02f, -1.50748342e-01f, 1.00483466e-02f, 1.11346506e-01f, 1.39362589e-01f, 7.31880665e-02f,
        -6.10240474e-02f, -3.89905093e-04f, -1.12944767e-01f, -3.09071481e-01f, -1.98614553e-01f, -3.12513597e-02f,
        3.24217230e-02f, 8.25186893e-02f, -8.54475349e-02f, 3.94223556e-02f, -9.96427014e-02f, 5.41397966e-02f,
        -1.06213570e-01f, 3.12917009e-02f, 2.29331046e-01f, -8.79024900e-03f, -4.11029384e-02f, 1.22236200e-01f,
        -2.09520161e-01f, -1.00725973e-02f, -1.41207904e-01f, 7.55309239e-02f, -4.33646701e-02f, 9.71878022e-02f,
        -7.33189434e-02f, -8.50621760e-02f, -1.06389493e-01f, -2.61007641e-02f, -1.13370597e-01f, -1.99635133e-01f,
        3.46455127e-02f, 3.30449566e-02f, -5.96072972e-02f, -1.10769302e-01f, 7.79877556e-03f, -1.46874622e-01f,
        -7.27057979e-02f, -8.24028254e-02f, -9.89483520e-02f, 1.11353241e-01f, -3.00901473e-01f, -1.33290872e-01f,
        1.34366587e-01f, -2.28227526e-01f, -3.30960639e-02f, 1.92967340e-01f, 1.57549009e-01f, 1.68868244e-01f,
        3.32907289e-02f, -4.52233590e-02f, -2.78162584e-02f, -5.50627857e-02f, 1.61322922e-01f, 7.54954070e-02f,
        -8.82288441e-02f, 3.41864884e-01f, 2.25587144e-01f, -4.14280333e-02f, 1.17976125e-02f, 5.03962003e-02f,
        -1.48855090e-01f, 6.48050159e-02f, -7.37869320e-03f, -6.36902824e-02f, 1.75571799e-01f, -1.41684830e-01f,
        8.16658512e-03f, -1.00306846e-01f, -1.14377484e-01f, -9.81547609e-02f, -1.33808538e-01f, -5.70681430e-02f,
        -6.30464312e-03f, 1.15470894e-01f, -1.16547942e-01f, 4.67769094e-02f, 3.59458663e-02f, -8.95105451e-02f,
        -2.04767771e-02f, -1.63799822e-01f, -1.28572509e-01f, 2.28726324e-02f, 5.86124212e-02f, -1.71767950e-01f,
        1.74373001e-01f, -1.59912199e-01f, 1.36446301e-02f, -3.83106098e-02f, 7.13124573e-02f, 5.08742556e-02f,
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
};

__device__ __forceinline__ int mhd_cu_wrap(int i, int N) {
    if (i < 0) return i + N;
    if (i >= N) return i - N;
    return i;
}

__device__ __forceinline__ size_t mhd_cu_idx(int ix, int iy, int iz, int Ny, int Nz) {
    return (static_cast<size_t>(ix) * static_cast<size_t>(Ny) + static_cast<size_t>(iy)) *
           static_cast<size_t>(Nz) + static_cast<size_t>(iz);
}

__device__ __forceinline__ void mhd_cu_varc_overflow_fallback(
    float h, float ox, float oy, float oz,
    float mx, float my, float mz,
    float *omx, float *omy, float *omz)
{
    double mmax = fmax(fabs(static_cast<double>(ox)),
                       fmax(fabs(static_cast<double>(oy)), fabs(static_cast<double>(oz))));
    if (mmax == 0.0) {
        *omx = mx; *omy = my; *omz = mz;
        return;
    }
    double inv_m = 1.0 / mmax;
    double ux = static_cast<double>(ox) * inv_m;
    double uy = static_cast<double>(oy) * inv_m;
    double uz = static_cast<double>(oz) * inv_m;
    double hm = static_cast<double>(h) * mmax;
    if (fabs(hm) > 1e18) {
        double un2 = ux * ux + uy * uy + uz * uz;
        double s = 2.0 * (ux * mx + uy * my + uz * mz) / un2;
        *omx = static_cast<float>(s * ux - mx);
        *omy = static_cast<float>(s * uy - my);
        *omz = static_cast<float>(s * uz - mz);
    } else {
        double vx = hm * ux, vy = hm * uy, vz = hm * uz;
        double s = 2.0 / (1.0 + vx * vx + vy * vy + vz * vz);
        double px = mx + (vy * mz - vz * my);
        double py = my + (vz * mx - vx * mz);
        double pz = mz + (vx * my - vy * mx);
        *omx = static_cast<float>(mx + s * (vy * pz - vz * py));
        *omy = static_cast<float>(my + s * (vz * px - vx * pz));
        *omz = static_cast<float>(mz + s * (vx * py - vy * px));
    }
}

__device__ __forceinline__ void mhd_cu_cayley_rodrigues_varC(
    float h, float ox, float oy, float oz,
    float mx, float my, float mz,
    float *omx, float *omy, float *omz,
    int fast_math)
{
    const float abs_h = fabsf(h);
    const float ovf = 1e18f / ((abs_h > 1.0f) ? abs_h : 1.0f);
    const float mmax = fmaxf(fabsf(ox), fmaxf(fabsf(oy), fabsf(oz)));
    if (mmax >= ovf) {
        mhd_cu_varc_overflow_fallback(h, ox, oy, oz, mx, my, mz, omx, omy, omz);
        return;
    }
    const float n2 = fmaf(oz, oz, fmaf(oy, oy, ox * ox));
    const float d = fmaf(h * h, n2, 1.0f);
    float sh;
    if (fast_math) {
        float y = __frcp_rn(d);
        y = y * fmaf(-d, y, 2.0f);
        sh = (2.0f * h) * y;
    } else {
        sh = (2.0f * h) / d;
    }
    const float tx = fmaf(oy, mz, -oz * my);
    const float ty = fmaf(oz, mx, -ox * mz);
    const float tz = fmaf(ox, my, -oy * mx);
    const float px = fmaf(h, tx, mx);
    const float py = fmaf(h, ty, my);
    const float pz = fmaf(h, tz, mz);
    const float qx = sh * ox, qy = sh * oy, qz = sh * oz;
    *omx = fmaf(qy, pz, fmaf(-qz, py, mx));
    *omy = fmaf(qz, px, fmaf(-qx, pz, my));
    *omz = fmaf(qx, py, fmaf(-qy, px, mz));
}

__device__ __forceinline__ float mhd_cu_pade_pos(const float *w, int off, float u) {
    const float x = (u - w[off + 7]) * w[off + 6];
    const float p = fmaf(fmaf(w[off + 3], x, w[off + 2]), x, w[off + 1]);
    const float q = fmaf(w[off + 5], x, w[off + 4]) * x;
    return w[off + 0] + (p * p) / (1.0f + q * q);
}

__device__ __forceinline__ void mhd_cu_point_512b(
    const float f[MHD_FEAT_FLAT_FLOATS], float out[24], const float *w, int fast_math)
{
    const float *s = f;
    const float *v = f + 19;
    const float *b = f + 43;
    const float *p = f + 55;
    const float *ep = w;
    const float *st = w + 16;
    const float *ph = w + 88;
    const float *pr = w + 104;

    const float sc_nu  = mhd_cu_pade_pos(w, 40, s[0] + s[3]);
    const float sc_eta = mhd_cu_pade_pos(w, 48, s[1] + s[8]);
    const float sc_E   = mhd_cu_pade_pos(w, 56, s[16] + s[2]);
    const float sc_Psi = mhd_cu_pade_pos(w, 64, s[6] + s[3]);

    float psi[3], emf[3];
    const float alpha_emf = ep[4] * p[1] + ep[8] * p[3] + ep[11] * s[2] * p[0];
    const float gamma_emf = ep[6] * p[2] + ep[9] * p[0];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        psi[d] = sc_Psi * (ep[1] * b[6 + d] + ep[2] * b[9 + d] + ep[3] * p[0] * v[21 + d]
                         + ep[12] * b[d] + ep[13] * b[3 + d] + ep[14] * v[15 + d] + ep[15] * v[18 + d]);
        emf[d] = sc_E * (ep[0] * v[21 + d] + alpha_emf * b[d] - ep[5] * v[d]
                       + gamma_emf * b[3 + d] + ep[7] * v[18 + d] + ep[10] * v[15 + d]);
    }
    const float hx = b[0] + ph[4] * b[3], hy = b[1] + ph[5] * b[4], hz = b[2] + ph[6] * b[5];
    const float ox = ph[1] * hx + ph[0] * (psi[1] * hz - psi[2] * hy);
    const float oy = ph[1] * hy + ph[0] * (psi[2] * hx - psi[0] * hz);
    const float oz = ph[1] * hz + ph[0] * (psi[0] * hy - psi[1] * hx);
    float psi_r[3], emf_r[3];
    mhd_cu_cayley_rodrigues_varC(ph[2], ox, oy, oz, psi[0], psi[1], psi[2], &psi_r[0], &psi_r[1], &psi_r[2], fast_math);
    mhd_cu_cayley_rodrigues_varC(ph[2], ox, oy, oz, emf[0], emf[1], emf[2], &emf_r[0], &emf_r[1], &emf_r[2], fast_math);

    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        out[d]     = psi_r[d] + pr[d] * b[d] + pr[6 + d] * b[3 + d];
        out[3 + d] = emf_r[d] + pr[3 + d] * v[d] + pr[9 + d] * v[3 + d];
    }
    const float mod_u = sc_nu  * (1.0f + st[18] * s[0] + st[19] * s[6] + st[20] * s[3]);
    const float mod_b = sc_eta * (1.0f + st[21] * s[1] + st[22] * s[8] + st[23] * s[2]);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        out[6 + k]  = mod_u * (st[k]     + pr[12 + (k % 6)] * s[k % 4]);
        out[15 + k] = mod_b * (st[9 + k] + pr[18 + (k % 6)] * s[(k + 4) % 8]);
    }
}

__device__ __forceinline__ void mhd_cu_warp_reduce_add_f64(double val, double *dst) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if ((threadIdx.x & 31) == 0) atomicAdd(dst, val);
}

__device__ __forceinline__ void mhd_cu_atomic_max_f64_pos(double *addr, double val) {
    unsigned long long *addr_ull = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    while (val > __longlong_as_double(static_cast<long long>(old))) {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, static_cast<unsigned long long>(__double_as_longlong(val)));
        if (assumed == old) break;
    }
}

__device__ __forceinline__ void mhd_cu_sym3_mv(const float *m, size_t N3, size_t id,
                                               float vx, float vy, float vz,
                                               float *ox, float *oy, float *oz)
{
    const float xx = m[0 * N3 + id], xy = m[1 * N3 + id], xz = m[2 * N3 + id];
    const float yy = m[3 * N3 + id], yz = m[4 * N3 + id], zz = m[5 * N3 + id];
    *ox = xx * vx + xy * vy + xz * vz;
    *oy = xy * vx + yy * vy + yz * vz;
    *oz = xz * vx + yz * vy + zz * vz;
}

__device__ void mhd_cu_apply_A_skew_grid(
    const float * __restrict__ z_src,
    float * __restrict__ dst,
    const float * __restrict__ phaseA,
    int Nx, int Ny, int Nz, float h_grid,
    int tid, int stride)
{
    const size_t N3 = static_cast<size_t>(Nx) * Ny * Nz;
    const float *Psi = phaseA;
    const float *Emf = phaseA + 3 * N3;
    const float *r_src = z_src + 6 * N3;
    const float inv2h = 0.5f / h_grid;

    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);

        const float wx = (z_src[2*N3+iyp] - z_src[2*N3+iym] - (z_src[1*N3+izp] - z_src[1*N3+izm])) * inv2h;
        const float wy = (z_src[0*N3+izp] - z_src[0*N3+izm] - (z_src[2*N3+ixp] - z_src[2*N3+ixm])) * inv2h;
        const float wz = (z_src[1*N3+ixp] - z_src[1*N3+ixm] - (z_src[0*N3+iyp] - z_src[0*N3+iym])) * inv2h;
        const float jx = (z_src[5*N3+iyp] - z_src[5*N3+iym] - (z_src[4*N3+izp] - z_src[4*N3+izm])) * inv2h;
        const float jy = (z_src[3*N3+izp] - z_src[3*N3+izm] - (z_src[5*N3+ixp] - z_src[5*N3+ixm])) * inv2h;
        const float jz = (z_src[4*N3+ixp] - z_src[4*N3+ixm] - (z_src[3*N3+iyp] - z_src[3*N3+iym])) * inv2h;
        dst[6 * N3 + id] = -(wx * Psi[0*N3+id] + wy * Psi[1*N3+id] + wz * Psi[2*N3+id] +
                             jx * Emf[0*N3+id] + jy * Emf[1*N3+id] + jz * Emf[2*N3+id]);

        const float rxm = r_src[ixm], rxp = r_src[ixp];
        const float rym = r_src[iym], ryp = r_src[iyp];
        const float rzm = r_src[izm], rzp = r_src[izp];
        dst[0*N3+id] = ((ryp*Psi[2*N3+iyp] - rym*Psi[2*N3+iym]) - (rzp*Psi[1*N3+izp] - rzm*Psi[1*N3+izm])) * inv2h;
        dst[1*N3+id] = ((rzp*Psi[0*N3+izp] - rzm*Psi[0*N3+izm]) - (rxp*Psi[2*N3+ixp] - rxm*Psi[2*N3+ixm])) * inv2h;
        dst[2*N3+id] = ((rxp*Psi[1*N3+ixp] - rxm*Psi[1*N3+ixm]) - (ryp*Psi[0*N3+iyp] - rym*Psi[0*N3+iym])) * inv2h;
        dst[3*N3+id] = ((ryp*Emf[2*N3+iyp] - rym*Emf[2*N3+iym]) - (rzp*Emf[1*N3+izp] - rzm*Emf[1*N3+izm])) * inv2h;
        dst[4*N3+id] = ((rzp*Emf[0*N3+izp] - rzm*Emf[0*N3+izm]) - (rxp*Emf[2*N3+ixp] - rxm*Emf[2*N3+ixm])) * inv2h;
        dst[5*N3+id] = ((rxp*Emf[1*N3+ixp] - rxm*Emf[1*N3+ixm]) - (ryp*Emf[0*N3+iyp] - rym*Emf[0*N3+iym])) * inv2h;
    }
}

__global__ __launch_bounds__(512, 2) void mhd_cl30_sm90_coop_kernel(
    MhdClosureConfig cfg,
    const float * __restrict__ d_z_in,
    float * __restrict__ d_z_out,
    float * __restrict__ d_v1_v2_scratch,
    float * __restrict__ d_phaseA_scratch,
    double * __restrict__ d_red6,
    const float * __restrict__ d_weights_v2)
{
    cg::grid_group grid = cg::this_grid();
    const int Nx = cfg.Nx, Ny = cfg.Ny, Nz = cfg.Nz;
    const size_t N3 = static_cast<size_t>(Nx) * Ny * Nz;
    const size_t N7 = 7 * N3;
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const double h = static_cast<double>(cfg.h_grid);
    const double dV = h * h * h;
    const double tau = static_cast<double>(cfg.dt);
    const float dc = cfg.delta_cut;
    const float hg = cfg.h_grid;
    const float inv_h2 = 1.0f / (hg * hg);
    const float inv2h = 0.5f / hg;

    if (tid < MHD_RED6_COUNT) d_red6[tid] = 0.0;

    const float *w_ptr = (d_weights_v2 != nullptr) ? d_weights_v2 : MHD_CU_WEIGHTS_512B;
    const float pm = cfg.nu / (cfg.eta + cfg.eps_eta);
    const float s_pm = pm / (1.0f + pm);

    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);

        const float w1d[3] = { 0.25f, 0.50f, 0.25f };
        float gu[3] = {0.0f, 0.0f, 0.0f}, gb[3] = {0.0f, 0.0f, 0.0f};
        for (int dx = -1; dx <= 1; ++dx) {
            const int jx = mhd_cu_wrap(ix + dx, Nx);
            const float wx_ = w1d[dx + 1];
            for (int dy = -1; dy <= 1; ++dy) {
                const int jy = mhd_cu_wrap(iy + dy, Ny);
                const float wxy = wx_ * w1d[dy + 1];
                for (int dz = -1; dz <= 1; ++dz) {
                    const int jz = mhd_cu_wrap(iz + dz, Nz);
                    const float wt = wxy * w1d[dz + 1];
                    const size_t jd = mhd_cu_idx(jx, jy, jz, Ny, Nz);
                    gu[0] += wt * d_z_in[0*N3+jd]; gu[1] += wt * d_z_in[1*N3+jd]; gu[2] += wt * d_z_in[2*N3+jd];
                    gb[0] += wt * d_z_in[3*N3+jd]; gb[1] += wt * d_z_in[4*N3+jd]; gb[2] += wt * d_z_in[5*N3+jd];
                }
            }
        }
        float lxx = 0.0f, lxy = 0.0f, lxz = 0.0f, lyy = 0.0f, lyz = 0.0f, lzz = 0.0f;
        float ex = 0.0f, ey = 0.0f, ez = 0.0f, q2 = 0.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            const int jx = mhd_cu_wrap(ix + dx, Nx);
            const float wx_ = w1d[dx + 1];
            for (int dy = -1; dy <= 1; ++dy) {
                const int jy = mhd_cu_wrap(iy + dy, Ny);
                const float wxy = wx_ * w1d[dy + 1];
                for (int dz = -1; dz <= 1; ++dz) {
                    const int jz = mhd_cu_wrap(iz + dz, Nz);
                    const float wt = wxy * w1d[dz + 1];
                    const size_t jd = mhd_cu_idx(jx, jy, jz, Ny, Nz);
                    const float du0 = d_z_in[0*N3+jd] - gu[0], du1 = d_z_in[1*N3+jd] - gu[1], du2 = d_z_in[2*N3+jd] - gu[2];
                    const float db0 = d_z_in[3*N3+jd] - gb[0], db1 = d_z_in[4*N3+jd] - gb[1], db2 = d_z_in[5*N3+jd] - gb[2];
                    lxx += wt * (du0 * du0 - db0 * db0); lxy += wt * (du0 * du1 - db0 * db1); lxz += wt * (du0 * du2 - db0 * db2);
                    lyy += wt * (du1 * du1 - db1 * db1); lyz += wt * (du1 * du2 - db1 * db2); lzz += wt * (du2 * du2 - db2 * db2);
                    ex  += wt * (du1 * db2 - du2 * db1); ey  += wt * (du2 * db0 - du0 * db2); ez  += wt * (du0 * db1 - du1 * db0);
                    q2  += wt * (du0 * du0 + du1 * du1 + du2 * du2 + db0 * db0 + db1 * db1 + db2 * db2);
                }
            }
        }
        const float tr3 = (lxx + lyy + lzz) * (1.0f / 3.0f);
        lxx -= tr3; lyy -= tr3; lzz -= tr3;

        const float wx = (d_z_in[2*N3+iyp] - d_z_in[2*N3+iym] - (d_z_in[1*N3+izp] - d_z_in[1*N3+izm])) * inv2h;
        const float wy = (d_z_in[0*N3+izp] - d_z_in[0*N3+izm] - (d_z_in[2*N3+ixp] - d_z_in[2*N3+ixm])) * inv2h;
        const float wz = (d_z_in[1*N3+ixp] - d_z_in[1*N3+ixm] - (d_z_in[0*N3+iyp] - d_z_in[0*N3+iym])) * inv2h;
        const float jx = (d_z_in[5*N3+iyp] - d_z_in[5*N3+iym] - (d_z_in[4*N3+izp] - d_z_in[4*N3+izm])) * inv2h;
        const float jy = (d_z_in[3*N3+izp] - d_z_in[3*N3+izm] - (d_z_in[5*N3+ixp] - d_z_in[5*N3+ixm])) * inv2h;
        const float jz = (d_z_in[4*N3+ixp] - d_z_in[4*N3+ixm] - (d_z_in[3*N3+iyp] - d_z_in[3*N3+iym])) * inv2h;

        const float ux = d_z_in[0*N3+id], uy = d_z_in[1*N3+id], uz = d_z_in[2*N3+id];
        const float bx = d_z_in[3*N3+id], by = d_z_in[4*N3+id], bz = d_z_in[5*N3+id];
        const float rv = d_z_in[6*N3+id];
        const float e_sgs = 0.5f * rv * rv;
        const float w2 = wx * wx + wy * wy + wz * wz;
        const float j2 = jx * jx + jy * jy + jz * jz;
        const float wd = sqrtf(w2 + j2 + q2 * inv_h2 + cfg.eps_delta * cfg.eps_delta);
        const float ud = sqrtf(e_sgs + dc * dc * wd * wd);
        const float inv_wd = 1.0f / wd, inv_ud = 1.0f / ud;
        const float inv_h2w2 = inv_h2 * inv_wd * inv_wd;
        const float pi_re = (dc * dc * wd) / (cfg.nu + cfg.eps_nu);
        const float pi_rm = (dc * dc * wd) / (cfg.eta + cfg.eps_eta);

        float feat[MHD_FEAT_FLAT_FLOATS];
        #pragma unroll
        for (int k = 0; k < MHD_FEAT_FLAT_FLOATS; ++k) feat[k] = 0.0f;
        feat[0] = pi_re / (1.0f + pi_re);
        feat[1] = pi_rm / (1.0f + pi_rm);
        feat[2] = s_pm;
        feat[3] = e_sgs * inv_ud * inv_ud;
        feat[4] = (bx*bx + by*by + bz*bz) * inv_ud * inv_ud;
        feat[5] = (ux*ux + uy*uy + uz*uz) * inv_ud * inv_ud;
        feat[7] = w2 * inv_wd * inv_wd;
        feat[8] = j2 * inv_wd * inv_wd;
        feat[16] = q2 * inv_h2w2;
        feat[18] = (ex * jx + ey * jy + ez * jz) * inv_h2w2 * inv_wd;
        feat[19] = jx * inv_wd; feat[20] = jy * inv_wd; feat[21] = jz * inv_wd;
        feat[22] = (jy*bz - jz*by) * inv_ud * inv_wd; feat[23] = (jz*bx - jx*bz) * inv_ud * inv_wd; feat[24] = (jx*by - jy*bx) * inv_ud * inv_wd;
        feat[25] = (wy*uz - wz*uy) * inv_ud * inv_wd; feat[26] = (wz*ux - wx*uz) * inv_ud * inv_wd; feat[27] = (wx*uy - wy*ux) * inv_ud * inv_wd;
        feat[40] = ex * inv_h2w2; feat[41] = ey * inv_h2w2; feat[42] = ez * inv_h2w2;
        feat[43] = bx * inv_ud; feat[44] = by * inv_ud; feat[45] = bz * inv_ud;
        feat[46] = wx * inv_wd; feat[47] = wy * inv_wd; feat[48] = wz * inv_wd;
        feat[49] = (lxx*wx + lxy*wy + lxz*wz) * inv_h2w2 * inv_wd;
        feat[50] = (lxy*wx + lyy*wy + lyz*wz) * inv_h2w2 * inv_wd;
        feat[51] = (lxz*wx + lyz*wy + lzz*wz) * inv_h2w2 * inv_wd;
        feat[52] = (lxx*bx + lxy*by + lxz*bz) * inv_h2w2 * inv_ud;
        feat[53] = (lxy*bx + lyy*by + lyz*bz) * inv_h2w2 * inv_ud;
        feat[54] = (lxz*bx + lyz*by + lzz*bz) * inv_h2w2 * inv_ud;
        feat[55] = (jx*bx + jy*by + jz*bz) * inv_ud * inv_wd;
        feat[56] = (ux*wx + uy*wy + uz*wz) * inv_ud * inv_wd;
        feat[57] = (ux*bx + uy*by + uz*bz) * inv_ud * inv_ud;

        float po[24];
        mhd_cu_point_512b(feat, po, w_ptr, cfg.fast_math);
        const float sr = dc * wd, sv = dc * dc * wd;
        #pragma unroll
        for (int k = 0; k < 6; ++k) d_phaseA_scratch[k * N3 + id] = sr * po[k];
        const float *Bu = po + 6, *Bb = po + 15;
        d_phaseA_scratch[6 *N3+id] = sv*(Bu[0]*Bu[0]+Bu[1]*Bu[1]+Bu[2]*Bu[2]);
        d_phaseA_scratch[7 *N3+id] = sv*(Bu[0]*Bu[3]+Bu[1]*Bu[4]+Bu[2]*Bu[5]);
        d_phaseA_scratch[8 *N3+id] = sv*(Bu[0]*Bu[6]+Bu[1]*Bu[7]+Bu[2]*Bu[8]);
        d_phaseA_scratch[9 *N3+id] = sv*(Bu[3]*Bu[3]+Bu[4]*Bu[4]+Bu[5]*Bu[5]);
        d_phaseA_scratch[10*N3+id] = sv*(Bu[3]*Bu[6]+Bu[4]*Bu[7]+Bu[5]*Bu[8]);
        d_phaseA_scratch[11*N3+id] = sv*(Bu[6]*Bu[6]+Bu[7]*Bu[7]+Bu[8]*Bu[8]);
        d_phaseA_scratch[12*N3+id] = sv*(Bb[0]*Bb[0]+Bb[1]*Bb[1]+Bb[2]*Bb[2]);
        d_phaseA_scratch[13*N3+id] = sv*(Bb[0]*Bb[3]+Bb[1]*Bb[4]+Bb[2]*Bb[5]);
        d_phaseA_scratch[14*N3+id] = sv*(Bb[0]*Bb[6]+Bb[1]*Bb[7]+Bb[2]*Bb[8]);
        d_phaseA_scratch[15*N3+id] = sv*(Bb[3]*Bb[3]+Bb[4]*Bb[4]+Bb[5]*Bb[5]);
        d_phaseA_scratch[16*N3+id] = sv*(Bb[3]*Bb[6]+Bb[4]*Bb[7]+Bb[5]*Bb[8]);
        d_phaseA_scratch[17*N3+id] = sv*(Bb[6]*Bb[6]+Bb[7]*Bb[7]+Bb[8]*Bb[8]);
    }
    grid.sync();

    float *v1 = d_v1_v2_scratch;
    float *v2 = d_v1_v2_scratch + N7;
    mhd_cu_apply_A_skew_grid(d_z_in, v1, d_phaseA_scratch, Nx, Ny, Nz, hg, tid, stride);
    grid.sync();

    mhd_cu_apply_A_skew_grid(v1, v2, d_phaseA_scratch, Nx, Ny, Nz, hg, tid, stride);
    double ln1 = 0.0, ln2 = 0.0;
    for (size_t i = static_cast<size_t>(tid); i < N7; i += static_cast<size_t>(stride)) {
        const double a = static_cast<double>(v1[i]);
        const double b = static_cast<double>(v2[i]);
        ln1 += a * a;
        ln2 += b * b;
    }
    mhd_cu_warp_reduce_add_f64(ln1 * dV, &d_red6[0]);
    mhd_cu_warp_reduce_add_f64(ln2 * dV, &d_red6[1]);
    grid.sync();

    const double n1 = d_red6[0], n2 = d_red6[1];
    const double gamma_rev = (n1 > 0.0) ? (n1 / (n1 + 0.25 * tau * tau * n2)) : 0.0;
    const double gt = gamma_rev * tau, gt2 = 0.5 * gamma_rev * tau * tau;
    for (size_t i = static_cast<size_t>(tid); i < N7; i += static_cast<size_t>(stride)) {
        d_z_out[i] = static_cast<float>(static_cast<double>(d_z_in[i]) + gt * v1[i] + gt2 * v2[i]);
    }
    grid.sync();

    const float *nu_w = d_phaseA_scratch + 6 * N3;
    const float *eta_t = d_phaseA_scratch + 12 * N3;
    double lI = 0.0, lmax_tr = 0.0;
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);
        const float wx = (d_z_out[2*N3+iyp] - d_z_out[2*N3+iym] - (d_z_out[1*N3+izp] - d_z_out[1*N3+izm])) * inv2h;
        const float wy = (d_z_out[0*N3+izp] - d_z_out[0*N3+izm] - (d_z_out[2*N3+ixp] - d_z_out[2*N3+ixm])) * inv2h;
        const float wz = (d_z_out[1*N3+ixp] - d_z_out[1*N3+ixm] - (d_z_out[0*N3+iyp] - d_z_out[0*N3+iym])) * inv2h;
        const float jx = (d_z_out[5*N3+iyp] - d_z_out[5*N3+iym] - (d_z_out[4*N3+izp] - d_z_out[4*N3+izm])) * inv2h;
        const float jy = (d_z_out[3*N3+izp] - d_z_out[3*N3+izm] - (d_z_out[5*N3+ixp] - d_z_out[5*N3+ixm])) * inv2h;
        const float jz = (d_z_out[4*N3+ixp] - d_z_out[4*N3+ixm] - (d_z_out[3*N3+iyp] - d_z_out[3*N3+iym])) * inv2h;
        float qx, qy, qz, qbx, qby, qbz;
        mhd_cu_sym3_mv(nu_w, N3, id, wx, wy, wz, &qx, &qy, &qz);
        mhd_cu_sym3_mv(eta_t, N3, id, jx, jy, jz, &qbx, &qby, &qbz);
        v2[0*N3+id] = qx; v2[1*N3+id] = qy; v2[2*N3+id] = qz;
        v2[3*N3+id] = qbx; v2[4*N3+id] = qby; v2[5*N3+id] = qbz;
        double dl = static_cast<double>(wx)*qx + static_cast<double>(wy)*qy + static_cast<double>(wz)*qz
                  + static_cast<double>(jx)*qbx + static_cast<double>(jy)*qby + static_cast<double>(jz)*qbz;
        if (dl < 0.0) dl = 0.0;
        v1[6*N3+id] = static_cast<float>(dl);
        lI += dl;
        const double tru = static_cast<double>(nu_w[0*N3+id]) + nu_w[3*N3+id] + nu_w[5*N3+id];
        const double trb = static_cast<double>(eta_t[0*N3+id]) + eta_t[3*N3+id] + eta_t[5*N3+id];
        lmax_tr = fmax(lmax_tr, fmax(tru, trb));
    }
    mhd_cu_warp_reduce_add_f64(lI * dV, &d_red6[2]);
    if (lmax_tr > 0.0) mhd_cu_atomic_max_f64_pos(&d_red6[4], lmax_tr);
    grid.sync();

    double lDz = 0.0;
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);
        const float du0 = (v2[2*N3+iyp] - v2[2*N3+iym] - (v2[1*N3+izp] - v2[1*N3+izm])) * inv2h;
        const float du1 = (v2[0*N3+izp] - v2[0*N3+izm] - (v2[2*N3+ixp] - v2[2*N3+ixm])) * inv2h;
        const float du2 = (v2[1*N3+ixp] - v2[1*N3+ixm] - (v2[0*N3+iyp] - v2[0*N3+iym])) * inv2h;
        const float db0 = (v2[5*N3+iyp] - v2[5*N3+iym] - (v2[4*N3+izp] - v2[4*N3+izm])) * inv2h;
        const float db1 = (v2[3*N3+izp] - v2[3*N3+izm] - (v2[5*N3+ixp] - v2[5*N3+ixm])) * inv2h;
        const float db2 = (v2[4*N3+ixp] - v2[4*N3+ixm] - (v2[3*N3+iyp] - v2[3*N3+iym])) * inv2h;
        v1[0*N3+id] = du0; v1[1*N3+id] = du1; v1[2*N3+id] = du2;
        v1[3*N3+id] = db0; v1[4*N3+id] = db1; v1[5*N3+id] = db2;
        lDz += static_cast<double>(du0)*du0 + static_cast<double>(du1)*du1 + static_cast<double>(du2)*du2
             + static_cast<double>(db0)*db0 + static_cast<double>(db1)*db1 + static_cast<double>(db2)*db2;
    }
    mhd_cu_warp_reduce_add_f64(lDz * dV, &d_red6[3]);
    grid.sync();

    const double I_loc = d_red6[2], Dz_sq = d_red6[3], max_tr = d_red6[4];
    const double Lambda_max = (4.0 / (h * h)) * max_tr;
    const double tau_eff = tau / (1.0 + tau * Lambda_max);
    double diss = tau_eff * I_loc - 0.5 * tau_eff * tau_eff * Dz_sq;
    if (diss < 0.0) diss = 0.0;
    if (tid == 0) d_red6[5] = diss;
    const double rho_diss = (I_loc > 0.0) ? (diss / I_loc) : 0.0;

    for (size_t i = static_cast<size_t>(tid); i < 6 * N3; i += static_cast<size_t>(stride)) {
        d_z_out[i] = static_cast<float>(static_cast<double>(d_z_out[i]) - tau_eff * v1[i]);
    }
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const double r2 = static_cast<double>(d_z_out[6 * N3 + id]);
        double e_new = 0.5 * r2 * r2 + rho_diss * static_cast<double>(v1[6 * N3 + id]);
        if (e_new < 0.0) e_new = 0.0;
        d_z_out[6 * N3 + id] = static_cast<float>(sqrt(2.0 * e_new));
    }
}

__global__ __launch_bounds__(512, 2) void mhd_cl30_sm90_from_phaseA_coop_kernel(
    MhdClosureConfig cfg,
    const float * __restrict__ d_z_in,
    float * __restrict__ d_z_out,
    float * __restrict__ d_v1_v2_scratch,
    const float * __restrict__ d_phaseA,
    double * __restrict__ d_red6)
{
    cg::grid_group grid = cg::this_grid();
    const int Nx = cfg.Nx, Ny = cfg.Ny, Nz = cfg.Nz;
    const size_t N3 = static_cast<size_t>(Nx) * Ny * Nz;
    const size_t N7 = 7 * N3;
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const double h = static_cast<double>(cfg.h_grid);
    const double dV = h * h * h;
    const double tau = static_cast<double>(cfg.dt);
    const float inv2h = 0.5f / cfg.h_grid;

    if (tid < MHD_RED6_COUNT) d_red6[tid] = 0.0;
    grid.sync();

    float *v1 = d_v1_v2_scratch;
    float *v2 = d_v1_v2_scratch + N7;
    mhd_cu_apply_A_skew_grid(d_z_in, v1, d_phaseA, Nx, Ny, Nz, cfg.h_grid, tid, stride);
    grid.sync();

    mhd_cu_apply_A_skew_grid(v1, v2, d_phaseA, Nx, Ny, Nz, cfg.h_grid, tid, stride);
    double ln1 = 0.0, ln2 = 0.0;
    for (size_t i = static_cast<size_t>(tid); i < N7; i += static_cast<size_t>(stride)) {
        const double a = static_cast<double>(v1[i]);
        const double b = static_cast<double>(v2[i]);
        ln1 += a * a;
        ln2 += b * b;
    }
    mhd_cu_warp_reduce_add_f64(ln1 * dV, &d_red6[0]);
    mhd_cu_warp_reduce_add_f64(ln2 * dV, &d_red6[1]);
    grid.sync();

    const double n1 = d_red6[0], n2 = d_red6[1];
    const double gamma_rev = (n1 > 0.0) ? (n1 / (n1 + 0.25 * tau * tau * n2)) : 0.0;
    const double gt = gamma_rev * tau, gt2 = 0.5 * gamma_rev * tau * tau;
    for (size_t i = static_cast<size_t>(tid); i < N7; i += static_cast<size_t>(stride)) {
        d_z_out[i] = static_cast<float>(static_cast<double>(d_z_in[i]) + gt * v1[i] + gt2 * v2[i]);
    }
    grid.sync();

    const float *nu_w = d_phaseA + 6 * N3;
    const float *eta_t = d_phaseA + 12 * N3;
    double lI = 0.0, lmax_tr = 0.0;
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);
        const float wx = (d_z_out[2*N3+iyp] - d_z_out[2*N3+iym] - (d_z_out[1*N3+izp] - d_z_out[1*N3+izm])) * inv2h;
        const float wy = (d_z_out[0*N3+izp] - d_z_out[0*N3+izm] - (d_z_out[2*N3+ixp] - d_z_out[2*N3+ixm])) * inv2h;
        const float wz = (d_z_out[1*N3+ixp] - d_z_out[1*N3+ixm] - (d_z_out[0*N3+iyp] - d_z_out[0*N3+iym])) * inv2h;
        const float jx = (d_z_out[5*N3+iyp] - d_z_out[5*N3+iym] - (d_z_out[4*N3+izp] - d_z_out[4*N3+izm])) * inv2h;
        const float jy = (d_z_out[3*N3+izp] - d_z_out[3*N3+izm] - (d_z_out[5*N3+ixp] - d_z_out[5*N3+ixm])) * inv2h;
        const float jz = (d_z_out[4*N3+ixp] - d_z_out[4*N3+ixm] - (d_z_out[3*N3+iyp] - d_z_out[3*N3+iym])) * inv2h;
        float qx, qy, qz, qbx, qby, qbz;
        mhd_cu_sym3_mv(nu_w, N3, id, wx, wy, wz, &qx, &qy, &qz);
        mhd_cu_sym3_mv(eta_t, N3, id, jx, jy, jz, &qbx, &qby, &qbz);
        v2[0*N3+id] = qx; v2[1*N3+id] = qy; v2[2*N3+id] = qz;
        v2[3*N3+id] = qbx; v2[4*N3+id] = qby; v2[5*N3+id] = qbz;
        double dl = static_cast<double>(wx)*qx + static_cast<double>(wy)*qy + static_cast<double>(wz)*qz
                  + static_cast<double>(jx)*qbx + static_cast<double>(jy)*qby + static_cast<double>(jz)*qbz;
        if (dl < 0.0) dl = 0.0;
        v1[6*N3+id] = static_cast<float>(dl);
        lI += dl;
        const double tru = static_cast<double>(nu_w[0*N3+id]) + nu_w[3*N3+id] + nu_w[5*N3+id];
        const double trb = static_cast<double>(eta_t[0*N3+id]) + eta_t[3*N3+id] + eta_t[5*N3+id];
        lmax_tr = fmax(lmax_tr, fmax(tru, trb));
    }
    mhd_cu_warp_reduce_add_f64(lI * dV, &d_red6[2]);
    if (lmax_tr > 0.0) mhd_cu_atomic_max_f64_pos(&d_red6[4], lmax_tr);
    grid.sync();

    double lDz = 0.0;
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const int iz = static_cast<int>(id % Nz);
        const int iy = static_cast<int>((id / Nz) % Ny);
        const int ix = static_cast<int>(id / (static_cast<size_t>(Ny) * Nz));
        const int xm = mhd_cu_wrap(ix - 1, Nx), xp = mhd_cu_wrap(ix + 1, Nx);
        const int ym = mhd_cu_wrap(iy - 1, Ny), yp = mhd_cu_wrap(iy + 1, Ny);
        const int zm = mhd_cu_wrap(iz - 1, Nz), zp = mhd_cu_wrap(iz + 1, Nz);
        const size_t ixm = mhd_cu_idx(xm, iy, iz, Ny, Nz), ixp = mhd_cu_idx(xp, iy, iz, Ny, Nz);
        const size_t iym = mhd_cu_idx(ix, ym, iz, Ny, Nz), iyp = mhd_cu_idx(ix, yp, iz, Ny, Nz);
        const size_t izm = mhd_cu_idx(ix, iy, zm, Ny, Nz), izp = mhd_cu_idx(ix, iy, zp, Ny, Nz);
        const float du0 = (v2[2*N3+iyp] - v2[2*N3+iym] - (v2[1*N3+izp] - v2[1*N3+izm])) * inv2h;
        const float du1 = (v2[0*N3+izp] - v2[0*N3+izm] - (v2[2*N3+ixp] - v2[2*N3+ixm])) * inv2h;
        const float du2 = (v2[1*N3+ixp] - v2[1*N3+ixm] - (v2[0*N3+iyp] - v2[0*N3+iym])) * inv2h;
        const float db0 = (v2[5*N3+iyp] - v2[5*N3+iym] - (v2[4*N3+izp] - v2[4*N3+izm])) * inv2h;
        const float db1 = (v2[3*N3+izp] - v2[3*N3+izm] - (v2[5*N3+ixp] - v2[5*N3+ixm])) * inv2h;
        const float db2 = (v2[4*N3+ixp] - v2[4*N3+ixm] - (v2[3*N3+iyp] - v2[3*N3+iym])) * inv2h;
        v1[0*N3+id] = du0; v1[1*N3+id] = du1; v1[2*N3+id] = du2;
        v1[3*N3+id] = db0; v1[4*N3+id] = db1; v1[5*N3+id] = db2;
        lDz += static_cast<double>(du0)*du0 + static_cast<double>(du1)*du1 + static_cast<double>(du2)*du2
             + static_cast<double>(db0)*db0 + static_cast<double>(db1)*db1 + static_cast<double>(db2)*db2;
    }
    mhd_cu_warp_reduce_add_f64(lDz * dV, &d_red6[3]);
    grid.sync();

    const double I_loc = d_red6[2], Dz_sq = d_red6[3], max_tr = d_red6[4];
    const double Lambda_max = (4.0 / (h * h)) * max_tr;
    const double tau_eff = tau / (1.0 + tau * Lambda_max);
    double diss = tau_eff * I_loc - 0.5 * tau_eff * tau_eff * Dz_sq;
    if (diss < 0.0) diss = 0.0;
    if (tid == 0) d_red6[5] = diss;
    const double rho_diss = (I_loc > 0.0) ? (diss / I_loc) : 0.0;

    for (size_t i = static_cast<size_t>(tid); i < 6 * N3; i += static_cast<size_t>(stride)) {
        d_z_out[i] = static_cast<float>(static_cast<double>(d_z_out[i]) - tau_eff * v1[i]);
    }
    for (size_t id = static_cast<size_t>(tid); id < N3; id += static_cast<size_t>(stride)) {
        const double r2 = static_cast<double>(d_z_out[6 * N3 + id]);
        double e_new = 0.5 * r2 * r2 + rho_diss * static_cast<double>(v1[6 * N3 + id]);
        if (e_new < 0.0) e_new = 0.0;
        d_z_out[6 * N3 + id] = static_cast<float>(sqrt(2.0 * e_new));
    }
}

__global__ __launch_bounds__(256) void mhd_cl30_point_batch_512b_kernel(
    int B, const float * __restrict__ feats, float * __restrict__ out,
    const float * __restrict__ weights, int fast_math)
{
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (b >= B) return;
    const float *w = (weights != nullptr) ? weights : MHD_CU_WEIGHTS_512B;
    float fo[24];
    mhd_cu_point_512b(feats + static_cast<size_t>(b) * MHD_FEAT_FLAT_FLOATS, fo, w, fast_math);
    float *dst = out + static_cast<size_t>(b) * 24;
    #pragma unroll
    for (int k = 0; k < 24; ++k) dst[k] = fo[k];
}

extern "C" {

int mhd_cl30_sm90_query_occupancy(int *max_blocks_per_sm_out, int *sm_count_out, int *coop_supported_out) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    int sm_count = 0, coop = 0, max_blks = 0;
    if ((err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, mhd_cl30_sm90_coop_kernel, 512, 0)) != cudaSuccess) return static_cast<int>(err);
    if (max_blocks_per_sm_out) *max_blocks_per_sm_out = max_blks;
    if (sm_count_out) *sm_count_out = sm_count;
    if (coop_supported_out) *coop_supported_out = coop;
    return 0;
}

int mhd_cl30_sm90_step_inplace(
    const MhdClosureConfig *cfg,
    float *d_z_in,
    float *d_z_out,
    float *d_v1_v2_scratch,
    float *d_phaseA_scratch,
    double *d_red6,
    const float *d_weights_v2,
    void *cuda_stream)
{
    if (cfg == nullptr || d_z_in == nullptr || d_z_out == nullptr || d_z_in == d_z_out ||
        d_v1_v2_scratch == nullptr || d_phaseA_scratch == nullptr || d_red6 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (cfg->Nx <= 0 || cfg->Ny <= 0 || cfg->Nz <= 0 || cfg->h_grid <= 0.0f) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (cfg->tier_id != MHD_TIER_512B) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    int max_blks = 0, sm_count = 0, coop = 0;
    int qrc = mhd_cl30_sm90_query_occupancy(&max_blks, &sm_count, &coop);
    if (qrc != 0) return qrc;
    if (!coop) return static_cast<int>(cudaErrorNotSupported);

    const size_t N3 = static_cast<size_t>(cfg->Nx) * cfg->Ny * cfg->Nz;
    int req_blocks = static_cast<int>((N3 + 511) / 512);
    int cap_blocks = sm_count * max_blks;
    int blocks = (req_blocks < cap_blocks) ? req_blocks : cap_blocks;
    if (blocks < 1) blocks = 1;

    MhdClosureConfig cfg_val = *cfg;
    void *args[] = {
        &cfg_val, &d_z_in, &d_z_out, &d_v1_v2_scratch,
        &d_phaseA_scratch, &d_red6, &d_weights_v2
    };
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(mhd_cl30_sm90_coop_kernel),
        dim3(blocks), dim3(512), args, 0, stream);
    return static_cast<int>(err);
}

int mhd_cl30_sm90_step_from_phaseA(
    const MhdClosureConfig *cfg,
    const float *d_z_in,
    float *d_z_out,
    float *d_v1_v2_scratch,
    const float *d_phaseA,
    double *d_red6,
    void *cuda_stream)
{
    if (cfg == nullptr || d_z_in == nullptr || d_z_out == nullptr || d_z_in == d_z_out ||
        d_v1_v2_scratch == nullptr || d_phaseA == nullptr || d_red6 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (cfg->Nx <= 0 || cfg->Ny <= 0 || cfg->Nz <= 0 || cfg->h_grid <= 0.0f) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int dev = 0, sm_count = 0, coop = 0, max_blks = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev)) != cudaSuccess) return static_cast<int>(err);
    if (!coop) return static_cast<int>(cudaErrorNotSupported);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, mhd_cl30_sm90_from_phaseA_coop_kernel, 512, 0)) != cudaSuccess) {
        return static_cast<int>(err);
    }
    const size_t N3 = static_cast<size_t>(cfg->Nx) * cfg->Ny * cfg->Nz;
    int req_blocks = static_cast<int>((N3 + 511) / 512);
    int cap_blocks = sm_count * max_blks;
    int blocks = (req_blocks < cap_blocks) ? req_blocks : cap_blocks;
    if (blocks < 1) blocks = 1;

    MhdClosureConfig cfg_val = *cfg;
    void *args[] = { &cfg_val, &d_z_in, &d_z_out, &d_v1_v2_scratch, &d_phaseA, &d_red6 };
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(mhd_cl30_sm90_from_phaseA_coop_kernel),
        dim3(blocks), dim3(512), args, 0, stream);
    return static_cast<int>(err);
}

int mhd_cl30_sm90_point_batch(
    int B, const float *d_feats, float *d_out, const float *d_weights, int fast_math, int sync, void *cuda_stream)
{
    if (B <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const int threads = (B < 32) ? 32 : ((B < 256) ? ((B + 31) & ~31) : 256);
    const int blocks = (B + threads - 1) / threads;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    mhd_cl30_point_batch_512b_kernel<<<blocks, threads, 0, stream>>>(B, d_feats, d_out, d_weights, fast_math);
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && sync) err = cudaStreamSynchronize(stream);
    return static_cast<int>(err);
}

int mhd_cl30_sm90_point_batch_timed_ms(
    int B, const float *d_feats, float *d_out, const float *d_weights, int fast_math,
    int warmup, int iters, float *times_ms_out)
{
    if (B <= 0 || iters <= 0 || times_ms_out == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    for (int w = 0; w < warmup; ++w) {
        int rc = mhd_cl30_sm90_point_batch(B, d_feats, d_out, d_weights, fast_math, 0, nullptr);
        if (rc != 0) return rc;
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if ((err = cudaEventCreate(&e0)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaEventCreate(&e1)) != cudaSuccess) { cudaEventDestroy(e0); return static_cast<int>(err); }
    for (int i = 0; i < iters; ++i) {
        if ((err = cudaEventRecord(e0, 0)) != cudaSuccess) break;
        int rc = mhd_cl30_sm90_point_batch(B, d_feats, d_out, d_weights, fast_math, 0, nullptr);
        if (rc != 0) { err = static_cast<cudaError_t>(rc); break; }
        if ((err = cudaEventRecord(e1, 0)) != cudaSuccess) break;
        if ((err = cudaEventSynchronize(e1)) != cudaSuccess) break;
        if ((err = cudaEventElapsedTime(&times_ms_out[i], e0, e1)) != cudaSuccess) break;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return static_cast<int>(err);
}

int mhd_cl30_sm90_alloc_f32(size_t n, float **d_out) {
    return static_cast<int>(cudaMalloc(reinterpret_cast<void **>(d_out), n * sizeof(float)));
}
int mhd_cl30_sm90_alloc_f64(size_t n, double **d_out) {
    return static_cast<int>(cudaMalloc(reinterpret_cast<void **>(d_out), n * sizeof(double)));
}
int mhd_cl30_sm90_free(void *d_ptr) {
    return (d_ptr == nullptr) ? 0 : static_cast<int>(cudaFree(d_ptr));
}
int mhd_cl30_sm90_memcpy_h2d(void *d_dst, const void *h_src, size_t nbytes) {
    return static_cast<int>(cudaMemcpy(d_dst, h_src, nbytes, cudaMemcpyHostToDevice));
}
int mhd_cl30_sm90_memcpy_d2h(void *h_dst, const void *d_src, size_t nbytes) {
    return static_cast<int>(cudaMemcpy(h_dst, d_src, nbytes, cudaMemcpyDeviceToHost));
}
int mhd_cl30_sm90_copy_default_512b(float *h_out) {
    return static_cast<int>(cudaMemcpyFromSymbol(h_out, MHD_CU_WEIGHTS_512B, MHD_512B_BYTES));
}
int mhd_cl30_sm90_copy_default_4k(float *h_out) {
    return static_cast<int>(cudaMemcpyFromSymbol(h_out, MHD_CU_WEIGHTS_4K, MHD_4K_BYTES));
}
int mhd_cl30_sm90_device_count(void) {
    int c = 0;
    return (cudaGetDeviceCount(&c) == cudaSuccess) ? c : 0;
}

}  // extern "C"
