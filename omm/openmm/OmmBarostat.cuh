// OmmApplyMonteCarloBarostatKernel: OpenMM's barostat kernel (CommonApplyMonteCarloBarostatKernel - its saved and restored
// state, its kinetic energy) with the one step that dominates a move replaced: scaling each molecule's centre. OpenMM's
// scalePositions takes a thread a molecule and walks its atoms serially, twice - so a protein's chain is one thread over
// thousands of atoms (540 us of a DHFR move on an A100, more than the 25 steps between moves). Here: every atom adds its
// position to its molecule's centre (double atomics), then every atom moves by its centre times (scale - 1) - OpenMM's
// arithmetic (the geometric centre, posq alone moved: mixed precision's correction kept), in parallel. Given to the
// contexts whose System has an OmmNonbondedForce (OmmForce.cu's factory); the others get OpenMM's own.
#include "openmm/common/CommonKernels.h"
#include "../src/integrate.cuh"

namespace OmmPlugin {

template <typename P>
__global__ void ommBaroCentres(int n, const P* __restrict__ posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf, double* centre) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const P p = posq[k];
    atomicAdd(&centre[3 * m], (double)p.x); atomicAdd(&centre[3 * m + 1], (double)p.y); atomicAdd(&centre[3 * m + 2], (double)p.z);
}
template <typename P>
__global__ void ommBaroScale(int n, P* posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf, const double* __restrict__ centre,
                             const double* __restrict__ invCount, double sx, double sy, double sz) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const double w = invCount[m];
    P p = posq[k];
    p.x += centre[3 * m] * w * (sx - 1); p.y += centre[3 * m + 1] * w * (sy - 1); p.z += centre[3 * m + 2] * w * (sz - 1);
    posq[k] = p;
}

// ---- the move on the device, inside omm's integrator's graphs (OmmIntegrator.cuh, OmmForce.cu's evaluate): OpenMM's
// MonteCarloBarostat's move - a volume change drawn, the molecules' centres scaled, accepted on
// w = dE + P dV - N kT ln(V'/V) - with no host in it. A step that moves: the forces and energy where the atoms are (the
// list rebuilt from them first, so its skins are whole), then (ommBaroPropose, ommBaroTrial) the trial's positions and box
// handed to omm's engine alone, its pairs and mesh again for the trial's energy and forces, then (ommBaroDecide) the
// choice; rejected, the engine's forces, influence function and box go back (ommCopyWords); accepted, OpenMM's
// positions are scaled (ommBaroApply) before the step integrates. The bonded terms are not evaluated again: every one is
// inside a molecule, which moves rigidly, so neither their energy nor their forces change (a CustomExternalForce's do:
// omm-md's loop evaluates it at the trial too - OmmIntegrator.cuh's ExtForce).
// The trial reuses the list as it stands: a pair's distance changes by |s - 1| (r + rho_i + rho_j) at most (s: the
// axes' scale furthest from 1; rho: an
// atom's distance from its molecule's centre), and a pair is listed out to the cutoff plus both atoms' half skins - so
// each atom needs |s - 1| (reach / 2 + rho) within its half skin; a trial past that (tight) is not taken, and the
// largest volume change tried cut to what fits (ommBaroDecide).
// kind: OpenMM's MonteCarloBarostat (0: the three axes together), MonteCarloAnisotropicBarostat (1: one axis a move,
// chosen among those it scales), MonteCarloMembraneBarostat (2: x and y together or apart, z free, fixed or keeping
// the volume, a surface tension) or MonteCarloFlexibleBarostat (3: every element of the box moved by up to a length,
// volScale[0], the molecules' centres scaled by the diagonal's ratios alone - the box's shear moves no atom, so a pair
// across a face changes by it: shear, added to what the list's skins must cover; a trial whose box must be put back in
// reduced form is not taken, its images being the list's) - each its own Impl's arithmetic: the axis, the volume change from that axis's largest,
// the scales, w = dE + P dV - tension dA - N kT ln(V'/V), the largest adapted an axis.
struct OmmBaroState {
    double box[6], old[6];        // the box (the diagonal, then b_x, c_x, c_y); and before the trial
    double scale[3], dV, dA, eOld, eNew;   // the trial's length scales, volume and area changes; the energies before and at the trial
    double trial[6], shear;       // the trial's box; how far its shear moves a pair across the box's faces
    double volScale[3];           // the largest volume change tried, an axis (OpenMM's: 1% of the volume at first, adapted to accept a quarter to three quarters)
    double pressure[3], tension, kT, eVol;   // kJ/mol/nm^3 (an axis: the anisotropic barostat's), kJ/mol/nm^2, kJ/mol; the energy's part over the volume (the background's and the dispersion correction's: eVol / V)
    long long count, nTried, nAccepted, nTight;   // the draws' counter; totals
    int nMol, tried[3], accepted[3], accept, tight, axis; unsigned seed;
    double drawn;                 // the change this trial drew, in volScale's units (a kept volume's dV is reported as zero)
    unsigned over;                // a tight trial: how far past its half skin the worst atom's need was (a float's bits, a ratio over 1)
    int kind, flags;              // flags - anisotropic: bit k set, axis k is scaled; membrane: bit 0 x and y together, bits 1-2 its z mode (0 free, 1 fixed, 2 the volume kept)
};
__device__ __forceinline__ double ommBaroUniform(unsigned seed, long long count, unsigned which) {
    const uint4 r = omm::philox(make_uint4((unsigned)count, (unsigned)(count >> 32), which, 0x6261726fu), make_uint2(seed, 0xba05u));
    return ((double)r.x * 4294967296.0 + (double)r.y + 0.5) * (1.0 / 18446744073709551616.0);
}
// the molecules' centres (their atoms' positions summed): the atoms taken molecule by molecule (order: system atoms
// grouped so; internal: each one's place in OpenMM's arrays), a warp's lanes of one molecule summed in the warp - prefix
// sums, each run's last lane adding the run's - so a protein's centre takes an atomic a warp, not one an atom (every
// atom adding its own: 18 us of a DHFR move, its 2,489-atom chain's on three addresses)
template <typename P>
__global__ void ommBaroCentresSorted(int n, const P* __restrict__ posq, const int* __restrict__ order, const int* __restrict__ internal, const int* __restrict__ molOf, double* centre) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    int m = -1; double x = 0, y = 0, z = 0;
    if (i < n) { const int a = order[i]; m = molOf[a]; const P p = posq[internal[a]]; x = p.x; y = p.y; z = p.z; }
    for (int o = 1; o < 32; o <<= 1) {
        const double tx = __shfl_up_sync(0xffffffffu, x, o), ty = __shfl_up_sync(0xffffffffu, y, o), tz = __shfl_up_sync(0xffffffffu, z, o);
        if (lane >= o) { x += tx; y += ty; z += tz; }
    }
    const int before = __shfl_up_sync(0xffffffffu, m, 1), after = __shfl_down_sync(0xffffffffu, m, 1);
    const unsigned starts = __ballot_sync(0xffffffffu, lane == 0 || before != m);
    const int first = 31 - __clz(starts & (0xffffffffu >> (31 - lane)));   // (the run's first lane)
    double bx = __shfl_sync(0xffffffffu, x, first > 0 ? first - 1 : 0), by = __shfl_sync(0xffffffffu, y, first > 0 ? first - 1 : 0), bz = __shfl_sync(0xffffffffu, z, first > 0 ? first - 1 : 0);
    if (first == 0) bx = by = bz = 0;
    if (m >= 0 && (lane == 31 || after != m)) { atomicAdd(&centre[3 * m], x - bx); atomicAdd(&centre[3 * m + 1], y - by); atomicAdd(&centre[3 * m + 2], z - bz); }
}
// (ext: the energies beside the engine's that a move changes - before, at the trial: omm-md's loop's CustomExternalForces)
__global__ void ommBaroPropose(OmmBaroState* S, const double* energy, const double* ext) {
    S->eOld = *energy + (ext ? ext[0] : 0); S->tight = 0; S->shear = 0; S->over = 0;
    for (int k = 0; k < 6; k++) S->old[k] = S->box[k];
    const double V = S->box[0] * S->box[1] * S->box[2];
    if (S->kind == 3) {   // (MonteCarloFlexibleBarostatImpl: its six draws in its order - a_x, b_x, b_y, c_x, c_y, c_z)
        const double ls = S->volScale[0]; const double* o = S->old; S->drawn = ls;
        auto u = [&](unsigned k) { return ls * 2 * (ommBaroUniform(S->seed, S->count, 16u + k) - 0.5); };
        double ax = o[0] + u(0), bx = o[3] + u(1), by = o[1] + u(2), cx = o[4] + u(3), cy = o[5] + u(4), cz = o[2] + u(5);
        const bool reduced = ax > 0 && by > 0 && cz > 0 && rint(cy / by) == 0 && rint(cx / ax) == 0 && rint(bx / ax) == 0;
        if (!reduced) { S->tight = 1; ax = o[0]; bx = o[3]; by = o[1]; cx = o[4]; cy = o[5]; cz = o[2]; }
        const double s[3] = {ax / o[0], by / o[1], cz / o[2]};
        const double dx = fabs(bx - s[0] * o[3]) + fabs(cx - s[0] * o[4]), dy = cy - s[1] * o[5];
        S->shear = sqrt(dx * dx + dy * dy); S->dV = ax * by * cz - V; S->axis = 0; S->dA = 0;
        for (int k = 0; k < 3; k++) S->scale[k] = s[k];
        S->box[0] = ax; S->box[1] = by; S->box[2] = cz; S->box[3] = bx; S->box[4] = cx; S->box[5] = cy;
        for (int k = 0; k < 6; k++) S->trial[k] = S->box[k];
        return;
    }
    // the axis (OpenMM's loops: a third each, drawn again when the barostat does not move that one)
    int axis = 0; const bool xyTogether = S->flags & 1; const int zMode = S->flags >> 1;
    for (unsigned it = 0; S->kind && it < 256; it++) {
        const double rnd = ommBaroUniform(S->seed, S->count, 2u + it) * 3.0; const int a = rnd < 1.0 ? 0 : rnd < 2.0 ? 1 : 2;
        if (S->kind == 1) { if ((S->flags >> a) & 1) { axis = a; break; } }
        else if (a == 0) { axis = 0; break; }
        else if (a == 1) { axis = xyTogether ? 0 : 1; break; }
        else if (zMode == 0) { axis = 2; break; }
    }
    double dV = S->volScale[axis] * 2 * (ommBaroUniform(S->seed, S->count, 0u) - 0.5); const double r = (V + dV) / V; S->drawn = fabs(dV);
    double s[3] = {1, 1, 1};
    if (S->kind == 0) s[0] = s[1] = s[2] = cbrt(r);
    else if (S->kind == 1) s[axis] = r;
    else {
        if (axis < 2 && xyTogether) s[0] = s[1] = sqrt(r); else s[axis] = r;
        if (zMode == 2) { s[2] = 1.0 / (s[0] * s[1]); dV = 0; }
    }
    S->dV = dV; S->axis = axis; S->dA = S->old[0] * s[0] * S->old[1] * s[1] - S->old[0] * S->old[1];
    for (int k = 0; k < 3; k++) { S->scale[k] = s[k]; S->box[k] = S->old[k] * s[k]; }
    S->box[3] = S->old[3] * s[0]; S->box[4] = S->old[4] * s[0]; S->box[5] = S->old[5] * s[1];   // (each vector's components by their axes, as the atoms': b_x, c_x; c_y)
    for (int k = 0; k < 6; k++) S->trial[k] = S->box[k];
}
// the trial's positions into the engine's system-order array (the charge kept), each atom moved by its molecule's
// centre times (s - 1) - what ommBaroApply does to OpenMM's own on acceptance
template <typename P>
__global__ void ommBaroTrial(int n, const P* __restrict__ pos, const float4* __restrict__ corr, const int* __restrict__ atomIndex, const int* __restrict__ molOf,
                             const double* __restrict__ centre, const double* __restrict__ invCount, OmmBaroState* S, float4* out, double4* outD, const float* halfSkin) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int a = atomIndex[k], m = molOf[a]; const double w = invCount[m], sx = S->scale[0] - 1, sy = S->scale[1] - 1, sz = S->scale[2] - 1;
    const double s1 = fmax(fabs(sx), fmax(fabs(sy), fabs(sz)));
    const P p = pos[k]; double x = p.x, y = p.y, z = p.z;
    const double cx = centre[3 * m] * w, cy = centre[3 * m + 1] * w, cz = centre[3 * m + 2] * w;
    const double rho = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
    const float need = (float)((s1 * (0.5 * omm::PC.reach + rho) + 0.5 * S->shear) / (0.9 * halfSkin[a]));
    if (need > 1.f) { S->tight = 1; atomicMax(&S->over, __float_as_uint(need)); }
    if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
    x += cx * sx; y += cy * sy; z += cz * sz;
    float4 o = out[a]; o.x = (float)x; o.y = (float)y; o.z = (float)z; out[a] = o;
    if (outD) { double4 d = outD[a]; d.x = x; d.y = y; d.z = z; outD[a] = d; }
}
__global__ void ommBaroDecide(OmmBaroState* S, const double* energy, const double* ext) {
    S->eNew = *energy + (ext ? ext[1] : 0);
    const double V = S->old[0] * S->old[1] * S->old[2], newV = V + S->dV; const int ax = S->axis;
    bool acc = false;
    if (S->tight) {
        // (not taken: the largest change cut to what the worst atom's half skin covers - its need is in proportion to
        // the change - less 2%, a tenth at least; a tenth a move took a system with a large molecule a dozen moves:
        // ApoA1's one-axis moves, 12 of the first 30 not taken, now 1 or 2)
        const double over = __uint_as_float(S->over);
        S->volScale[ax] = over > 1 ? fmin(S->volScale[ax] / 1.1, S->drawn / (1.02 * over)) : S->volScale[ax] / 1.1;
        S->nTight++;
    }
    else {
        double w = (S->eNew - S->eOld) + S->eVol * (1 / newV - 1 / V) + S->pressure[S->kind == 1 ? ax : 0] * S->dV - S->tension * S->dA - S->nMol * S->kT * log(newV / V);
        if (S->kind == 3)   // (the flexible barostat's: N - 2 molecules' worth, and the box's own measure)
            w = (S->eNew - S->eOld) + S->eVol * (1 / newV - 1 / V) + S->pressure[0] * S->dV - (S->nMol - 2) * S->kT * log(newV / V)
                - S->kT * log((S->trial[0] * S->trial[0] * S->trial[1]) / (S->old[0] * S->old[0] * S->old[1]));
        acc = !(w > 0 && ommBaroUniform(S->seed, S->count, 1u) > exp(-w / S->kT));
        S->tried[ax]++; S->nTried++; if (acc) { S->accepted[ax]++; S->nAccepted++; }
        if (S->tried[ax] >= 10) {   // (OpenMM's adaptation)
            if (S->accepted[ax] < 0.25 * S->tried[ax]) { S->volScale[ax] /= 1.1; S->tried[ax] = S->accepted[ax] = 0; }
            else if (S->accepted[ax] > 0.75 * S->tried[ax]) { S->volScale[ax] = fmin(S->volScale[ax] * 1.1, (S->kind == 3 ? cbrt(newV) : V) * 0.3); S->tried[ax] = S->accepted[ax] = 0; }
        }
    }
    S->count++; S->accept = acc;
    if (!acc) for (int k = 0; k < 6; k++) S->box[k] = S->old[k];
}
// n 4-byte words copied - unless *unless (a rejected move's restores: unless accepted)
__global__ void ommCopyWords(size_t n, const unsigned* __restrict__ src, unsigned* __restrict__ dst, const int* unless) {
    if (unless && *unless) return;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[i] = src[i];
}
// an accepted move: OpenMM's positions scaled as its barostat scales them (posq alone: the correction kept)
template <typename P>
__global__ void ommBaroApply(int n, P* posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf, const double* __restrict__ centre,
                             const double* __restrict__ invCount, const OmmBaroState* S) {
    if (!S->accept) return;
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const double w = invCount[m];
    P p = posq[k];
    p.x += centre[3 * m] * w * (S->scale[0] - 1); p.y += centre[3 * m + 1] * w * (S->scale[1] - 1); p.z += centre[3 * m + 2] * w * (S->scale[2] - 1);
    posq[k] = p;
}
// the step kernel's box (IC: wrapd, wrapv) from the device's
__global__ void ommBaroIC(const OmmBaroState* S, omm::IntegratorConsts* ic) {
    for (int k = 0; k < 3; k++) { ic->L[k] = S->box[k]; ic->invL[k] = 1 / S->box[k]; ic->off[k] = S->box[3 + k]; }
}

class OmmApplyMonteCarloBarostatKernel : public CommonApplyMonteCarloBarostatKernel {
public:
    OmmApplyMonteCarloBarostatKernel(std::string name, const Platform& platform, CudaContext& cu) : CommonApplyMonteCarloBarostatKernel(name, platform, cu), cu(cu) {}
    ~OmmApplyMonteCarloBarostatKernel() { for (void* p : {(void*)molOf, (void*)centre, (void*)invCount, savedForce}) if (p) cudaFree(p); }
    void initialize(const System& system, const Force& barostat, int components, bool rigidMolecules) override {
        CommonApplyMonteCarloBarostatKernel::initialize(system, barostat, components, rigidMolecules);
        rigid = ommSharedOf(cu).baroRigid = rigidMolecules; comps = components;
    }
    // (the forces saved and put back beside the coordinates: OmmShared, OmmForce.cu)
    void saveCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::saveCoordinates(context); savedOrder = cu.getAtomIndex();
        cu.setAsCurrent();
        const size_t bytes = 3 * (size_t)cu.getPaddedNumAtoms() * sizeof(long long);
        if (bytes != savedBytes) { if (savedForce) CK(cudaFree(savedForce)); CK(cudaMalloc(&savedForce, bytes)); savedBytes = bytes; }
        CK(cudaMemcpyAsync(savedForce, (const void*)cu.getLongForceBuffer().getDevicePointer(), bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        OmmShared& sh = ommSharedOf(cu); sh.baroForcesOk = sh.evalsSinceStep > 0;
    }
    void restoreCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::restoreCoordinates(context);
        cu.setAsCurrent();
        if (cu.getAtomIndex() != savedOrder) cu.setAtomIndex(savedOrder);   // (setting the trial's box may have reordered the atoms)
        if (savedForce) CK(cudaMemcpyAsync((void*)cu.getLongForceBuffer().getDevicePointer(), savedForce, savedBytes, cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        ommSharedOf(cu).baroRejected = true;
    }
#ifdef OMM_BAROSTAT_SHEARS   // (OpenMM 8.6 on: build.sh)
    void scaleCoordinates(ContextImpl& context, double sx, double sy, double sz, double xy, double xz, double yz) override {
        if (xy == 0 && xz == 0 && yz == 0) return scaleCoordinates(context, sx, sy, sz);
        { OmmShared& sh = ommSharedOf(cu); sh.baroMoved = true; sh.baroRejected = false; }
        CommonApplyMonteCarloBarostatKernel::scaleCoordinates(context, sx, sy, sz, xy, xz, yz);
    }
#endif
    void scaleCoordinates(ContextImpl& context, double sx, double sy, double sz) {
        { OmmShared& sh = ommSharedOf(cu); sh.baroMoved = true; sh.baroRejected = false; }
        // (the first call through OpenMM's own at scale 1 - a no-op move that sets up what its other methods share - and
        // a barostat that also shears the box, OpenMM's throughout)
        if (!molOf || comps == 6) { CommonApplyMonteCarloBarostatKernel::scaleCoordinates(context, comps == 6 ? sx : 1, comps == 6 ? sy : 1, comps == 6 ? sz : 1); if (comps == 6) return; setup(context); }
        cu.setAsCurrent();
        cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        const int G = (n + 255) / 256;
        CK(cudaMemsetAsync(centre, 0, 3 * nm * sizeof(double), st));
        if (cu.getUseDoublePrecision()) {
            double4* p = (double4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre); ommBaroScale<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        } else {
            float4* p = (float4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre); ommBaroScale<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        }
        CK(cudaGetLastError());
    }
private:
    void setup(ContextImpl& context) {   // each atom's molecule (OpenMM's, or the atom itself when molecules are not kept rigid)
        n = context.getSystem().getNumParticles();
        std::vector<int> mo(n); std::vector<double> ic;
        if (rigid) { const auto& mols = context.getMolecules(); for (size_t m = 0; m < mols.size(); m++) { for (int a : mols[m]) mo[a] = m; ic.push_back(1.0 / mols[m].size()); } }
        else { for (int a = 0; a < n; a++) mo[a] = a; ic.assign(n, 1.0); }
        nm = ic.size();
        CK(cudaMalloc(&molOf, n * sizeof(int))); CK(cudaMalloc(&centre, 3 * nm * sizeof(double))); CK(cudaMalloc(&invCount, nm * sizeof(double)));
        CK(cudaMemcpy(molOf, mo.data(), n * sizeof(int), cudaMemcpyHostToDevice)); CK(cudaMemcpy(invCount, ic.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    }
    CudaContext& cu; bool rigid = true; int comps = 1, n = 0, nm = 0;
    int* molOf = nullptr; double *centre = nullptr, *invCount = nullptr; void* savedForce = nullptr; size_t savedBytes = 0; std::vector<int> savedOrder;
};

}  // namespace OmmPlugin
