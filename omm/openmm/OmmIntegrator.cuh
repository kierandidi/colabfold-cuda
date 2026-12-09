// OmmLangevinMiddleIntegrator (OmmIntegrator.h): included by OmmForce.cu, one library.
#include "OmmIntegrator.h"
#include "../src/integrate.cuh"
#include "openmm/cuda/CudaQueue.h"
#include "openmm/OpenMMException.h"
#include "openmm/CMMotionRemover.h"
#include "openmm/MonteCarloBarostat.h"
#include "openmm/MonteCarloAnisotropicBarostat.h"
#include "openmm/MonteCarloMembraneBarostat.h"
#include "openmm/MonteCarloFlexibleBarostat.h"
#include "openmm/internal/MonteCarloBarostatImpl.h"
#include <map>
#include <array>
#include <chrono>
#include "openmm/HarmonicBondForce.h"
#include "openmm/VirtualSite.h"
// (OpenMM's kernels' vector operators - what its generated code for a function of points uses: exported by its CUDA
// platform's library, in no installed header)
namespace OpenMM { class CudaKernelSources { public: static const std::string vectorOps; }; class CommonKernelSources { public: static const std::string pointFunctions; }; }
#include "openmm/internal/CustomCompoundBondForceImpl.h"
#include "openmm/CustomCentroidBondForce.h"
#include "openmm/CustomCVForce.h"
#include "openmm/RMSDForce.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/reference/ReferenceTabulatedFunction.h"
#include "openmm/internal/CustomCentroidBondForceImpl.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/cuda/CudaExpressionUtilities.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/PeriodicTorsionForce.h"
#include "openmm/RBTorsionForce.h"
#include "openmm/CMAPTorsionForce.h"
#include "openmm/internal/CMAPTorsionForceImpl.h"
#include "openmm/CustomBondForce.h"
#include "openmm/CustomAngleForce.h"
#include "openmm/CustomTorsionForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/CustomCompoundBondForce.h"
#include "openmm/cuda/CudaIntegrationUtilities.h"
#include <random>
#include <thread>
#include <tuple>

namespace OmmPlugin {

// ---- the kernel's device side
// every atom's internal index: computed when OpenMM may have reordered its arrays (a run's start, a reorder), not a step
constexpr int OMM_PBINS = 256;   // the momentum's bins (ommIntegrate fills them, ommMomentumBins sums them)
// omm-md's loop's arrays in place of OpenMM's (the kernels below take a StepArgs: its x set, the loop's): an atom's new
// position to the engine's array with the list's bookkeeping the step kernel gives it (stepUnits') - an overflow atom or
// a relist past its half skin, a blown run - and its drift from the sort's reference, squared (the caller's to reduce)
__device__ __forceinline__ float ommNatOut(const omm::StepArgs& A, int at, double x, double y, double z) {
    float3 pf = make_float3((float)x, (float)y, (float)z); float drift = 0.f;
    if (A.ref) {
        const float4 r0 = A.ref[at], r1 = A.sortRef[at];
        float dx = pf.x - r0.x, dy = pf.y - r0.y, dz = pf.z - r0.z;
        if (!(dx * dx + dy * dy + dz * dz < A.far2)) { if (A.blown) *A.blown = 1; pf = make_float3(r0.x, r0.y, r0.z); dx = dy = dz = 0.f; }
        if (dx * dx + dy * dy + dz * dz > r0.w * r0.w) { const int k = atomicAdd(A.moved + 1, 1); if (k < A.ovCap) A.moved[2 + k] = at; else atomicOr(A.moved, 1); }
        const float ex = pf.x - r1.x, ey = pf.y - r1.y, ez = pf.z - r1.z; drift = ex * ex + ey * ey + ez * ez;
    }
    float4* q4 = A.posq + at; q4->x = pf.x; q4->y = pf.y; q4->z = pf.z;
    if (A.posqD) { double4* qd = A.posqD + at; if (pf.x == (float)x && pf.y == (float)y && pf.z == (float)z) { qd->x = x; qd->y = y; qd->z = z; } else { qd->x = pf.x; qd->y = pf.y; qd->z = pf.z; } }   // (the engine in double; a blown atom's: the reference)
    return drift;
}
// (a warp's drift and momentum out: the largest drift, the momentum into the next step's bins)
__device__ __forceinline__ void ommNatReduce(const omm::StepArgs& A, float drift, double px, double py, double pz, int bin) {
    for (int o = 16; o; o >>= 1) { drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o)); px += __shfl_xor_sync(0xffffffffu, px, o); py += __shfl_xor_sync(0xffffffffu, py, o); pz += __shfl_xor_sync(0xffffffffu, pz, o); }
    if ((threadIdx.x & 31) == 0) {
        if (drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
        double* q = A.Pnext + 4 * (bin & (omm::PBINS - 1)); atomicAdd(q, px); atomicAdd(q + 1, py); atomicAdd(q + 2, pz);
    }
}
__global__ void ommInternal(int n, const int* atomIndex, int* internal) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) internal[atomIndex[k]] = k;
}
// the System's CMMotionRemover inside a graph (a step at a time OpenMM's own runs it, from updateContextState): at the
// start of a step whose number (the context's, ctxStep + the step's place in the run) is a multiple of the frequency, the
// centre of mass's velocity taken out of every atom with mass - OpenMM's removal. The momentum summed here (a block's
// warps in shared memory, then four atomics a block), the removal in ommIntegrate (before the forces in OpenMM, which do
// not read velocities - so the same). mom[2]: one accumulates while the other is zeroed for the next removal.
__global__ void ommMomentum(int n, const double4* velm, double4* mom, const long long* ctxStep, int offset, int freq) {
    const long long t = *ctxStep + offset; if (t % freq) return;
    double4* m = mom + ((t / freq) & 1);
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double4 p = make_double4(0, 0, 0, 0);
    if (k < n) { const double4 v = velm[k]; if (v.w != 0) { const double ms = 1 / v.w; p = make_double4(ms * v.x, ms * v.y, ms * v.z, ms); } }
    for (int o = 16; o; o >>= 1) { p.x += __shfl_xor_sync(0xffffffffu, p.x, o); p.y += __shfl_xor_sync(0xffffffffu, p.y, o); p.z += __shfl_xor_sync(0xffffffffu, p.z, o); p.w += __shfl_xor_sync(0xffffffffu, p.w, o); }
    __shared__ double4 w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = p;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < (int)(blockDim.x >> 5); j++) { p.x += w[j].x; p.y += w[j].y; p.z += w[j].z; p.w += w[j].w; }
        if (p.w != 0) { atomicAdd(&m->x, p.x); atomicAdd(&m->y, p.y); atomicAdd(&m->z, p.z); atomicAdd(&m->w, p.w); }
    }
}
// the bins ommIntegrate filled, summed into the momentum of a step due a removal (use: a graph's first step sums the
// velocities itself, ommMomentum - they may have been set since the last graph - and only empties the bins) and zeroed
__global__ void ommMomentumBins(double4* bins, double4* mom, const long long* ctxStep, int offset, int freq, bool use) {
    __shared__ double4 w[OMM_PBINS / 32];
    double4 p = bins[threadIdx.x]; bins[threadIdx.x] = make_double4(0, 0, 0, 0);
    for (int o = 16; o; o >>= 1) { p.x += __shfl_xor_sync(0xffffffffu, p.x, o); p.y += __shfl_xor_sync(0xffffffffu, p.y, o); p.z += __shfl_xor_sync(0xffffffffu, p.z, o); p.w += __shfl_xor_sync(0xffffffffu, p.w, o); }
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = p;
    __syncthreads();
    const long long t = *ctxStep + offset;
    if (threadIdx.x == 0 && use && t % freq == 0) {
        for (int j = 1; j < OMM_PBINS / 32; j++) { p.x += w[j].x; p.y += w[j].y; p.z += w[j].z; p.w += w[j].w; }
        mom[(t / freq) & 1] = p;
    }
}
// the noise's step counter moved on past a run of steps (each step's own is the counter plus its place in the run)
__global__ void ommAdvance(unsigned long long* step, long long* ctxStep, int by) { *step += by; *ctxStep += by; }
// one LangevinMiddle step a unit (a water, a star, a lone atom) on OpenMM's arrays: positions posq + correction (mixed
// precision; double: posq alone), velocities velm.xyz, forces in 64-bit fixed point. As omm-md's stepUnits, without its
// list bookkeeping (the force does its own) or its momentum removal (OpenMM's CMMotionRemover does that).
template <typename P>
__global__ void ommIntegrate(int nunits, const omm::Cluster* units, const int* internal, P* posq, float4* corr, double4* velm,
                             const long long* force, int padded, const double* invm, const unsigned long long* stepPtr, int stepOffset, double4* mom, const long long* ctxStep, int cmFreq, double4* bins,
                             int phase = 0, const double* scalePtr = nullptr, double* keBins = nullptr, OmmNextIn N = OmmNextIn{}, OmmSlotForces F = OmmSlotForces{}) {
    // (phase, Nose-Hoover's two passes: 1 - the kick and the velocities' constraints alone, the velocities stored and
    // their kinetic energy summed into keBins, which the chain turns into a scale; 2 - the rest of the step from those
    // velocities, scaled by *scalePtr where the Langevin step has its friction and noise. 0: the whole Langevin step)
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    // the CMMotionRemover's removal, when this step is due one (ommMomentum summed the momentum): every atom with mass
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) {
        const long long t = *ctxStep + stepOffset;
        if (t % cmFreq == 0) {
            const int which = (t / cmFreq) & 1; const double4 m = mom[which];
            if (m.w != 0) vcm = make_double3(m.x / m.w, m.y / m.w, m.z / m.w);
            if (u == 0) mom[which ^ 1] = make_double4(0, 0, 0, 0);
        }
    }
    if (!nunits) return;   // (every atom in a larger constraint component - AllBonds without water: launched for the above alone)
    const bool live = u < nunits;   // (a lane past the units computes the first unit's and stores nothing: the warp sums below)
    const omm::Cluster C = units[live ? u : 0];
    double3 x0[4], v0[4], xp[4], xu[4]; double w[4]; int k4[4];
    const unsigned long long st = *stepPtr + stepOffset + 1;
    const double scale = 1.0 / 4294967296.0;
    // the loads in rounds - the unit, its atoms' places, their state - not an atom at a time behind a branch (a warp
    // waiting on a load has nothing else to run: omm-md's stepUnits)
    int ia[4]; P pq[4]; double4 vm[4]; float4 cr[4]; long long fq[4][3];
#pragma unroll
    for (int a = 0; a < 4; a++) ia[a] = C.atom[a < C.na ? a : 0];
#pragma unroll
    for (int a = 0; a < 4; a++) { k4[a] = internal[ia[a]]; w[a] = invm[ia[a]]; }
#pragma unroll
    for (int a = 0; a < 4; a++) {
        const int k = k4[a];
        pq[a] = posq[k]; vm[a] = velm[k]; if (corr) cr[a] = corr[k];
        fq[a][0] = force[k]; fq[a][1] = force[k + padded]; fq[a][2] = force[k + 2 * padded];
    }
    // (F: omm's forces from the engine's slots, beside the fixed-point buffer's - OmmForce.cu's OmmSlotForces. N: the
    // next evaluation's positions handed to the engine from here - OmmNextIn; their loads with the rest)
    float4 fs[4];
#pragma unroll
    for (int a = 0; a < 4; a++) fs[a] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (F.fslot && phase != 2) {
        int sl[4];
#pragma unroll
        for (int a = 0; a < 4; a++) sl[a] = F.slotOf[ia[a]];
#pragma unroll
        for (int a = 0; a < 4; a++) fs[a] = F.fslot[sl[a]];
    }
    float4 nr[4], ns[4]; float drift = 0.f;
    if (N.out && phase != 1) {
#pragma unroll
        for (int a = 0; a < 4; a++) { const int i = ia[a]; nr[a] = N.ref[i]; ns[a] = N.sortRef[i]; }   // (ref.w: the atom's half skin)
    }
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) { w[a] = 0; x0[a] = v0[a] = make_double3(0, 0, 0); continue; }
        double3 x = make_double3(pq[a].x, pq[a].y, pq[a].z);
        if (corr) { x.x += cr[a].x; x.y += cr[a].y; x.z += cr[a].z; }
        x0[a] = x;
        double3 vv = make_double3(vm[a].x, vm[a].y, vm[a].z);
        if (w[a] != 0 && phase != 2) {
            vv.x -= vcm.x; vv.y -= vcm.y; vv.z -= vcm.z;
            vv.x += omm::IC.dt * (fq[a][0] * scale + fs[a].x) * w[a]; vv.y += omm::IC.dt * (fq[a][1] * scale + fs[a].y) * w[a]; vv.z += omm::IC.dt * (fq[a][2] * scale + fs[a].z) * w[a];
        }
        v0[a] = vv;
    }
    if (phase != 2) {
    if (C.water) omm::velocityConstraints<true, 3>(x0, v0, w);
    else if (C.nc == 1) omm::velocityConstraints<false, 1>(x0, v0, w);
    else if (C.nc == 2) omm::velocityConstraints<false, 2>(x0, v0, w);
    else if (C.nc == 3) omm::velocityConstraints<false, 3>(x0, v0, w);
    }
    if (phase == 1) {
        double e = 0;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            if (a >= C.na || !live) continue;
            velm[k4[a]] = make_double4(v0[a].x, v0[a].y, v0[a].z, vm[a].w);
            if (w[a] != 0) e += 0.5 * (v0[a].x * v0[a].x + v0[a].y * v0[a].y + v0[a].z * v0[a].z) / w[a];
        }
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(keBins + ((u >> 5) & (OMM_PBINS - 1)), e);
        return;
    }
    const double oa = phase == 2 ? *scalePtr : omm::IC.a, ob2 = phase == 2 ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    const double hdt = 0.5 * omm::IC.dt;
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) continue;
        double3 p = x0[a], vv = v0[a];
        if (w[a] != 0) {
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
            const double3 gn = omm::gauss3(omm::IC.seed, C.atom[a], st);
            const double b = sqrt(ob2 * w[a]);
            vv.x = oa * vv.x + b * gn.x; vv.y = oa * vv.y + b * gn.y; vv.z = oa * vv.z + b * gn.z;
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
        }
        xp[a] = p; xu[a] = p; v0[a] = vv;
    }
    if (C.water) omm::settleLocal(C, x0, w, xp);
    else if (C.nc == 1) omm::shakeStar<1>(C, x0, w, xp);
    else if (C.nc == 2) omm::shakeStar<2>(C, x0, w, xp);
    else if (C.nc == 3) omm::shakeStar<3>(C, x0, w, xp);
#pragma unroll
    double4 pm = make_double4(0, 0, 0, 0);
    for (int a = 0; a < 4; a++) {
        if (a >= C.na || !live) continue;
        const int k = k4[a];
        double3 vv = v0[a];
        vv.x += (xp[a].x - xu[a].x) * omm::IC.inv_dt; vv.y += (xp[a].y - xu[a].y) * omm::IC.inv_dt; vv.z += (xp[a].z - xu[a].z) * omm::IC.inv_dt;
        P p = pq[a];   // (its w - the charge - as it was)
        if (corr) {
            const float fx = (float)xp[a].x, fy = (float)xp[a].y, fz = (float)xp[a].z;
            p.x = fx; p.y = fy; p.z = fz;
            corr[k] = make_float4((float)(xp[a].x - fx), (float)(xp[a].y - fy), (float)(xp[a].z - fz), 0.f);
        } else { p.x = xp[a].x; p.y = xp[a].y; p.z = xp[a].z; }
        posq[k] = p;
        velm[k] = make_double4(vv.x, vv.y, vv.z, vm[a].w);
        if (N.out) {   // (as ommIn: a position not finite or far from its reference is the reference, and *blown set)
            float3 e = make_float3((float)xp[a].x, (float)xp[a].y, (float)xp[a].z);
            const float4 r = nr[a];
            float dx = e.x - r.x, dy = e.y - r.y, dz = e.z - r.z;
            if (!(fabsf(e.x) < 1e6f && fabsf(e.y) < 1e6f && fabsf(e.z) < 1e6f) || !(dx * dx + dy * dy + dz * dz < N.far2)) { *N.blown = 1; e.x = r.x; e.y = r.y; e.z = r.z; dx = dy = dz = 0.f; }
            *(float3*)&N.out[ia[a]] = e;   // (its w, the charge, as it is)
            if (dx * dx + dy * dy + dz * dz > r.w * r.w) { const int m = atomicAdd(N.flags + 1, 1); if (m < N.cap) N.flags[2 + m] = ia[a]; else atomicOr(N.flags, 1); }
            const float ex = e.x - ns[a].x, ey = e.y - ns[a].y, ez = e.z - ns[a].z; drift = fmaxf(drift, ex * ex + ey * ey + ez * ez);
        }
        if (w[a] != 0) { const double ms = 1 / w[a]; pm.x += ms * vv.x; pm.y += ms * vv.y; pm.z += ms * vv.z; pm.w += ms; }
    }
    if (N.out) {
        for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
        if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(N.driftBits, __float_as_uint(sqrtf(drift)));
    }
    // the momentum after this step, for the next one's removal: a warp's sum into one of OMM_PBINS bins (ommMomentumBins
    // sums them) - a pass over every velocity at the start of each step was 24 us of Cellulose's 1256
    if (bins) {
        for (int o = 16; o; o >>= 1) { pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o); pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o); pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o); pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o); }
        if ((threadIdx.x & 31) == 0) { double4* q = bins + ((u >> 5) & (OMM_PBINS - 1)); atomicAdd(&q->x, pm.x); atomicAdd(&q->y, pm.y); atomicAdd(&q->z, pm.z); atomicAdd(&q->w, pm.w); }
    }
}
// OpenMM's propagateNoseHooverChain (noseHooverChain.cc), one chain over every atom: the kinetic energy (keBins, summed
// and zeroed here) into the chain's state and the velocities' scale for this step. Its arithmetic as OpenMM's, in
// double: the time step and the frequency through float, as its kernel takes them.
struct OmmChainConsts { int len, mts, nys, ndof; double w[7], kT; float dt, freq; };
// (exp of the chain's small arguments - a weight's share of a step times a bead's velocity - by its series, exact to
// double's rounding under 0.03: one thread runs the chain's ~300 exponentials between the step's two passes, and
// through exp() that was most of Nose-Hoover's cost over the Langevin step)
__device__ __forceinline__ double ommExpSmall(double x) {
    if (fabs(x) > 0.03) return exp(x);
    return 1 + x * (1 + x * (1.0 / 2) * (1 + x * (1.0 / 3) * (1 + x * (1.0 / 4) * (1 + x * (1.0 / 5) * (1 + x * (1.0 / 6) * (1 + x * (1.0 / 7) * (1 + x * (1.0 / 8))))))));
}
// (L, the chain's length, a template argument: with it known the beads stay in registers - 31 us to a few)
template <int L>
__global__ void ommChain(OmmChainConsts K, double* keBins, double* chain /* x, y a bead */, double* scaleOut) {
    __shared__ double sh[OMM_PBINS / 32];
    double e = keBins[threadIdx.x]; keBins[threadIdx.x] = 0;
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = e;
    __syncthreads();
    if (threadIdx.x) return;
    double ke = 0; for (int k = 0; k < OMM_PBINS / 32; k++) ke += sh[k];
    if (ke < 1e-8) return;
    // (the beads in registers, the masses as reciprocals: through the device's memory a bead at a time this one thread
    // took 31 us of a 147 us DHFR step)
    double mass[L], im[L], frc[L], X[L], Y[L], scale = 1;
#pragma unroll
    for (int b = 0; b < L; b++) { mass[b] = K.kT / ((double)K.freq * (double)K.freq); X[b] = chain[2 * b]; Y[b] = chain[2 * b + 1]; }
    mass[0] *= K.ndof;
#pragma unroll
    for (int b = 0; b < L; b++) im[b] = 1 / mass[b];
    const double KE2 = 2.0 * ke, tm = (double)K.dt / K.mts;
    frc[0] = (KE2 - K.ndof * K.kT) * im[0];
#pragma unroll
    for (int b = 0; b < L - 1; b++) frc[b + 1] = (mass[b] * Y[b] * Y[b] - K.kT) * im[b + 1];
    for (int m = 0; m < K.mts; m++)
        for (int y = 0; y < K.nys; y++) {
            const double wdt = K.w[y] * tm;
            Y[L - 1] += 0.5 * wdt * frc[L - 1];
#pragma unroll
            for (int b = L - 2; b >= 0; b--) { const double aa = ommExpSmall(-0.25 * wdt * Y[b + 1]); Y[b] = aa * (Y[b] * aa + 0.5 * wdt * frc[b]); }
            scale *= ommExpSmall(-wdt * Y[0]);
        #pragma unroll
    for (int b = 0; b < L; b++) X[b] += Y[b] * wdt;
            frc[0] = (scale * scale * KE2 - K.ndof * K.kT) * im[0];
        #pragma unroll
    for (int b = 0; b < L - 1; b++) {
                const double aa = ommExpSmall(-0.25 * wdt * Y[b + 1]);
                Y[b] = aa * (aa * Y[b] + 0.5 * wdt * frc[b]);
                frc[b + 1] = (mass[b] * Y[b] * Y[b] - K.kT) * im[b + 1];
            }
            Y[L - 1] += 0.5 * wdt * frc[L - 1];
        }
#pragma unroll
    for (int b = 0; b < L; b++) { chain[2 * b] = X[b]; chain[2 * b + 1] = Y[b]; }
    *scaleOut = scale;
}
// ---- constraint components past a water or an X-H star (AllBonds, HAngles): the whole step of such a component in one
// block, every pass of its constraints inside the kernel behind a barrier and repeated until the worst constraint is
// within the tolerance: no host in the loop (OpenMM's CCMA reads its convergence back each iteration: its solver was
// most of an AllBonds step, DHFR 372 ns/day over omm's force). The scheme is the unit kernel's (ommIntegrate): the kick,
// the velocities' constraints, half a drift, the thermostat, half a drift, the positions' constraints, the velocities
// corrected by what the constraints moved.
// A pass is CCMA's (Eastman & Pande 2010): the constraints' residuals r, the solution K r - K the host's inverse of the
// coupling matrix S B M^-1 B^T S at the reference angles, its small elements dropped - and each atom moved by its
// constraints' solutions along their directions B (the positions' at the step's start). The positions' first pass is
// LINCS's projection, the later ones its correction for the rotation.
// A block is one SM, and an SM reads about a cache line of device memory a cycle - a load whose 32 lanes are 32 lines
// is 32 cycles. So (every vector in device memory, a record a constraint: 115,000 lines a pass, 1.1 ms a step on DHFR)
// - what a pass gathers - the atoms' corrections, the residuals, the constraints' corrections - is in the block's
//   shared memory, in float (corrections of 1e-3 nm to 1e-10: the positions and velocities they are added to stay
//   double);
// - what a pass reads of a constraint or an atom is an array a field, a warp's lanes side by side in it (thread t
//   has the constraints t, t + 1024, ...: 32 consecutive ones a warp);
// - K a warp's 32 rows at a time, element q of the 32 side by side (a line: the constraint's place and the value in 16
//   bits each), the rows padded to the longest of the 32 (the host numbers a component's constraints by their rows'
//   lengths: little padding) and to a multiple of 4, the 4 loaded together; an atom's constraints the same way (the
//   atoms numbered by how many they have, in the shared arrays - in the device's, they keep the system's order, as the
//   context's arrays have them: perm between the two);
// - where the constraints need their atoms' positions or velocities in double (the directions, the velocities along
//   them, the differences after the drift), the atoms put them in the shared memory first, over the three arrays.
struct OmmBig {
    int ncomp, maxA, maxC; float kScale;
    const int *aOff, *cOff /* a component's first atom and constraint (multiples of 32), */, *aCnt, *cCnt /* and their numbers */, *atom, *aiOff, *aiDeg /* a group of 32 atoms (shared order): its constraints' start, their number */, *aInc /* constraint << 1 | end */, *kOff, *kLen /* a group of 32 constraints */;
    const unsigned *kE;   // place | value << 16 (in kScale)
    const unsigned short *cA, *cB, *perm; const float *cS, *cInvD, *aWf /* shared order */; const double *cD, *aW;
    float *cBv, *cPrev; double *cRV, *cDU;   // the step's, a constraint: its direction (3 arrays), its last pass's solution, B.(v_a - v_b) before the corrections, x_a - x_b before them (3 arrays)
    size_t NC; double *X, *V;   // 3 an atom
    int* flag; int maxIt; float tol;
};
constexpr int OMM_BIGT = 1024;
template <typename P>
__global__ void __launch_bounds__(OMM_BIGT) ommBigStep(OmmBig G, const int* internal, P* posq, float4* corr, double4* velm, const long long* force, int padded,
                                                       const unsigned long long* stepPtr, int stepOffset, double4* mom, const long long* ctxStep, int cmFreq, double4* bins,
                                                       int phase = 0, const double* scalePtr = nullptr, double* keBins = nullptr, omm::StepArgs A = omm::StepArgs{}) {
    // (A.x: omm-md's loop's arrays, not OpenMM's - ommNatOut)
    // (phase: ommIntegrate's - 0 the whole Langevin step; Nose-Hoover's 1, to the velocities' constraints, their kinetic
    // energy into keBins for the chain, and 2, the rest from those velocities (kept in V, the positions in X, the
    // directions in cBv) scaled by *scalePtr)
    extern __shared__ double shd[];
    __shared__ float shm[OMM_BIGT / 32];
    float *u = (float*)shd, *r = u + 3 * G.maxA, *f = r + G.maxC;   // an atom's correction (3), a constraint's residual, a constraint's correction S sol B (3; one more, zero)
    const int m = blockIdx.x, t = threadIdx.x, lane = t & 31, a0 = G.aOff[m], na = G.aCnt[m], c0 = G.cOff[m], nc = G.cCnt[m];
    double *X = G.X + 3 * (size_t)a0, *V = G.V + 3 * (size_t)a0; const double* W = G.aW + a0; const unsigned short* perm = G.perm + a0; const float* Wf = G.aWf + a0;
    const unsigned short *cA = G.cA + c0, *cB = G.cB + c0; const float *cS = G.cS + c0, *cInvD = G.cInvD + c0; const double* cD = G.cD + c0;
    float *bx = G.cBv + c0, *by = bx + G.NC, *bz = by + G.NC; double *cRV = G.cRV + c0, *dux = G.cDU + c0, *duy = dux + G.NC, *duz = duy + G.NC;
    auto blockMax = [&](float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                                   if (lane == 0) shm[t >> 5] = v; __syncthreads(); float q = 0; for (int k = 0; k < OMM_BIGT / 32; k++) q = fmaxf(q, shm[k]); __syncthreads(); return q; };
    auto zero = [&]() { for (int i = t; i < na; i += OMM_BIGT) u[3 * i] = u[3 * i + 1] = u[3 * i + 2] = 0; if (t < 3) f[3 * nc + t] = 0; __syncthreads(); };
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) {
        const long long ts = *ctxStep + stepOffset;
        if (ts % cmFreq == 0) { const double4 mm = mom[(ts / cmFreq) & 1]; if (mm.w != 0) vcm = make_double3(mm.x / mm.w, mm.y / mm.w, mm.z / mm.w); }
    }
    const unsigned long long st = *stepPtr + stepOffset + 1; const double scale = 1.0 / 4294967296.0, hdt = 0.5 * omm::IC.dt;
    if (A.x) vcm = make_double3(A.Pprev[0] * A.invM, A.Pprev[1] * A.invM, A.Pprev[2] * A.invM);
    if (phase != 2) {
    // the atoms in: positions, the kick
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i]; double x, y, z, vx, vy, vz;
        if (A.x) {
            const double3 xx = A.x[at], vv = A.v[at]; double4 fa; if (A.fD) fa = A.fD[at]; else { const float4 q_ = A.f[at]; fa = make_double4(q_.x, q_.y, q_.z, 0); } double fb[3];
            if (A.fslotD) { const double4 h = A.fslotD[A.slotOf[at]]; fb[0] = h.x; fb[1] = h.y; fb[2] = h.z; } else { const float4 h = A.fslot[A.slotOf[at]]; fb[0] = h.x; fb[1] = h.y; fb[2] = h.z; }
            x = xx.x; y = xx.y; z = xx.z; vx = vv.x; vy = vv.y; vz = vv.z;
            if (w != 0) { vx += omm::IC.dt * ((double)fa.x + fb[0]) * w - vcm.x; vy += omm::IC.dt * ((double)fa.y + fb[1]) * w - vcm.y; vz += omm::IC.dt * ((double)fa.z + fb[2]) * w - vcm.z; }
        } else {
        const int k = internal[at]; const P p = posq[k]; const double4 v = velm[k];
        x = p.x; y = p.y; z = p.z; if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
        vx = v.x; vy = v.y; vz = v.z;
        if (w != 0) { vx += omm::IC.dt * (force[k] * scale) * w - vcm.x; vy += omm::IC.dt * (force[k + padded] * scale) * w - vcm.y; vz += omm::IC.dt * (force[k + 2 * padded] * scale) * w - vcm.z; }
        }
        X[3 * i] = x; X[3 * i + 1] = y; X[3 * i + 2] = z; V[3 * i] = vx; V[3 * i + 1] = vy; V[3 * i + 2] = vz;
        shd[3 * li] = x; shd[3 * li + 1] = y; shd[3 * li + 2] = z;
    }
    __syncthreads();
    for (int c = t; c < nc; c += OMM_BIGT) {   // the constraints' directions, from the positions as they are (constrained)
        const int a = cA[c], b = cB[c];
        const double dx = shd[3 * a] - shd[3 * b], dy = shd[3 * a + 1] - shd[3 * b + 1], dz = shd[3 * a + 2] - shd[3 * b + 2], ir = rsqrt(dx * dx + dy * dy + dz * dz);
        bx[c] = (float)(dx * ir); by[c] = (float)(dy * ir); bz[c] = (float)(dz * ir);
        dux[c] = dx * ir; duy[c] = dy * ir; duz[c] = dz * ir;   // (in double until the velocities along them are taken)
    }
    __syncthreads();
    for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i]; shd[3 * li] = V[3 * i]; shd[3 * li + 1] = V[3 * i + 1]; shd[3 * li + 2] = V[3 * i + 2]; }
    __syncthreads();
    for (int c = t; c < nc; c += OMM_BIGT) {
        const int a = cA[c], b = cB[c];
        cRV[c] = dux[c] * (shd[3 * a] - shd[3 * b]) + duy[c] * (shd[3 * a + 1] - shd[3 * b + 1]) + duz[c] * (shd[3 * a + 2] - shd[3 * b + 2]);
    }
    __syncthreads();
    zero();
    }
    // the residuals r in: each constraint's correction S (K r) B, then each atom moved by its constraints'. After a
    // solve's first pass, a little of the pass before is added (a second-order iteration: for K M within 0.22 of the
    // identity, as the later passes' factor says it is, 0.012 - measured: 0.012 a third of a pass less for the
    // velocities and a sixth for the positions, 0.02 and 0.03 no better than none, a longer or shorter step worse)
    auto pass = [&](bool first) {
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int g = (c0 + c) >> 5, len = G.kLen[g]; const unsigned* E = G.kE + (size_t)G.kOff[g] + lane;
            float sol = 0;
            for (int q = 0; q < len; q += 4) {
                unsigned e[4];
#pragma unroll
                for (int k = 0; k < 4; k++) e[k] = E[(q + k) * 32];
#pragma unroll
                for (int k = 0; k < 4; k++) sol += (float)((int)e[k] >> 16) * r[e[k] & 0xffffu];
            }
            sol *= G.kScale; if (!first) sol += 0.012f * G.cPrev[c0 + c];
            G.cPrev[c0 + c] = sol; sol *= cS[c];
            f[3 * c] = sol * bx[c]; f[3 * c + 1] = sol * by[c]; f[3 * c + 2] = sol * bz[c];
        }
        __syncthreads();
        for (int i = t; i < na; i += OMM_BIGT) {
            const int g = (a0 + i) >> 5, dg = G.aiDeg[g]; const int* I = G.aInc + (size_t)G.aiOff[g] + lane;
            float dx = 0, dy = 0, dz = 0;
            for (int q = 0; q < dg; q++) {
                const int e = I[q * 32], c = e >> 1; const float sg = (e & 1) ? 1.f : -1.f;
                dx += sg * f[3 * c]; dy += sg * f[3 * c + 1]; dz += sg * f[3 * c + 2];
            }
            const float w = Wf[i]; u[3 * i] += w * dx; u[3 * i + 1] += w * dy; u[3 * i + 2] += w * dz;
        }
        __syncthreads();
    };
    // A tolerance under 1e-6: once the worst constraint is within 1e-5, the corrections so far are added to the double
    // they correct and start again from zero - a float correction's own rounding (6e-8 of it) was where a tolerance
    // of 1e-8 stopped converging
    const bool tight = G.tol < 1e-6f; bool failed = false, rebased = false;
    if (phase != 2) {
    // the velocities' constraints: B . (v_a - v_b) = 0, to the tolerance as a length over a step
    for (int it = 0;; it++) {
        float worst = 0;
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int a = cA[c], b = cB[c];
            const double rv = cRV[c] + (double)(bx[c] * (u[3 * a] - u[3 * b]) + by[c] * (u[3 * a + 1] - u[3 * b + 1]) + bz[c] * (u[3 * a + 2] - u[3 * b + 2]));
            r[c] = (float)(cS[c] * rv); worst = fmaxf(worst, (float)(fabs(rv) * omm::IC.dt) * cInvD[c]);
        }
        worst = blockMax(worst);
        if (worst < G.tol) break;
        if (it == G.maxIt) { failed = true; break; }
        if (tight && !rebased && worst < 1e-5f) {
            rebased = true;
            for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i]; V[3 * i] += u[3 * li]; V[3 * i + 1] += u[3 * li + 1]; V[3 * i + 2] += u[3 * li + 2]; }
            __syncthreads();
            for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i]; shd[3 * li] = V[3 * i]; shd[3 * li + 1] = V[3 * i + 1]; shd[3 * li + 2] = V[3 * i + 2]; }
            __syncthreads();
            for (int c = t; c < nc; c += OMM_BIGT) { const int a = cA[c], b = cB[c]; cRV[c] = dux[c] * (shd[3 * a] - shd[3 * b]) + duy[c] * (shd[3 * a + 1] - shd[3 * b + 1]) + duz[c] * (shd[3 * a + 2] - shd[3 * b + 2]); }
            __syncthreads();
            zero(); it--; continue;
        }
        pass(it == 0);
    }
    rebased = false;
    // the velocities corrected; half a drift, the thermostat, half a drift
    for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i]; V[3 * i] += u[3 * li]; V[3 * i + 1] += u[3 * li + 1]; V[3 * i + 2] += u[3 * li + 2]; }
    __syncthreads();
    }
    if (phase == 1) {   // (Nose-Hoover: the constrained velocities' kinetic energy to the chain; the rest of the step is phase 2's)
        double e = 0;
        for (int i = t; i < na; i += OMM_BIGT) { const double w = W[i]; if (w != 0) e += 0.5 * (V[3 * i] * V[3 * i] + V[3 * i + 1] * V[3 * i + 1] + V[3 * i + 2] * V[3 * i + 2]) / w; }
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) atomicAdd(keBins + ((m * 8 + (t >> 5)) & (OMM_PBINS - 1)), e);
        if (failed && t == 0) *G.flag = 1;
        return;
    }
    const double oa = phase == 2 ? *scalePtr : omm::IC.a, ob2 = phase == 2 ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i];
        double x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2], vx = V[3 * i], vy = V[3 * i + 1], vz = V[3 * i + 2];
        if (w != 0) {
            x += vx * hdt; y += vy * hdt; z += vz * hdt;
            const double3 gn = ob2 != 0 ? omm::gauss3(omm::IC.seed, at, st) : make_double3(0, 0, 0); const double b = sqrt(ob2 * w);
            vx = oa * vx + b * gn.x; vy = oa * vy + b * gn.y; vz = oa * vz + b * gn.z;
            x += vx * hdt; y += vy * hdt; z += vz * hdt;
        }
        X[3 * i] = x; X[3 * i + 1] = y; X[3 * i + 2] = z; V[3 * i] = vx; V[3 * i + 1] = vy; V[3 * i + 2] = vz;
        shd[3 * li] = x; shd[3 * li + 1] = y; shd[3 * li + 2] = z;
    }
    __syncthreads();
    for (int c = t; c < nc; c += OMM_BIGT) { const int a = cA[c], b = cB[c]; dux[c] = shd[3 * a] - shd[3 * b]; duy[c] = shd[3 * a + 1] - shd[3 * b + 1]; duz[c] = shd[3 * a + 2] - shd[3 * b + 2]; }
    __syncthreads();
    zero();
    // the positions' constraints
    for (int it = 0;; it++) {
        float worst = 0;
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int a = cA[c], b = cB[c]; const double d = cD[c];
            const double dx = dux[c] + (double)(u[3 * a] - u[3 * b]), dy = duy[c] + (double)(u[3 * a + 1] - u[3 * b + 1]), dz = duz[c] + (double)(u[3 * a + 2] - u[3 * b + 2]);
            if (it == 0) { r[c] = (float)(cS[c] * (bx[c] * dx + by[c] * dy + bz[c] * dz - d)); worst = 1.f; }
            else { const double l2 = dx * dx + dy * dy + dz * dz, p2 = 2 * d * d - l2; r[c] = (float)(cS[c] * (d - (p2 > 0 ? sqrt(p2) : 0.0))); worst = fmaxf(worst, (float)fabs(sqrt(l2) - d) * cInvD[c]); }
        }
        worst = blockMax(worst);
        if (worst < G.tol) break;
        if (it == G.maxIt) { failed = true; break; }
        if (tight && !rebased && worst < 1e-5f) {   // (and the velocities take what the constraints moved so far)
            rebased = true;
            for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i];
#pragma unroll
                for (int k = 0; k < 3; k++) { X[3 * i + k] += u[3 * li + k]; V[3 * i + k] += u[3 * li + k] * omm::IC.inv_dt; } }
            __syncthreads();
            for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i]; shd[3 * li] = X[3 * i]; shd[3 * li + 1] = X[3 * i + 1]; shd[3 * li + 2] = X[3 * i + 2]; }
            __syncthreads();
            for (int c = t; c < nc; c += OMM_BIGT) { const int a = cA[c], b = cB[c]; dux[c] = shd[3 * a] - shd[3 * b]; duy[c] = shd[3 * a + 1] - shd[3 * b + 1]; duz[c] = shd[3 * a + 2] - shd[3 * b + 2]; }
            __syncthreads();
            zero(); continue;
        }
        pass(it == 0);
    }
    if (failed && t == 0) *G.flag = 1;
    // out: the velocities corrected by what the constraints moved, the positions, the momentum for the next removal
    double4 pm = make_double4(0, 0, 0, 0); float drift = 0.f;
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i];
        const double x = X[3 * i] + u[3 * li], y = X[3 * i + 1] + u[3 * li + 1], z = X[3 * i + 2] + u[3 * li + 2];
        const double vx = V[3 * i] + u[3 * li] * omm::IC.inv_dt, vy = V[3 * i + 1] + u[3 * li + 1] * omm::IC.inv_dt, vz = V[3 * i + 2] + u[3 * li + 2] * omm::IC.inv_dt;
        if (A.x) { A.x[at] = make_double3(x, y, z); A.v[at] = make_double3(vx, vy, vz); drift = fmaxf(drift, ommNatOut(A, at, x, y, z)); }
        else {
        const int k = internal[at];
        P p = posq[k];
        if (corr) { const float fx = (float)x, fy = (float)y, fz = (float)z; p.x = fx; p.y = fy; p.z = fz; corr[k] = make_float4((float)(x - fx), (float)(y - fy), (float)(z - fz), 0.f); }
        else { p.x = x; p.y = y; p.z = z; }
        posq[k] = p; velm[k] = make_double4(vx, vy, vz, velm[k].w);
        }
        if (w != 0) { const double ms = 1 / w; pm.x += ms * vx; pm.y += ms * vy; pm.z += ms * vz; pm.w += ms; }
    }
    if (A.x) ommNatReduce(A, drift, pm.x, pm.y, pm.z, m * 8 + (t >> 5));
    if (bins) {
        for (int o = 16; o; o >>= 1) { pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o); pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o); pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o); pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o); }
        if (lane == 0) { double4* q = bins + ((m * 8 + (t >> 5)) & (OMM_PBINS - 1)); atomicAdd(&q->x, pm.x); atomicAdd(&q->y, pm.y); atomicAdd(&q->z, pm.z); atomicAdd(&q->w, pm.w); }
    }
}
// ---- the same step for a component too large for a block's shared memory (a chain past ~370 residues under
// AllBonds), or asked for: each loop of the block kernel a kernel of its own over every SM, a kernel's end the barrier.
// The vectors are in device memory - gathers spread over a hundred SMs, not one - and kept a constraint, not an atom:
// its multiplier lam (the passes' solutions summed) and F = S lam B, an atom's correction w sum(+-F) gathered where it
// is wanted (in double: no float correction to fold back for a tight tolerance). A graph has no branch, so a solve is
// P residual-and-pass pairs, each kernel returning at once when the solve is done (done: set by the pass kernel that
// finds the worst residual within the tolerance; a kernel that only returns is 1.3 us - with 24 pairs a solve they were
// 110 us a step, more than the passes), then ommGridTail for a solve that needs more. P is what the solves need: one
// more than a typical step's, raised when the tail runs in more than a step in ten (execute).
struct OmmGrid {
    int NA, NC, D, P[2] /* a solve's residual-and-pass pairs in a graph (the velocities', the positions') */; float tol;
    const int *atom, *aInc /* [q * NA + atom]: constraint << 1 | end, -1 past its last */, *cA, *cB, *nbOff, *nbLen, *nbJ /* a group of 32 constraints: the constraints at its two atoms */, *kOff, *kLen, *kJ;
    const float *nbC /* +-w: x_a - x_b's correction is sum nbC F[nbJ] */, *kV, *cS, *cInvD; const double *cD, *aW;
    double *X, *V /* 3 an atom */, *B /* 3 arrays */, *rv, *du /* 3 arrays */, *lam, *F /* 3 a constraint */; float *r, *prev;
    int *worst /* [phase][pass]: the worst residual's bits */, *done /* [phase] */, *tail /* [phase]: the solves that ran past their pairs */, *flag;
};
constexpr int OMM_GRIDW = 64;
__device__ __forceinline__ double3 ommGridU(const OmmGrid& G, int i) {
    double x = 0, y = 0, z = 0;
    for (int q = 0; q < G.D; q++) { const int e = G.aInc[(size_t)q * G.NA + i]; if (e < 0) continue; const int c = e >> 1; const double sg = (e & 1) ? 1.0 : -1.0; x += sg * G.F[3 * c]; y += sg * G.F[3 * c + 1]; z += sg * G.F[3 * c + 2]; }
    const double w = G.aW[i]; return make_double3(w * x, w * y, w * z);
}
template <typename P>
__global__ void ommGridIn(OmmGrid G, const int* internal, const P* posq, const float4* corr, const double4* velm, const long long* force, int padded, const double4* mom, const long long* ctxStep, int stepOffset, int cmFreq, omm::StepArgs A = omm::StepArgs{}) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= G.NA) return;
    if (A.x) {   // (omm-md's loop's arrays)
        const int at = G.atom[i]; const double w = G.aW[i]; const double3 xx = A.x[at], vv = A.v[at]; double4 fa; if (A.fD) fa = A.fD[at]; else { const float4 q_ = A.f[at]; fa = make_double4(q_.x, q_.y, q_.z, 0); } double fb[3];
        if (A.fslotD) { const double4 h = A.fslotD[A.slotOf[at]]; fb[0] = h.x; fb[1] = h.y; fb[2] = h.z; } else { const float4 h = A.fslot[A.slotOf[at]]; fb[0] = h.x; fb[1] = h.y; fb[2] = h.z; }
        double vx = vv.x, vy = vv.y, vz = vv.z;
        if (w != 0) { vx += omm::IC.dt * ((double)fa.x + fb[0]) * w - A.Pprev[0] * A.invM; vy += omm::IC.dt * ((double)fa.y + fb[1]) * w - A.Pprev[1] * A.invM; vz += omm::IC.dt * ((double)fa.z + fb[2]) * w - A.Pprev[2] * A.invM; }
        G.X[3 * i] = xx.x; G.X[3 * i + 1] = xx.y; G.X[3 * i + 2] = xx.z; G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
        return;
    }
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) { const long long ts = *ctxStep + stepOffset; if (ts % cmFreq == 0) { const double4 mm = mom[(ts / cmFreq) & 1]; if (mm.w != 0) vcm = make_double3(mm.x / mm.w, mm.y / mm.w, mm.z / mm.w); } }
    const double scale = 1.0 / 4294967296.0; const int k = internal[G.atom[i]]; const double w = G.aW[i]; const P p = posq[k]; const double4 v = velm[k];
    double x = p.x, y = p.y, z = p.z; if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
    double vx = v.x, vy = v.y, vz = v.z;
    if (w != 0) { vx += omm::IC.dt * (force[k] * scale) * w - vcm.x; vy += omm::IC.dt * (force[k + padded] * scale) * w - vcm.y; vz += omm::IC.dt * (force[k + 2 * padded] * scale) * w - vcm.z; }
    G.X[3 * i] = x; G.X[3 * i + 1] = y; G.X[3 * i + 2] = z; G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
}
// phase 0: the directions and the velocities along them; 1: x_a - x_b after the drift. Both: the multipliers from zero
__global__ void ommGridStart(OmmGrid G, int phase) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < OMM_GRIDW) G.worst[phase * OMM_GRIDW + c] = 0;
    if (c == 0) G.done[phase] = 0;
    if (c >= G.NC) return;
    const int a = G.cA[c], b = G.cB[c]; const size_t N = G.NC;
    const double dx = G.X[3 * a] - G.X[3 * b], dy = G.X[3 * a + 1] - G.X[3 * b + 1], dz = G.X[3 * a + 2] - G.X[3 * b + 2];
    if (phase == 0) {
        const double ir = rsqrt(dx * dx + dy * dy + dz * dz), ex = dx * ir, ey = dy * ir, ez = dz * ir;
        G.B[c] = ex; G.B[N + c] = ey; G.B[2 * N + c] = ez;
        G.rv[c] = ex * (G.V[3 * a] - G.V[3 * b]) + ey * (G.V[3 * a + 1] - G.V[3 * b + 1]) + ez * (G.V[3 * a + 2] - G.V[3 * b + 2]);
    } else { G.du[c] = dx; G.du[N + c] = dy; G.du[2 * N + c] = dz; }
    G.lam[c] = 0; G.F[3 * c] = G.F[3 * c + 1] = G.F[3 * c + 2] = 0;
}
__device__ __forceinline__ float ommGridResOf(const OmmGrid& G, int phase, int pass, int c) {   // the constraint's residual into r; its size against the tolerance
    const int g = c >> 5, len = G.nbLen[g]; const size_t o = (size_t)G.nbOff[g] + (c & 31), N = G.NC;
    double ux = 0, uy = 0, uz = 0;   // what the constraints so far moved x_a - x_b (v_a - v_b) by
    for (int q = 0; q < len; q++) { const int j = G.nbJ[o + (size_t)q * 32]; const double cf = G.nbC[o + (size_t)q * 32]; ux += cf * G.F[3 * j]; uy += cf * G.F[3 * j + 1]; uz += cf * G.F[3 * j + 2]; }
    const double S = G.cS[c];
    if (phase == 0) { const double rv = G.rv[c] + G.B[c] * ux + G.B[N + c] * uy + G.B[2 * N + c] * uz; G.r[c] = (float)(S * rv); return (float)(fabs(rv) * omm::IC.dt) * G.cInvD[c]; }
    const double d = G.cD[c], dx = G.du[c] + ux, dy = G.du[N + c] + uy, dz = G.du[2 * N + c] + uz;
    if (pass == 0) { G.r[c] = (float)(S * (G.B[c] * dx + G.B[N + c] * dy + G.B[2 * N + c] * dz - d)); return 1.f; }
    const double l2 = dx * dx + dy * dy + dz * dz, p2 = 2 * d * d - l2; G.r[c] = (float)(S * (d - (p2 > 0 ? sqrt(p2) : 0.0))); return (float)fabs(sqrt(l2) - d) * G.cInvD[c];
}
__device__ __forceinline__ void ommGridPassOf(const OmmGrid& G, int pass, int c) {   // the constraint's solution K r, into its multiplier and F
    const int g = c >> 5, len = G.kLen[g]; const size_t o = (size_t)G.kOff[g] + (c & 31), N = G.NC;
    float sol = 0;
    for (int q = 0; q < len; q += 4) {
        int j[4]; float v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { j[k] = G.kJ[o + (size_t)(q + k) * 32]; v[k] = G.kV[o + (size_t)(q + k) * 32]; }
#pragma unroll
        for (int k = 0; k < 4; k++) sol += v[k] * G.r[j[k]];
    }
    if (pass) sol += 0.012f * G.prev[c];   // (the second-order pass: ommBigStep's)
    G.prev[c] = sol;
    const double lam = G.lam[c] + sol, sl = G.cS[c] * lam; G.lam[c] = lam;
    G.F[3 * c] = sl * G.B[c]; G.F[3 * c + 1] = sl * G.B[N + c]; G.F[3 * c + 2] = sl * G.B[2 * N + c];
}
__global__ void ommGridRes(OmmGrid G, int phase, int pass) {
    if (G.done[phase]) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x; float worst = c < G.NC ? ommGridResOf(G, phase, pass, c) : 0.f;
    for (int o = 16; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, o));
    if ((threadIdx.x & 31) == 0 && worst > 0) atomicMax(G.worst + phase * OMM_GRIDW + pass, __float_as_int(worst));
}
__global__ void ommGridPass(OmmGrid G, int phase, int pass) {
    if (G.done[phase]) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (__int_as_float(G.worst[phase * OMM_GRIDW + pass]) < G.tol) { if (c == 0) G.done[phase] = 1; return; }
    if (c < G.NC) ommGridPassOf(G, pass, c);
}
// after a solve's P pairs: done, or (a harder step than the pairs were captured for) the rest of the solve in this one
// block, pass after pass behind barriers - an SM's worth of gathers a pass, but no pass count a step can run out of
__global__ void __launch_bounds__(1024) ommGridTail(OmmGrid G, int phase) {
    __shared__ float shm[32];
    const int t = threadIdx.x, P = G.P[phase]; const bool solved = G.done[phase] || __int_as_float(G.worst[phase * OMM_GRIDW + P]) < G.tol;
    __syncthreads();
    if (solved) { if (t == 0) G.done[phase] = 1; return; }
    if (t == 0) G.tail[phase]++;
    for (int pass = P;; pass++) {
        for (int c = t; c < G.NC; c += 1024) ommGridPassOf(G, pass, c);
        __syncthreads();
        float worst = 0; for (int c = t; c < G.NC; c += 1024) worst = fmaxf(worst, ommGridResOf(G, phase, pass + 1, c));
        for (int o = 16; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, o));
        if ((t & 31) == 0) shm[t >> 5] = worst;
        __syncthreads(); worst = 0; for (int k = 0; k < 32; k++) worst = fmaxf(worst, shm[k]); __syncthreads();
        if (worst < G.tol) { if (t == 0) G.done[phase] = 1; break; }
        if (pass == P + 60) { if (t == 0) *G.flag = 1; break; }
    }
}
// Nose-Hoover: the velocities' constraints into V, their kinetic energy to the chain (ommGridMid then takes V as it is)
__global__ void ommGridKE(OmmGrid G, double* keBins) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (i < G.NA) {
        const double3 u = ommGridU(G, i); const double w = G.aW[i], vx = G.V[3 * i] + u.x, vy = G.V[3 * i + 1] + u.y, vz = G.V[3 * i + 2] + u.z;
        G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
        if (w != 0) e = 0.5 * (vx * vx + vy * vy + vz * vz) / w;
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(keBins + ((blockIdx.x * 8 + (threadIdx.x >> 5) + 5) & (OMM_PBINS - 1)), e);
}
__global__ void ommGridMid(OmmGrid G, const unsigned long long* stepPtr, int stepOffset, const double* scalePtr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.NA) return;
    const unsigned long long st = *stepPtr + stepOffset + 1; const double hdt = 0.5 * omm::IC.dt, w = G.aW[i];
    const double3 u = scalePtr ? make_double3(0, 0, 0) : ommGridU(G, i);   // (Nose-Hoover: ommGridKE added it)
    const double oa = scalePtr ? *scalePtr : omm::IC.a, ob2 = scalePtr ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    double x = G.X[3 * i], y = G.X[3 * i + 1], z = G.X[3 * i + 2], vx = G.V[3 * i] + u.x, vy = G.V[3 * i + 1] + u.y, vz = G.V[3 * i + 2] + u.z;
    if (w != 0) {
        x += vx * hdt; y += vy * hdt; z += vz * hdt;
        const double3 gn = ob2 != 0 ? omm::gauss3(omm::IC.seed, G.atom[i], st) : make_double3(0, 0, 0); const double b = sqrt(ob2 * w);
        vx = oa * vx + b * gn.x; vy = oa * vy + b * gn.y; vz = oa * vz + b * gn.z;
        x += vx * hdt; y += vy * hdt; z += vz * hdt;
    }
    G.X[3 * i] = x; G.X[3 * i + 1] = y; G.X[3 * i + 2] = z; G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
}
template <typename P>
__global__ void ommGridOut(OmmGrid G, const int* internal, P* posq, float4* corr, double4* velm, double4* bins, omm::StepArgs A = omm::StepArgs{}) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double4 pm = make_double4(0, 0, 0, 0); float drift = 0.f;
    if (i < G.NA) {
        const int at = G.atom[i]; const double w = G.aW[i]; const double3 u = ommGridU(G, i);
        const double x = G.X[3 * i] + u.x, y = G.X[3 * i + 1] + u.y, z = G.X[3 * i + 2] + u.z;
        const double vx = G.V[3 * i] + u.x * omm::IC.inv_dt, vy = G.V[3 * i + 1] + u.y * omm::IC.inv_dt, vz = G.V[3 * i + 2] + u.z * omm::IC.inv_dt;
        if (A.x) { A.x[at] = make_double3(x, y, z); A.v[at] = make_double3(vx, vy, vz); drift = ommNatOut(A, at, x, y, z); }
        else {
        const int k = internal[at];
        P p = posq[k];
        if (corr) { const float fx = (float)x, fy = (float)y, fz = (float)z; p.x = fx; p.y = fy; p.z = fz; corr[k] = make_float4((float)(x - fx), (float)(y - fy), (float)(z - fz), 0.f); }
        else { p.x = x; p.y = y; p.z = z; }
        posq[k] = p; velm[k] = make_double4(vx, vy, vz, velm[k].w);
        }
        if (w != 0) { const double ms = 1 / w; pm.x = ms * vx; pm.y = ms * vy; pm.z = ms * vz; pm.w = ms; }
    }
    if (A.x) ommNatReduce(A, drift, pm.x, pm.y, pm.z, blockIdx.x * 8 + (threadIdx.x >> 5) + 3);
    if (bins) {
        for (int o = 16; o; o >>= 1) { pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o); pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o); pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o); pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o); }
        if ((threadIdx.x & 31) == 0) { double4* q = bins + ((blockIdx.x * 8 + (threadIdx.x >> 5) + 3) & (OMM_PBINS - 1)); atomicAdd(&q->x, pm.x); atomicAdd(&q->y, pm.y); atomicAdd(&q->z, pm.z); atomicAdd(&q->w, pm.w); }
    }
}
// the kinetic energy from the half-step velocities (as OpenMM reports its LangevinMiddleIntegrator's)
__global__ void ommKinetic(int n, const double4* velm, double* ke) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (k < n) { const double4 v = velm[k]; if (v.w != 0) e = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) / v.w; }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(ke, e);
}

// ---- omm-md's loop inside the graphs (the kernel's Native): its state from OpenMM's arrays at a call's start, back at its end
// in: every atom's position (posq + its correction) and velocity into the loop's own arrays, system order; the engine's
// float position; the momentum into the bins the first step's gather sums (the centre-of-mass removal)
template <class P>
__global__ void ommNativeIn(int n, const int* internal, const P* posq, const float4* corr, const double4* velm, double3* x, double3* v, float4* out, double* Pbins, int* blown, double4* outD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double px = 0, py = 0, pz = 0;
    if (i < n) {
        const int k = internal[i]; const P p = posq[k]; const double4 u = velm[k];
        double3 r = make_double3((double)p.x, (double)p.y, (double)p.z); if (corr) { const float4 c = corr[k]; r.x += c.x; r.y += c.y; r.z += c.z; }
        x[i] = r; v[i] = make_double3(u.x, u.y, u.z);
        float3 e = make_float3((float)r.x, (float)r.y, (float)r.z);
        if (!(fabsf(e.x) < 1e6f && fabsf(e.y) < 1e6f && fabsf(e.z) < 1e6f)) { *blown = 1; e = make_float3(0.f, 0.f, 0.f); }
        *(float3*)&out[i] = e;   // (its w, the charge, as it is)
        if (outD) { double4* d = outD + i; const bool good = e.x == (float)r.x && e.y == (float)r.y && e.z == (float)r.z; d->x = good ? r.x : 0.0; d->y = good ? r.y : 0.0; d->z = good ? r.z : 0.0; }
        if (u.w != 0) { const double m = 1 / u.w; px = m * u.x; py = m * u.y; pz = m * u.z; }
    }
    for (int o = 16; o; o >>= 1) { px += __shfl_xor_sync(0xffffffffu, px, o); py += __shfl_xor_sync(0xffffffffu, py, o); pz += __shfl_xor_sync(0xffffffffu, pz, o); }
    if ((threadIdx.x & 31) == 0) { double* q = Pbins + 4 * ((i >> 5) & (omm::PBINS - 1)); atomicAdd(q, px); atomicAdd(q + 1, py); atomicAdd(q + 2, pz); }
}
__global__ void ommNativeOut(int n, const int* internal, const double3* x, const double3* v, float4* posq, float4* corr, double4* velm, double4* posD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const int k = internal[i]; const double3 r = x[i], u = v[i];
    if (posD) { double4* d = posD + k; d->x = r.x; d->y = r.y; d->z = r.z; double4* w = velm + k; w->x = u.x; w->y = u.y; w->z = u.z; return; }   // (a double context's arrays: positions in double, no correction)
    const float fx = (float)r.x, fy = (float)r.y, fz = (float)r.z;
    *(float3*)&posq[k] = make_float3(fx, fy, fz);
    corr[k] = make_float4((float)(r.x - fx), (float)(r.y - fy), (float)(r.z - fz), 0.f);
    double4* w = velm + k; w->x = u.x; w->y = u.y; w->z = u.z;
}
// virtual sites in omm-md's loop (OpenMM's TwoParticleAverageSite, ThreeParticleAverageSite, OutOfPlaneSite: kind 2, 3,
// 4): a site is no unit of the step kernel's. Before it, a site's force - the loop's and the engine's slot's - goes to
// its atoms (OpenMM's distribution); after it, the site is placed from their new positions, in double, and takes the
// list's bookkeeping the step kernel gives an atom (its drift from the list's references, an overflow atom or a relist)
struct OmmSite { int site, kind, p[3]; double w[3]; };
template <class F4>
__global__ void ommSiteForces(int ns, const OmmSite* __restrict__ sites, const double3* __restrict__ x, F4* f, const float4* __restrict__ fslot, const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmSite T = sites[i]; const F4 a = f[T.site]; double F[3]; typedef decltype(f->x) FT;
    if (fslotD) { const double4 h = fslotD[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; } else { const float4 h = fslot[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; }
    auto add = [&](int atom, double fx, double fy, double fz) { FT* q = &f[atom].x; atomicAdd(q, (FT)fx); atomicAdd(q + 1, (FT)fy); atomicAdd(q + 2, (FT)fz); };
    if (T.kind == 2) { add(T.p[0], T.w[0] * F[0], T.w[0] * F[1], T.w[0] * F[2]); add(T.p[1], T.w[1] * F[0], T.w[1] * F[1], T.w[1] * F[2]); return; }
    if (T.kind == 3) { for (int k = 0; k < 3; k++) add(T.p[k], T.w[k] * F[0], T.w[k] * F[1], T.w[k] * F[2]); return; }
    // (out of plane: p1 + w12 v12 + w13 v13 + wc v12 x v13 - atom 2 takes w12 F + wc v13 x F, atom 3 w13 F + wc F x v12, atom 1 the rest)
    const double3 p1 = x[T.p[0]], p2 = x[T.p[1]], p3 = x[T.p[2]]; const double w12 = T.w[0], w13 = T.w[1], wc = T.w[2];
    const double a12[3] = {p2.x - p1.x, p2.y - p1.y, p2.z - p1.z}, a13[3] = {p3.x - p1.x, p3.y - p1.y, p3.z - p1.z};
    const double f2[3] = {w12 * F[0] + wc * (a13[1] * F[2] - a13[2] * F[1]), w12 * F[1] + wc * (a13[2] * F[0] - a13[0] * F[2]), w12 * F[2] + wc * (a13[0] * F[1] - a13[1] * F[0])};
    const double f3[3] = {w13 * F[0] + wc * (F[1] * a12[2] - F[2] * a12[1]), w13 * F[1] + wc * (F[2] * a12[0] - F[0] * a12[2]), w13 * F[2] + wc * (F[0] * a12[1] - F[1] * a12[0])};
    add(T.p[1], f2[0], f2[1], f2[2]); add(T.p[2], f3[0], f3[1], f3[2]); add(T.p[0], F[0] - f2[0] - f3[0], F[1] - f2[1] - f3[1], F[2] - f2[2] - f3[2]);
}
__global__ void ommSitePlace(int ns, const OmmSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmSite T = sites[i]; const double3 p1 = A.x[T.p[0]], p2 = A.x[T.p[1]], p3 = A.x[T.p[T.kind > 2 ? 2 : 0]]; double3 p;
        if (T.kind == 2) p = make_double3(T.w[0] * p1.x + T.w[1] * p2.x, T.w[0] * p1.y + T.w[1] * p2.y, T.w[0] * p1.z + T.w[1] * p2.z);
        else if (T.kind == 3) p = make_double3(T.w[0] * p1.x + T.w[1] * p2.x + T.w[2] * p3.x, T.w[0] * p1.y + T.w[1] * p2.y + T.w[2] * p3.y, T.w[0] * p1.z + T.w[1] * p2.z + T.w[2] * p3.z);
        else {
            const double a[3] = {p2.x - p1.x, p2.y - p1.y, p2.z - p1.z}, b[3] = {p3.x - p1.x, p3.y - p1.y, p3.z - p1.z};
            p = make_double3(p1.x + T.w[0] * a[0] + T.w[1] * b[0] + T.w[2] * (a[1] * b[2] - a[2] * b[1]), p1.y + T.w[0] * a[1] + T.w[1] * b[1] + T.w[2] * (a[2] * b[0] - a[0] * b[2]),
                             p1.z + T.w[0] * a[2] + T.w[1] * b[2] + T.w[2] * (a[0] * b[1] - a[1] * b[0]));
        }
        A.x[T.site] = p; drift = ommNatOut(A, T.site, p.x, p.y, p.z);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// OpenMM's LocalCoordinatesSite (up to four atoms): O, X, Y weighted sums of the atoms; ex = X / |X|, ez = X x Y / |X x Y|,
// ey = ez x ex; the site O + lx ex + ly ey + lz ez. Its force F to the atoms (the site's virtual work): with
// A = lx F + ly F x ez and B = lz F + ly ex x F, C = (B - ez (ez.B)) / |X x Y|: the gradient by X is
// (A - ex (ex.A)) / |X| + Y x C, by Y is C x X, by O is F - each atom its weights' share
struct OmmLocalSite { int site, np, p[4]; double wo[4], wx[4], wy[4], l[3]; };
struct OmmLocalFrame { double O[3], X[3], Y[3], ex[3], ey[3], ez[3], nX, nZ; };
__device__ __forceinline__ void omm3cross(const double* a, const double* b, double* c) { c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0]; }
__device__ __forceinline__ OmmLocalFrame ommLocalFrame(const OmmLocalSite& T, const double3* x) {
    OmmLocalFrame R{};
    for (int k = 0; k < T.np; k++) { const double3 q = x[T.p[k]]; const double v[3] = {q.x, q.y, q.z}; for (int d = 0; d < 3; d++) { R.O[d] += T.wo[k] * v[d]; R.X[d] += T.wx[k] * v[d]; R.Y[d] += T.wy[k] * v[d]; } }
    double Z[3]; omm3cross(R.X, R.Y, Z);
    R.nX = sqrt(R.X[0] * R.X[0] + R.X[1] * R.X[1] + R.X[2] * R.X[2]); R.nZ = sqrt(Z[0] * Z[0] + Z[1] * Z[1] + Z[2] * Z[2]);
    const double ix = R.nX > 0 ? 1 / R.nX : 0, iz = R.nZ > 0 ? 1 / R.nZ : 0;
    for (int d = 0; d < 3; d++) { R.ex[d] = R.X[d] * ix; R.ez[d] = Z[d] * iz; }
    omm3cross(R.ez, R.ex, R.ey);
    return R;
}
template <class F4>
__global__ void ommLocalForces(int ns, const OmmLocalSite* __restrict__ sites, const double3* __restrict__ x, F4* f, const float4* __restrict__ fslot, const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmLocalSite T = sites[i]; const F4 a = f[T.site]; double F[3]; typedef decltype(f->x) FT;
    if (fslotD) { const double4 h = fslotD[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; } else { const float4 h = fslot[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; }
    const OmmLocalFrame R = ommLocalFrame(T, x);
    double Fz[3], xF[3], A[3], B[3], C[3], GX[3], GY[3], YC[3];
    omm3cross(F, R.ez, Fz); omm3cross(R.ex, F, xF);
    for (int d = 0; d < 3; d++) { A[d] = T.l[0] * F[d] + T.l[1] * Fz[d]; B[d] = T.l[2] * F[d] + T.l[1] * xF[d]; }
    const double eA = R.ex[0] * A[0] + R.ex[1] * A[1] + R.ex[2] * A[2], eB = R.ez[0] * B[0] + R.ez[1] * B[1] + R.ez[2] * B[2];
    const double ix = R.nX > 0 ? 1 / R.nX : 0, iz = R.nZ > 0 ? 1 / R.nZ : 0;
    for (int d = 0; d < 3; d++) C[d] = (B[d] - R.ez[d] * eB) * iz;
    omm3cross(R.Y, C, YC); omm3cross(C, R.X, GY);
    for (int d = 0; d < 3; d++) GX[d] = (A[d] - R.ex[d] * eA) * ix + YC[d];
    for (int k = 0; k < T.np; k++) {
        FT* q = &f[T.p[k]].x;
        for (int d = 0; d < 3; d++) atomicAdd(q + d, (FT)(T.wo[k] * F[d] + T.wx[k] * GX[d] + T.wy[k] * GY[d]));
    }
}
__global__ void ommLocalPlace(int ns, const OmmLocalSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmLocalSite T = sites[i]; const OmmLocalFrame R = ommLocalFrame(T, A.x); double p[3];
        for (int d = 0; d < 3; d++) p[d] = R.O[d] + T.l[0] * R.ex[d] + T.l[1] * R.ey[d] + T.l[2] * R.ez[d];
        A.x[T.site] = make_double3(p[0], p[1], p[2]); drift = ommNatOut(A, T.site, p[0], p[1], p[2]);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// OpenMM's SymmetrySite: the site R p + t of one atom - in the box's fractional coordinates where it says so (the box
// the step kernel's, IC: its diagonal and b_x, c_x, c_y). Its force to the atom by the transpose: R^T F, or with the box
// B^-T R^T B^T F
struct OmmSymSite { int site, p, box, pad; double R[9], t[3]; };
template <class F4>
__global__ void ommSymForces(int ns, const OmmSymSite* __restrict__ sites, F4* f, const float4* __restrict__ fslot, const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmSymSite T = sites[i]; const F4 a = f[T.site]; double F[3], u[3], v[3], g[3]; typedef decltype(f->x) FT;
    if (fslotD) { const double4 h = fslotD[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; } else { const float4 h = fslot[slotOf[T.site]]; F[0] = (double)a.x + h.x; F[1] = (double)a.y + h.y; F[2] = (double)a.z + h.z; }
    const double ax = omm::IC.L[0], by = omm::IC.L[1], cz = omm::IC.L[2], bx = omm::IC.off[0], cx = omm::IC.off[1], cy = omm::IC.off[2];
    if (T.box) { u[0] = ax * F[0]; u[1] = bx * F[0] + by * F[1]; u[2] = cx * F[0] + cy * F[1] + cz * F[2]; } else { u[0] = F[0]; u[1] = F[1]; u[2] = F[2]; }
    for (int d = 0; d < 3; d++) v[d] = T.R[d] * u[0] + T.R[3 + d] * u[1] + T.R[6 + d] * u[2];   // R^T u
    if (T.box) { g[0] = v[0] / ax; g[1] = (v[1] - bx * g[0]) / by; g[2] = (v[2] - cx * g[0] - cy * g[1]) / cz; } else { g[0] = v[0]; g[1] = v[1]; g[2] = v[2]; }
    FT* q = &f[T.p].x; atomicAdd(q, (FT)g[0]); atomicAdd(q + 1, (FT)g[1]); atomicAdd(q + 2, (FT)g[2]);
}
__global__ void ommSymPlace(int ns, const OmmSymSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmSymSite T = sites[i]; const double3 q = A.x[T.p]; double r[3] = {q.x, q.y, q.z}, o[3];
        const double ax = omm::IC.L[0], by = omm::IC.L[1], cz = omm::IC.L[2], bx = omm::IC.off[0], cx = omm::IC.off[1], cy = omm::IC.off[2];
        if (T.box) { const double fz = r[2] / cz, fy = (r[1] - fz * cy) / by, fx = (r[0] - fy * bx - fz * cx) / ax; r[0] = fx; r[1] = fy; r[2] = fz; }
        for (int d = 0; d < 3; d++) o[d] = T.R[3 * d] * r[0] + T.R[3 * d + 1] * r[1] + T.R[3 * d + 2] * r[2] + T.t[d];
        if (T.box) { const double fx = o[0], fy = o[1], fz = o[2]; o[0] = fx * ax + fy * bx + fz * cx; o[1] = fy * by + fz * cy; o[2] = fz * cz; }
        A.x[T.site] = make_double3(o[0], o[1], o[2]); drift = ommNatOut(A, T.site, o[0], o[1], o[2]);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// CustomCentroidBondForce in omm-md's loop: the groups' centres (each atom's normalised weight; the entries group by
// group, a warp's runs of one group summed in the warp - ommBaroCentresSorted's way), the bonds' expression over the
// centres as a CustomCompoundBondForce's over atoms (the same kernel, the centres its positions), and each group's
// force back to its atoms by their weights
template <typename P>
__global__ void ommGroupCentres(int nE, const P* __restrict__ x, const int* __restrict__ eAtom, const int* __restrict__ eGroup, const double* __restrict__ eW, double* sum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    int m = -1; double px = 0, py = 0, pz = 0;
    if (i < nE) { m = eGroup[i]; const P p = x[eAtom[i]]; const double w = eW[i]; px = w * p.x; py = w * p.y; pz = w * p.z; }
    for (int o = 1; o < 32; o <<= 1) {
        const double tx = __shfl_up_sync(0xffffffffu, px, o), ty = __shfl_up_sync(0xffffffffu, py, o), tz = __shfl_up_sync(0xffffffffu, pz, o);
        if (lane >= o) { px += tx; py += ty; pz += tz; }
    }
    const int before = __shfl_up_sync(0xffffffffu, m, 1), after = __shfl_down_sync(0xffffffffu, m, 1);
    const unsigned starts = __ballot_sync(0xffffffffu, lane == 0 || before != m);
    const int first = 31 - __clz(starts & (0xffffffffu >> (31 - lane)));
    double bx = __shfl_sync(0xffffffffu, px, first > 0 ? first - 1 : 0), by = __shfl_sync(0xffffffffu, py, first > 0 ? first - 1 : 0), bz = __shfl_sync(0xffffffffu, pz, first > 0 ? first - 1 : 0);
    if (first == 0) bx = by = bz = 0;
    if (m >= 0 && (lane == 31 || after != m)) { atomicAdd(&sum[3 * m], px - bx); atomicAdd(&sum[3 * m + 1], py - by); atomicAdd(&sum[3 * m + 2], pz - bz); }
}
template <class P4>
__global__ void ommGroupPos(int ng, double* sum, P4* gPos, P4* gF) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= ng) return; typedef decltype(gPos->x) T;
    P4 p; p.x = (T)sum[3 * g]; p.y = (T)sum[3 * g + 1]; p.z = (T)sum[3 * g + 2]; p.w = 0; gPos[g] = p; sum[3 * g] = sum[3 * g + 1] = sum[3 * g + 2] = 0; p.x = p.y = p.z = 0; gF[g] = p;
}
template <class F4>
__global__ void ommGroupSpread(int nE, const int* __restrict__ eAtom, const int* __restrict__ eGroup, const double* __restrict__ eW, const F4* __restrict__ gF, F4* f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nE) return; typedef decltype(f->x) T;
    const F4 F = gF[eGroup[i]]; const double w = eW[i]; auto* q = &f[eAtom[i]].x;
    atomicAdd(q, (T)(w * F.x)); atomicAdd(q + 1, (T)(w * F.y)); atomicAdd(q + 2, (T)(w * F.z));
}
// RMSDForce in omm-md's loop (OpenMM's own solves its rotation on the host): the listed atoms' sums - their positions,
// positions x reference (the reference centred), |x|^2 - a warp's summed in the warp; then one thread: the centre, Horn's
// 4x4 matrix from the correlation, its largest eigenvalue and vector by Jacobi rotations (in double), the rotation U of
// the reference onto the atoms, RMSD = sqrt((sum |x - c|^2 + sum |r|^2 - 2 lambda) / N); then each atom's force
// -(x - c - U r) / (N RMSD), scaled where it is a CustomCVForce's variable. out: U (9), c (3), 1 / (N RMSD), RMSD
template <class P4>
__global__ void ommRmsdSums(int np, const int* __restrict__ atom, const double* __restrict__ ref, const P4* __restrict__ pos, double* sums) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double v[13];
#pragma unroll
    for (int k = 0; k < 13; k++) v[k] = 0;
    if (i < np) {
        const P4 p = pos[atom[i]]; const double x[3] = {p.x, p.y, p.z}, r[3] = {ref[3 * i], ref[3 * i + 1], ref[3 * i + 2]};
#pragma unroll
        for (int a = 0; a < 3; a++) { v[a] = x[a]; for (int b = 0; b < 3; b++) v[3 + 3 * a + b] = x[a] * r[b]; }
        v[12] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    }
#pragma unroll
    for (int k = 0; k < 13; k++) { for (int o = 16; o; o >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o); if ((threadIdx.x & 31) == 0 && v[k] != 0) atomicAdd(sums + k, v[k]); }
}
__global__ void ommRmsdSolve(int np, double refNorm, double* sums, double* out, double* eOut) {
    double c[3], X[3][3]; const double invN = 1.0 / np;
    for (int a = 0; a < 3; a++) { c[a] = sums[a] * invN; for (int b = 0; b < 3; b++) X[a][b] = sums[3 + 3 * a + b]; }   // (X_ab = sum x_a r_b; the reference centred: the centre's part is zero)
    const double G = sums[12] - np * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) + refNorm;
    for (int k = 0; k < 13; k++) sums[k] = 0;
    // Horn's matrix for the rotation of r onto x: S_ab = sum r_a x_b = X_ba
    const double Sxx = X[0][0], Sxy = X[1][0], Sxz = X[2][0], Syx = X[0][1], Syy = X[1][1], Syz = X[2][1], Szx = X[0][2], Szy = X[1][2], Szz = X[2][2];
    double A[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx}, {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                      {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy}, {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
    double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0; for (int p = 0; p < 4; p++) for (int q = p + 1; q < 4; q++) off += A[p][q] * A[p][q];
        double dia = 0; for (int p = 0; p < 4; p++) dia += A[p][p] * A[p][p];
        if (off <= 1e-30 * dia || off == 0) break;
        for (int p = 0; p < 4; p++) for (int q = p + 1; q < 4; q++) {
            if (A[p][q] == 0) continue;
            const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1)), cs = 1 / sqrt(t * t + 1), sn = t * cs;
            for (int k = 0; k < 4; k++) { const double akp = A[k][p], akq = A[k][q]; A[k][p] = cs * akp - sn * akq; A[k][q] = sn * akp + cs * akq; }
            for (int k = 0; k < 4; k++) { const double apk = A[p][k], aqk = A[q][k]; A[p][k] = cs * apk - sn * aqk; A[q][k] = sn * apk + cs * aqk; }
            for (int k = 0; k < 4; k++) { const double vkp = V[k][p], vkq = V[k][q]; V[k][p] = cs * vkp - sn * vkq; V[k][q] = sn * vkp + cs * vkq; }
        }
    }
    int m = 0; for (int k = 1; k < 4; k++) if (A[k][k] > A[m][m]) m = k;
    const double lam = A[m][m], q0 = V[0][m], qx = V[1][m], qy = V[2][m], qz = V[3][m];
    const double U[9] = {q0 * q0 + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - q0 * qz), 2 * (qx * qz + q0 * qy),
                         2 * (qy * qx + q0 * qz), q0 * q0 - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - q0 * qx),
                         2 * (qz * qx - q0 * qy), 2 * (qz * qy + q0 * qx), q0 * q0 - qx * qx - qy * qy + qz * qz};
    const double msd = (G - 2 * lam) * invN, rmsd = msd > 0 ? sqrt(msd) : 0;
    for (int k = 0; k < 9; k++) out[k] = U[k];
    for (int k = 0; k < 3; k++) out[9 + k] = c[k];
    out[12] = msd < 1e-20 ? 0 : invN / rmsd; out[13] = rmsd;   // (OpenMM: no force where the structures are the same)
    if (eOut) *eOut += rmsd;
}
template <class P4>
__global__ void ommRmsdForces(int np, const int* __restrict__ atom, const double* __restrict__ ref, const P4* __restrict__ pos, const double* __restrict__ out, P4* f, const double* scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= np) return; typedef decltype(f->x) T;
    const int a = atom[i]; const P4 p = pos[a]; const double r[3] = {ref[3 * i], ref[3 * i + 1], ref[3 * i + 2]}, x[3] = {p.x, p.y, p.z};
    const double k = -out[12] * (scale ? *scale : 1.0); auto* q = &f[a].x;
#pragma unroll
    for (int d = 0; d < 3; d++) atomicAdd(q + d, (T)(k * (x[d] - out[9 + d] - (out[3 * d] * r[0] + out[3 * d + 1] * r[1] + out[3 * d + 2] * r[2]))));
}
// a CustomNonbondedForce's per-particle parameters (and its interaction groups' bits) into the engine's slot order, at
// the kernel's precision - a pass a graph, after its re-sort: the pair kernel then loads an entry's parameters
// beside its position, one load deep (through the slot's atom they were two, each pair waiting on both)
// (each slot's Lennard-Jones class, for the engine's table: groupForcesT's TAB)
__global__ void ommSlotClass(int nslots, const int* __restrict__ slotAtom, const int* __restrict__ cls, int* __restrict__ scls) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s]; scls[s] = a < 0 ? 0 : cls[a];
}
// (a sparse pair force's few atoms' slots: the direct pass's, once a graph)
__global__ void ommSpSlots(int nslots, const int* __restrict__ slotAtom, const int* __restrict__ spRank, int* __restrict__ spSlot, int* __restrict__ rankS, int* __restrict__ aslot) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s]; if (a < 0) { rankS[s] = -2; return; } aslot[a] = s; const int r = spRank[a]; rankS[s] = r; if (r >= 0) spSlot[r] = s;
}
// (and their excluded partners' slots)
__global__ void ommSpExcl(int nex, const int* __restrict__ exAtom, const int* __restrict__ aslot, int* __restrict__ exSlot) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= nex) return; const int a = exAtom[q]; exSlot[q] = a < 0 ? -1 : aslot[a];
}
template <class PT>
__global__ void ommSlotParams(int nslots, const int* __restrict__ slotAtom, int nper, const double* __restrict__ prm, PT* __restrict__ sprm, const unsigned long long* __restrict__ grp, unsigned long long* __restrict__ sgrp) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s];
    for (int k = 0; k < nper; k++) sprm[(size_t)s * nper + k] = a < 0 ? (PT)0 : (PT)prm[(size_t)a * nper + k];
    if (grp) { sgrp[2 * s] = a < 0 ? 0ull : grp[2 * a]; sgrp[2 * s + 1] = a < 0 ? 0ull : grp[2 * a + 1]; }
}
// CMAPTorsionForce in a double context: cmapForces' arithmetic in double - the loop's own positions by the nearest
// image, the coefficients in double, the forces into the double sums
__device__ __forceinline__ double3 ommDv(const double3* x, int a, int b) { const double3 p = x[a], q = x[b]; return omm::wrapv(p.x - q.x, p.y - q.y, p.z - q.z); }
__device__ __forceinline__ double3 ommCr(double3 a, double3 b) { return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ double ommDt(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double ommCmapAngleD(double3 v0, double3 v1, double3 v2, double3& cp0, double3& cp1) {
    cp0 = ommCr(v0, v1); cp1 = ommCr(v1, v2);
    const double n0 = ommDt(cp0, cp0), n1 = ommDt(cp1, cp1), cosang = ommDt(cp0, cp1) / sqrt(n0 * n1); double ang;
    if (cosang > 0.99 || cosang < -0.99) { const double3 cr = ommCr(cp0, cp1); ang = asin(fmin(1.0, sqrt(ommDt(cr, cr) / (n0 * n1)))); if (cosang < 0) ang = 3.14159265358979323846 - ang; }
    else ang = acos(cosang);
    ang = ommDt(v0, cp1) >= 0 ? ang : -ang;
    return fmod(ang + 6.28318530717958647692, 6.28318530717958647692);
}
__device__ __forceinline__ void ommCmapApplyD(double dE, double3 v0, double3 v1, double3 v2, double3 cp0, double3 cp1, const int* a, double4* f) {
    const double nc1 = ommDt(cp0, cp0), nbc2 = ommDt(v1, v1), nbc = sqrt(nbc2), nc2 = ommDt(cp1, cp1), dp = 1.0 / nbc2;
    const double fx = -dE * nbc / nc1, fy = ommDt(v0, v1) * dp, fz = ommDt(v2, v1) * dp, fw = dE * nbc / nc2;
    const double3 f1 = make_double3(fx * cp0.x, fx * cp0.y, fx * cp0.z), f4 = make_double3(fw * cp1.x, fw * cp1.y, fw * cp1.z);
    const double3 d = make_double3(fy * f1.x - fz * f4.x, fy * f1.y - fz * f4.y, fy * f1.z - fz * f4.z);
    auto add = [&](int at, double x, double y, double z) { atomicAdd(&f[at].x, x); atomicAdd(&f[at].y, y); atomicAdd(&f[at].z, z); };
    add(a[0], f1.x, f1.y, f1.z); add(a[1], d.x - f1.x, d.y - f1.y, d.z - f1.z); add(a[2], -d.x - f4.x, -d.y - f4.y, -d.z - f4.z); add(a[3], f4.x, f4.y, f4.z);
}
__global__ void ommCmapD(int nterms, const omm::CmapTerm* terms, const omm::CmapMap* maps, const double* coeff, const double3* x, double4* f) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= nterms) return;
    const omm::CmapTerm T = terms[t]; const omm::CmapMap M = maps[T.map];
    const double3 v0a = ommDv(x, T.a[0], T.a[1]), v1a = ommDv(x, T.a[2], T.a[1]), v2a = ommDv(x, T.a[2], T.a[3]);
    const double3 v0b = ommDv(x, T.a[4], T.a[5]), v1b = ommDv(x, T.a[6], T.a[5]), v2b = ommDv(x, T.a[6], T.a[7]);
    double3 c0a, c1a, c0b, c1b;
    const double A = ommCmapAngleD(v0a, v1a, v2a, c0a, c1a), B = ommCmapAngleD(v0b, v1b, v2b, c0b, c1b), delta = 6.28318530717958647692 / M.size;
    const int si = min((int)(A / delta), M.size - 1), ti = min((int)(B / delta), M.size - 1);
    const double* c = coeff + M.offset + 16 * (si + M.size * ti); const double da = A / delta - si, db = B / delta - ti;
    double dEdA = 0, dEdB = 0;
    for (int i = 3; i >= 0; i--) {
        const double c0 = c[4 * i], c1 = c[4 * i + 1], c2 = c[4 * i + 2], c3 = c[4 * i + 3];
        const double row = ((c3 * db + c2) * db + c1) * db + c0, drow = (3.0 * c3 * db + 2.0 * c2) * db + c1;
        dEdB = da * dEdB + drow; if (i > 0) dEdA = da * dEdA + i * row;
    }
    ommCmapApplyD(dEdA / delta, v0a, v1a, v2a, c0a, c1a, T.a, f);
    ommCmapApplyD(dEdB / delta, v0b, v1b, v2b, c0b, c1b, T.a + 4, f);
}
// a rejected move: the engine's positions (the trial's) from the loop's again - for a CustomCVForce's forces, evaluated after the choice
__global__ void ommPosBack(int n, const double3* __restrict__ x, float4* posq, const int* accept, double4* posD = nullptr) {
    if (*accept) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const double3 p = x[i]; float4* q = posq + i; q->x = (float)p.x; q->y = (float)p.y; q->z = (float)p.z;
    if (posD) { double4* d = posD + i; d->x = p.x; d->y = p.y; d->z = p.z; }
}
// an accepted move: the CustomExternalForces' forces at the trial in place of those before it (f0, f1: a particle's three)
template <class F4>
__global__ void ommExtAccept(int np, const int* __restrict__ atom, const double* __restrict__ f0, const double* __restrict__ f1, F4* f, const int* accept) {
    if (!*accept) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= np) return;
    auto* q = &f[atom[i]].x; typedef decltype(f->x) T;
    atomicAdd(q, (T)(f1[3 * i] - f0[3 * i])); atomicAdd(q + 1, (T)(f1[3 * i + 1] - f0[3 * i + 1])); atomicAdd(q + 2, (T)(f1[3 * i + 2] - f0[3 * i + 2]));
}
// the widest of the bonded terms that OpenMM does not take by the nearest image, as a part of the box (the loop's bonded
// kernel takes every term by the nearest image: the same until a term is half a box wide) - float bits, atomicMax
__global__ void ommNativeSpan(int npairs, const int2* pairs, const double3* x, unsigned* worst) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; float w = 0.f;
    if (t < npairs) {
        const int2 q = pairs[t]; const double3 a = x[q.x], b = x[q.y];
        w = (float)fmax(fabs(a.x - b.x) * omm::IC.invL[0], fmax(fabs(a.y - b.y) * omm::IC.invL[1], fabs(a.z - b.z) * omm::IC.invL[2]));
        if (!(w == w)) w = 0.f;   // (a position not a number is the engine's to report)
    }
    for (int o = 16; o; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
    if ((threadIdx.x & 31) == 0 && w > 0.f) atomicMax(worst, __float_as_uint(w));
}
__global__ void ommAdvanceCtx(long long* ctxStep, int by) { *ctxStep += by; }

// ---- the kernel
class IntegrateOmmLangevinMiddleKernel : public KernelImpl {
public:
    static std::string Name() { return "IntegrateOmmLangevinMiddle"; }
    IntegrateOmmLangevinMiddleKernel(std::string name, const Platform& platform, CudaContext& cu) : KernelImpl(name, platform), cu(cu) {}
    ~IntegrateOmmLangevinMiddleKernel() { shared->prevSet = false; shared->evPrev = nullptr; if (evPrev) cudaEventDestroy(evPrev); for (auto& [len, g] : graphs) cudaGraphExecDestroy(g); for (void* p : {(void*)nhState, (void*)keBins, (void*)baroS, (void*)baroMol, (void*)baroOrder, (void*)baroCentre, (void*)baroInv, (void*)baroF, (void*)baroG}) if (p) cudaFree(p); for (void* p : bigMem) cudaFree(p); nat.release(); }
    void initialize(const System& system, const OmmLangevinMiddleIntegrator& integ);
    void execute(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps);
    void executeIn(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps);
    double kineticEnergy();
    void retune() { tune = Tune{}; }
    bool tunePending() const { return graphable && !(needLoop && !nativeOn()) && tuneOn && tune.state < 2 && !baro && !barostat && shared->links.size() == 1 && shared->links[0]->tunable && shared->links[0]->tunable(); }   // (the list's settings still being timed)   // (the next graphs time the list again, around the settings it has)
    bool nativeInfo(std::string& why) { if (nat.used) return true; if (nativeOn(&why)) why = "no graph run yet"; return false; }
    // the device barostat's state, for a caller to read (omm_openmm.barostat_state): out[0..34]
    bool baroState(double* out) {
        if (!baroS) return false;
        cu.pushAsCurrent(); CK(cudaStreamSynchronize(gs)); OmmBaroState h; CK(cudaMemcpy(&h, baroS, sizeof h, cudaMemcpyDeviceToHost)); cu.popAsCurrent();
        out[0] = (double)h.nTried; out[1] = (double)h.nAccepted; out[2] = (double)h.nTight; out[3] = h.accept; out[4] = h.axis; out[5] = h.dV; out[6] = h.dA; out[7] = h.eOld; out[8] = h.eNew; out[9] = h.eVol;
        for (int k = 0; k < 6; k++) { out[10 + k] = h.old[k]; out[16 + k] = h.box[k]; }
        for (int k = 0; k < 3; k++) { out[22 + k] = h.volScale[k]; out[25 + k] = h.scale[k]; }
        for (int k = 0; k < 6; k++) out[28 + k] = h.trial[k];
        out[34] = h.tight;
        return true;
    }
private:
    void oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, cudaStream_t st, int offset, bool captured, bool move = false, int next = 0);
    void relabel(cudaStream_t st) { ommInternal<<<(n + 255) / 256, 256, 0, st>>>(n, (const int*)cu.getAtomIndexArray().getDevicePointer(), internal); }
    CudaContext& cu; OmmShared* shared = &ommSharedOf(cu); int seenGeneration = -1;   // (the omm forces in this context: OmmForce.cu)
    int intGroups = -1;   // (the integration's force groups: a force outside them is no part of the step)
    // a CustomNonbondedForce omm-md's loop can take: periodic with a cutoff within the omm force's, its exclusions the omm
    // force's exceptions (the engine's list leaves those pairs out), 64 interaction groups at most
    static bool pairNative(const Force& f, const System& system) {
        auto* cn = dynamic_cast<const CustomNonbondedForce*>(&f); if (!cn) return false;
        const OmmNonbondedForce* of = nullptr; int nomm = 0;
        for (int i = 0; i < system.getNumForces(); i++) if (auto* q = dynamic_cast<const OmmNonbondedForce*>(&system.getForce(i))) { of = q; nomm++; }
        if (nomm != 1 || cn->getNonbondedMethod() != CustomNonbondedForce::CutoffPeriodic || cn->getCutoffDistance() > of->cutoff * (1 + 1e-6) || cn->getNumInteractionGroups() > 64) return false;
        if (!of->usesPeriodicBoundaryConditions() || cn->getNumExclusions() != (int)of->ei.size()) return false;
        if (cn->getUseLongRangeCorrection() && cn->getNumInteractionGroups()) for (int i = 0; i < system.getNumForces(); i++) if (dynamic_cast<const MonteCarloBarostat*>(&system.getForce(i)) || dynamic_cast<const MonteCarloAnisotropicBarostat*>(&system.getForce(i)) || dynamic_cast<const MonteCarloMembraneBarostat*>(&system.getForce(i)) || dynamic_cast<const MonteCarloFlexibleBarostat*>(&system.getForce(i))) return false;   // (the correction's pair counts are then the groups': OpenMM's own beside a barostat)
        std::set<std::pair<int, int>> ex; for (size_t k = 0; k < of->ei.size(); k++) ex.insert({std::min(of->ei[k], of->ej[k]), std::max(of->ei[k], of->ej[k])});
        for (int k = 0; k < cn->getNumExclusions(); k++) { int a, b; cn->getExclusionParticles(k, a, b); if (!ex.count({std::min(a, b), std::max(a, b)})) return false; }
        return true;
    }
    // a CustomNonbondedForce's computed values for a particle's parameters (each an expression of them and the global
    // parameters - the same for every particle of those parameters: evaluated once a class, on the host)
    static std::vector<double> pairComputed(const CustomNonbondedForce& cn, ContextImpl& context, const std::vector<double>& pv, std::map<std::vector<double>, std::vector<double>>& seen) {
        auto it = seen.find(pv); if (it != seen.end()) return it->second;
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++) fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        std::map<std::string, double> vars; std::vector<double> out;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++) vars[cn.getGlobalParameterName(k)] = context.getParameter(cn.getGlobalParameterName(k));
        for (int k = 0; k < cn.getNumPerParticleParameters(); k++) vars[cn.getPerParticleParameterName(k)] = pv[k];
        for (int k = 0; k < cn.getNumComputedValues(); k++) { std::string nm, ex; cn.getComputedValueParameters(k, nm, ex); out.push_back(Lepton::Parser::parse(ex, fns).evaluate(vars)); }
        for (auto& fq : fns) delete fq.second;
        seen[pv] = out; return out;
    }
    // A CustomNonbondedForce whose pair energy is A / r^12 - B / r^6 for every pair of its particles' parameters (CHARMM's
    // NBFIX: a table by type), with the omm force's cutoff and switching and no interaction groups, goes into the
    // engine's own pair kernel (groupForcesT's TAB) - one pass over the list, not a second. Found by the expression's
    // values, not its text: A and B from two distances, a third to hold them. The classes are the atoms of equal omm
    // sigma and epsilon and equal custom parameters; the table the Lorentz-Berthelot term's A and B plus the custom
    // force's; class 0 the atoms with neither. cls: each atom's class; tab: A, B a pair of classes (nc a side)
    static bool pairLJTable(const CustomNonbondedForce& cn, ContextImpl& context, const OmmNonbondedForce& of, const OmmLink& link, std::vector<int>& cls, std::vector<float2>& tab, int& nc) {
        const int np = cn.getNumParticles(), nper = cn.getNumPerParticleParameters();
        if (cn.getNumInteractionGroups() || std::fabs(cn.getCutoffDistance() - of.cutoff) > 1e-9 || cn.getUseSwitchingFunction() != of.useSwitching ||
            (of.useSwitching && std::fabs(cn.getSwitchingDistance() - of.switchingDistance) > 1e-9) || !of.particleOffsets.empty() || (int)of.sig.size() != np) return false;
        std::map<std::vector<double>, int> ids; std::vector<std::vector<double>> keys; std::vector<double> pv; cls.assign(np, 0);
        for (int a = 0; a < np; a++) {
            cn.getParticleParameters(a, pv); for (double& q : pv) q = (double)(float)q;
            pv.push_back((*link.sig)[a]); pv.push_back((*link.eps)[a]);
            auto it = ids.find(pv); if (it == ids.end()) { it = ids.emplace(pv, (int)keys.size()).first; keys.push_back(pv); if (keys.size() > 200) return false; }   // (a table a few hundred KB at most: past it the separate kernel)
            cls[a] = it->second;
        }
        const int m = (int)keys.size();
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++) fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        const Lepton::ParsedExpression en = Lepton::Parser::parse(cn.getEnergyFunction(), fns).optimize();
        std::map<std::string, double> vars; std::map<std::vector<double>, std::vector<double>> seenCV;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++) vars[cn.getGlobalParameterName(k)] = (double)(float)context.getParameter(cn.getGlobalParameterName(k));
        std::vector<double> A((size_t)m * m), B((size_t)m * m); bool ok = true;
        const double r1 = 0.25, r2 = 0.4, x1 = std::pow(r1, -6), x2 = std::pow(r2, -6);
        const double rc_ = cn.getCutoffDistance(), probes[] = {0.12, 0.18, 0.55, 0.7, 0.5 * (0.4 + rc_), 0.98 * rc_};   // (A and B from two distances, the form held at six more: a cap at short range or a piece past 0.7 nm is not folded)
        for (int i = 0; i < m && ok; i++) for (int j = 0; j < m && ok; j++) {
            const std::vector<double> pi(keys[i].begin(), keys[i].begin() + nper), pj(keys[j].begin(), keys[j].begin() + nper);
            for (int k = 0; k < nper; k++) { vars[cn.getPerParticleParameterName(k) + "1"] = pi[k]; vars[cn.getPerParticleParameterName(k) + "2"] = pj[k]; }
            const std::vector<double> ci = pairComputed(cn, context, pi, seenCV), cj = pairComputed(cn, context, pj, seenCV);
            for (int k = 0; k < cn.getNumComputedValues(); k++) { std::string nm, ex_; cn.getComputedValueParameters(k, nm, ex_); vars[nm + "1"] = ci[k]; vars[nm + "2"] = cj[k]; }
            auto E = [&](double r) { vars["r"] = r; return en.evaluate(vars); };
            const double e1 = E(r1), e2 = E(r2), a_ = (e1 / x1 - e2 / x2) / (x1 - x2), b_ = a_ * x1 - e1 / x1;
            for (double r3 : probes) { const double x3 = std::pow(r3, -6), e3 = E(r3);
                if (!(std::fabs(e3 - (a_ * x3 * x3 - b_ * x3)) <= 1e-9 * (std::fabs(a_) * x3 * x3 + std::fabs(b_) * x3) + 1e-13)) ok = false; }
            // (with the omm force's own: 4 eps ((sigma / r)^12 - (sigma / r)^6), sigma the mean, eps the geometric mean)
            const double sg = 0.5 * (keys[i][nper] + keys[j][nper]), ep = std::sqrt(keys[i][nper + 1] * keys[j][nper + 1]), s6 = std::pow(sg, 6);
            A[(size_t)i * m + j] = a_ + 4 * ep * s6 * s6; B[(size_t)i * m + j] = b_ + 4 * ep * s6;
        }
        for (auto& fq : fns) delete fq.second;
        for (int i = 0; i < m && ok; i++) for (int j = 0; j < i; j++) if (std::fabs(A[(size_t)i * m + j] - A[(size_t)j * m + i]) > 1e-9 * std::fabs(A[(size_t)i * m + j]) + 1e-30 || std::fabs(B[(size_t)i * m + j] - B[(size_t)j * m + i]) > 1e-9 * std::fabs(B[(size_t)i * m + j]) + 1e-30) ok = false;   // (a pair is one energy either way round)
        if (!ok) return false;
        // class 0: the atoms whose every A and B is zero (a water's hydrogens: the kernel passes a group's such atom over)
        std::vector<int> remap(m); nc = 1;
        for (int i = 0; i < m; i++) { bool none = true; for (int j = 0; j < m && none; j++) none = A[(size_t)i * m + j] == 0 && B[(size_t)i * m + j] == 0; remap[i] = none ? 0 : nc++; }
        tab.assign((size_t)nc * nc, make_float2(0.f, 0.f));
        for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) if (remap[i] && remap[j]) tab[(size_t)remap[i] * nc + remap[j]] = make_float2((float)A[(size_t)i * m + j], (float)B[(size_t)i * m + j]);
        for (int a = 0; a < np; a++) cls[a] = remap[cls[a]];
        return true;
    }
    // a CustomNonbondedForce's long-range correction as OpenMM defines it, the energy times the volume: the particles in
    // classes of equal parameters, a pair of classes its count times the integral of E(r) r^2 past the cutoff (and of
    // (1 - S) E r^2 across the switch), 2 pi N^2 times their sum over N (N + 1) / 2. The integrals by Gauss-Legendre in
    // u = rc / r (OpenMM's own helper hands back Lepton's compiled expressions, whose layout its build alone knows)
    static double pairLongRange(const CustomNonbondedForce& cn, ContextImpl& context) {
        const int np = cn.getNumParticles(), nper = cn.getNumPerParticleParameters();
        std::map<std::vector<double>, long long> cls; std::vector<double> pv; std::map<std::vector<double>, std::vector<double>> seenCV;
        for (int a = 0; a < np; a++) { cn.getParticleParameters(a, pv); cls[pv]++; }
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++) fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        const Lepton::ParsedExpression en = Lepton::Parser::parse(cn.getEnergyFunction(), fns).optimize();
        std::map<std::string, double> vars;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++) vars[cn.getGlobalParameterName(k)] = context.getParameter(cn.getGlobalParameterName(k));
        static const double gx[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499},
                            gw[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541};
        const double rc = cn.getCutoffDistance(), rs = cn.getSwitchingDistance(); const bool sw = cn.getUseSwitchingFunction(); const int panels = 8;
        auto E = [&](double r) { vars["r"] = r; return en.evaluate(vars); };
        auto gauss = [&](double a, double b, const std::function<double(double)>& f) { double t = 0; const double h = (b - a) / panels;
            for (int p = 0; p < panels; p++) { const double m = a + (p + 0.5) * h; for (int k = 0; k < 8; k++) t += gw[k] * (f(m + 0.5 * h * gx[k]) + f(m - 0.5 * h * gx[k])); }
            return t * 0.5 * h; };
        double sum = 0;
        for (auto i = cls.begin(); i != cls.end(); ++i) for (auto j = i; j != cls.end(); ++j) {
            for (int k = 0; k < nper; k++) { vars[cn.getPerParticleParameterName(k) + "1"] = i->first[k]; vars[cn.getPerParticleParameterName(k) + "2"] = j->first[k]; }
            const std::vector<double> ci = pairComputed(cn, context, i->first, seenCV), cj = pairComputed(cn, context, j->first, seenCV);
            for (int k = 0; k < cn.getNumComputedValues(); k++) { std::string nm, ex_; cn.getComputedValueParameters(k, nm, ex_); vars[nm + "1"] = ci[k]; vars[nm + "2"] = cj[k]; }
            double I = rc * rc * rc * gauss(0, 1, [&](double u_) { return E(rc / u_) / (u_ * u_ * u_ * u_); });
            if (sw) I += gauss(rs, rc, [&](double r) { const double t = (r - rs) / (rc - rs), S = 1 + t * t * t * (-10 + t * (15 - t * 6)); return (1 - S) * E(r) * r * r; });
            sum += (i == j ? i->second * (i->second + 1) / 2 : i->second * j->second) * I;
        }
        for (auto& fq : fns) delete fq.second;
        return 2 * 3.14159265358979323846 * (double)np * np * sum / (0.5 * (double)np * (np + 1));
    }
    // a CustomCVForce omm-md's loop can take: every collective variable a custom force the loop compiles
    static bool cvNative(const Force& f) {
        auto* cv = dynamic_cast<const CustomCVForce*>(&f); if (!cv) return false;
        for (int k = 0; k < cv->getNumCollectiveVariables(); k++) {
            const Force& v = cv->getCollectiveVariable(k);
            if (!dynamic_cast<const CustomExternalForce*>(&v) && !dynamic_cast<const CustomBondForce*>(&v) && !dynamic_cast<const CustomAngleForce*>(&v) && !dynamic_cast<const CustomTorsionForce*>(&v) &&
                !dynamic_cast<const CustomCompoundBondForce*>(&v) && !dynamic_cast<const CustomCentroidBondForce*>(&v) && !dynamic_cast<const RMSDForce*>(&v) &&
                !dynamic_cast<const HarmonicBondForce*>(&v) && !dynamic_cast<const HarmonicAngleForce*>(&v) && !dynamic_cast<const PeriodicTorsionForce*>(&v)) return false;
        }
        return true;
    }
    int n = 0, nunits = 0, warm = 0, K = 50, launches = 0, cmFreq = 0; bool graphable = true, tuneOn = true, vsites = false, nh = false;
    OmmBig big{}; size_t bigShared = 0; std::vector<void*> bigMem; std::function<void(const std::vector<Vec3>&)> bigBuild; OmmGrid grid{}; int gridTail[2] = {0, 0}, gridSteps = 0;   // (the constraint components past a water or a star: ommBigStep)
    void gridPairs(double tol) { const int extra = tol < 1e-5 ? (int)std::ceil(std::log10(1e-5 / std::max(tol, 1e-30)) / 0.65) : 0; grid.P[0] = std::min(OMM_GRIDW - 2, 6 + extra); grid.P[1] = std::min(OMM_GRIDW - 2, 5 + extra); }
    void checkBig() { int f = 0, g = 0; if (big.ncomp) CK(cudaMemcpy(&f, big.flag, 4, cudaMemcpyDeviceToHost)); if (grid.NC) CK(cudaMemcpy(&g, grid.flag, 4, cudaMemcpyDeviceToHost)); if (f || g) { int z = 0; if (f) CK(cudaMemcpy(big.flag, &z, 4, cudaMemcpyHostToDevice)); if (g) CK(cudaMemcpy(grid.flag, &z, 4, cudaMemcpyHostToDevice)); throw OpenMMException("OmmLangevinMiddleIntegrator: the constraints did not converge (to the constraint tolerance, in its passes): the time step, or a structure far from its constraints"); } }
    OmmChainConsts nhK{}; double* nhState = nullptr /* the chain's beads (x, y each: 16 doubles), then the scale */; double* keBins = nullptr;
    long long* ctxStep = nullptr; double4* mom = nullptr; double4* momBins = nullptr;
    // a MonteCarloBarostat (OpenMM's): its updateContextState counts its calls and moves the box on every baroFreq-th.
    // That step is taken directly (OpenMM's barostat and omm's force see the move as on any direct step); the steps
    // between are graphs of exactly the gap, the barostat's counter moved on by calls that cannot fire. baroCalls: its
    // calls since this kernel began (the context's barostat begins at zero with it)
    ForceImpl* baro = nullptr; const Force* baroForce = nullptr; int baroFreq = 0; long long baroCalls = 0; bool barostat = false;
    // ...or, a MonteCarloBarostat with one omm force that can take it (devBaroOk: the System; baroOn: the context now),
    // the moves made on the device inside the graphs (OmmBarostat.cuh): OpenMM's barostat is then not called, and a
    // step moves when it is the baroFreq-th since the last that did (sinceMove; a move that falls on a step taken
    // directly waits for the next graph's first step, or is OpenMM's if the call ends before any graph).
    // The state, each atom's molecule and the molecules' centres on the
    // device; the engine's forces and influence function saved across a trial (baroF, baroG: words)
    cudaEvent_t evPrev = nullptr;   // (a captured step's end: oneStep)
    bool devBaroOk = false, baroSaid = false, externalForce = false, periodicExt = false, hostBoxSaid = false, needLoop = false, symSites = false, pairForces = false; int spanMol = -1 /* a bonded term across two of OpenMM's molecules (1): its energy changes with a move - OpenMM's barostat's */; int sinceMove = 0; long long baroTight = 0;
    OmmBaroState* baroS = nullptr; int* baroMol = nullptr; int* baroOrder = nullptr; double *baroCentre = nullptr, *baroInv = nullptr; int baroNM = 0;
    unsigned *baroF = nullptr, *baroG = nullptr; size_t baroFW = 0, baroGW = 0; double baroUp[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; bool baroUpSet = false; int baroKind = 0;
    bool baroResync = false;   // (the frequency changed: OpenMM's barostat makes the next move, and both counts begin again from it)
    bool baroOn() const { return devBaroOk && baro && !baroResync && graphable && shared->links.size() == 1 && shared->links[0]->baroOk && shared->links[0]->baroOk() && (!(externalForce || needLoop) || nativeCore()) && spanMol == 0; }   // (a CustomExternalForce's energy at a trial: omm-md's loop's alone)
    void baroSetup(ContextImpl& context) {   // (each atom's molecule, OpenMM's; the state, its largest change 1% of the volume as OpenMM's begins)
        const auto& mols = context.getMolecules(); std::vector<int> mo(n); std::vector<double> ic;
        for (size_t m = 0; m < mols.size(); m++) { for (int a : mols[m]) mo[a] = (int)m; ic.push_back(1.0 / mols[m].size()); }
        baroNM = (int)ic.size();
        std::vector<int> ord; ord.reserve(n); for (const auto& ml : mols) for (int a : ml) ord.push_back(a);
        CK(cudaMalloc(&baroOrder, n * sizeof(int))); CK(cudaMemcpy(baroOrder, ord.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&baroMol, n * sizeof(int))); CK(cudaMalloc(&baroCentre, 3 * (size_t)baroNM * 8)); CK(cudaMalloc(&baroInv, (size_t)baroNM * 8)); CK(cudaMalloc(&baroS, sizeof(OmmBaroState)));
        CK(cudaMemcpy(baroMol, mo.data(), n * sizeof(int), cudaMemcpyHostToDevice)); CK(cudaMemcpy(baroInv, ic.data(), (size_t)baroNM * 8, cudaMemcpyHostToDevice));
        OmmBaroState h{}; Vec3 b[3]; context.getPeriodicBoxVectors(b[0], b[1], b[2]);
        for (int k = 0; k < 3; k++) { h.volScale[k] = 0.01 * b[0][0] * b[1][1] * b[2][2]; h.scale[k] = 1; }
        h.nMol = baroNM; h.kind = baroKind; int seed = 0;
        if (auto* mc = dynamic_cast<const MonteCarloBarostat*>(baroForce)) seed = mc->getRandomNumberSeed();
        else if (auto* ma = dynamic_cast<const MonteCarloAnisotropicBarostat*>(baroForce)) { seed = ma->getRandomNumberSeed(); h.flags = (ma->getScaleX() ? 1 : 0) | (ma->getScaleY() ? 2 : 0) | (ma->getScaleZ() ? 4 : 0); }
        else if (auto* mb = dynamic_cast<const MonteCarloMembraneBarostat*>(baroForce)) { seed = mb->getRandomNumberSeed(); h.flags = (mb->getXYMode() == MonteCarloMembraneBarostat::XYIsotropic ? 1 : 0) | ((int)mb->getZMode() << 1); }
        else if (auto* mf = dynamic_cast<const MonteCarloFlexibleBarostat*>(baroForce)) { seed = mf->getRandomNumberSeed(); h.volScale[0] = 0.01 * std::cbrt(b[0][0] * b[1][1] * b[2][2]); }   // (its largest change is a length)
        if (seed == 0) seed = (int)std::random_device{}();
        h.seed = (unsigned)seed;
        CK(cudaMemcpy(baroS, &h, sizeof h, cudaMemcpyHostToDevice));
    }
    // the box, the pressure and temperature (the context's parameters) and the energy's volume term, onto the device
    // when they are not what it has (the box a graph's moves left is the context's: executeIn)
    void baroUpload(ContextImpl& context, cudaStream_t st) {
        Vec3 b[3]; context.getPeriodicBoxVectors(b[0], b[1], b[2]);
        const double bar = 6.02214076e23 * 1e-25, kB_ = 0.00831446261815324;
        double v[12] = {b[0][0], b[1][1], b[2][2], b[1][0], b[2][0], b[2][1], 0, 0, 0, 0, 0, shared->links[0]->volumeEnergy() + nat.pairVol};
        if (baroKind == 0) { v[6] = context.getParameter(MonteCarloBarostat::Pressure()) * bar; v[10] = kB_ * context.getParameter(MonteCarloBarostat::Temperature()); }
        else if (baroKind == 1) {
            v[6] = context.getParameter(MonteCarloAnisotropicBarostat::PressureX()) * bar; v[7] = context.getParameter(MonteCarloAnisotropicBarostat::PressureY()) * bar;
            v[8] = context.getParameter(MonteCarloAnisotropicBarostat::PressureZ()) * bar; v[10] = kB_ * context.getParameter(MonteCarloAnisotropicBarostat::Temperature());
        } else if (baroKind == 2) {
            v[6] = context.getParameter(MonteCarloMembraneBarostat::Pressure()) * bar; v[9] = context.getParameter(MonteCarloMembraneBarostat::SurfaceTension()) * bar;
            v[10] = kB_ * context.getParameter(MonteCarloMembraneBarostat::Temperature());
        } else { v[6] = context.getParameter(MonteCarloFlexibleBarostat::Pressure()) * bar; v[10] = kB_ * context.getParameter(MonteCarloFlexibleBarostat::Temperature()); }
        bool same = baroUpSet; for (int k = 0; k < 12 && same; k++) same = v[k] == baroUp[k];
        if (same) return;
        for (int k = 0; k < 12; k++) baroUp[k] = v[k]; baroUpSet = true;
        CK(cudaStreamSynchronize(st));   // (baroUp is read by the copies: none in flight when it changes)
        CK(cudaMemcpyAsync(baroS, baroUp, 6 * 8, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync((char*)baroS + offsetof(OmmBaroState, pressure), baroUp + 6, 6 * 8, cudaMemcpyHostToDevice, st));
        static_assert(offsetof(OmmBaroState, tension) == offsetof(OmmBaroState, pressure) + 24 && offsetof(OmmBaroState, kT) == offsetof(OmmBaroState, pressure) + 32 &&
                      offsetof(OmmBaroState, eVol) == offsetof(OmmBaroState, pressure) + 40 && offsetof(OmmBaroState, box) == 0, "the state's layout");
    }
    bool baroStale = false;   // (graphs with moves launched since the host last read the device's box)
    void baroCatchUp(ContextImpl& context, cudaStream_t st) {
        if (!baroStale) return;
        baroStale = false;
        CK(cudaStreamSynchronize(gs)); OmmBaroState h; CK(cudaMemcpy(&h, baroS, sizeof h, cudaMemcpyDeviceToHost));
        if (h.nTight != baroTight) { if (!baroTight) fprintf(stderr, "OmmLangevinMiddleIntegrator: a barostat move's volume change was past what the pair list's skins cover for the system's largest molecule: not taken, and the largest change tried cut to what they cover (said once)\n"); baroTight = h.nTight; }
        bool same = true; for (int k = 0; k < 6; k++) same &= h.box[k] == baroUp[k];
        if (same) return;
        const Vec3 v[3] = {Vec3(h.box[0], 0, 0), Vec3(h.box[3], h.box[1], 0), Vec3(h.box[4], h.box[5], h.box[2])};
        context.setPeriodicBoxVectors(v[0], v[1], v[2]); shared->links[0]->boxMoved(h.box, h.box + 3, st);
        for (int k = 0; k < 3; k++) { seenBox[k] = v[k]; icBox[k] = v[k]; }
        for (int k = 0; k < 6; k++) baroUp[k] = h.box[k];
    }
    // the move, between the engine's forces and their way out (OmmForce.cu's evaluate, on its stream)
    void baroHook(cudaStream_t s1, bool loop = false) {   // (loop: omm-md's loop's positions - nat.x, system order - not OpenMM's)
        omm::Nonbonded* nb = shared->links[0]->nb; const bool dbl = nb->prm.dbl, mesh = nb->meshOn();
        const size_t fw = (size_t)nb->maxSlots * (dbl ? 8 : 4), g1 = mesh ? (size_t)nb->nspec * (dbl ? 2 : 1) : 0, gw = g1 * (nb->prm.ljpme ? 2 : 1);
        if (fw != baroFW || gw != baroGW) {   // (a new engine's sizes: the graphs holding the old were dropped with it)
            if (baroF) CK(cudaFree(baroF)); if (baroG) CK(cudaFree(baroG)); baroG = nullptr;
            CK(cudaMalloc(&baroF, fw * 4)); if (gw) CK(cudaMalloc(&baroG, gw * 4)); baroFW = fw; baroGW = gw;
        }
        const unsigned* F = dbl ? (const unsigned*)nb->fslotD : (const unsigned*)nb->fslot;
        const unsigned* G = dbl ? (const unsigned*)nb->GD : (const unsigned*)nb->G; const unsigned* G6 = dbl ? (const unsigned*)nb->G6D : (const unsigned*)nb->G6;
        auto copy = [&](size_t w, const unsigned* from, unsigned* to, const int* unless) { if (w) ommCopyWords<<<(unsigned)((w + 255) / 256), 256, 0, s1>>>(w, from, to, unless); };
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer(); const int G256 = (n + 255) / 256;
        const double* box = (const double*)baroS;
        const double* extE = loop && (nat.extN || !nat.cvs.empty()) ? nat.extE : nullptr;
        ommBaroPropose<<<1, 1, 0, s1>>>(baroS, nb->energy, extE);
        CK(cudaMemsetAsync(baroCentre, 0, 3 * (size_t)baroNM * 8, s1));
        copy(fw, F, baroF, nullptr); copy(g1, G, baroG, nullptr); if (nb->prm.ljpme) copy(g1, G6, baroG + g1, nullptr);
        if (loop) {
            ommBaroCentresSorted<double3><<<G256, 256, 0, s1>>>(n, nat.x, baroOrder, nat.ident, baroMol, baroCentre);
            ommBaroTrial<double3><<<G256, 256, 0, s1>>>(n, nat.x, nullptr, nat.ident, baroMol, baroCentre, baroInv, baroS, const_cast<float4*>(nb->sysPos), dbl ? const_cast<double4*>(nb->sysPosD) : nullptr, nb->halfSkin);
            const void* tpos = dc() ? (const void*)nb->sysPosD : (const void*)nb->sysPos;
            for (const Native::ExtForce& E : nat.ext) if (E.arity == 1) extLaunch(E, s1, tpos, box, box + 3, nullptr, nat.extF + 3 * (nat.extN + E.base), nat.extE + 1);   // (the trial's positions and box)
            for (const Native::CVForce& C : nat.cvs) cvLaunch(C, s1, tpos, false, box, box + 3, false, nat.extE + 1);
        } else if (cu.getUseDoublePrecision()) {
            const double4* p = (const double4*)cu.getPosq().getDevicePointer();
            ommBaroCentresSorted<double4><<<G256, 256, 0, s1>>>(n, p, baroOrder, internal, baroMol, baroCentre);
            ommBaroTrial<double4><<<G256, 256, 0, s1>>>(n, p, nullptr, atomIndex, baroMol, baroCentre, baroInv, baroS, const_cast<float4*>(nb->sysPos), const_cast<double4*>(nb->sysPosD), nb->halfSkin);
        } else {
            const float4* p = (const float4*)cu.getPosq().getDevicePointer();
            ommBaroCentresSorted<float4><<<G256, 256, 0, s1>>>(n, p, baroOrder, internal, baroMol, baroCentre);
            ommBaroTrial<float4><<<G256, 256, 0, s1>>>(n, p, (const float4*)cu.getPosqCorrection().getDevicePointer(), atomIndex, baroMol, baroCentre, baroInv, baroS, const_cast<float4*>(nb->sysPos), dbl ? const_cast<double4*>(nb->sysPosD) : nullptr, nb->halfSkin);
        }
        nb->boxConstsFrom(box, s1); nb->influenceFrom(box, s1);
        nb->gatherAndClear(nb->sysPos, nullptr, 0, s1);
        nb->forces(true, s1, true, 3);
        ommBaroDecide<<<1, 1, 0, s1>>>(baroS, nb->energy, extE);
        if (extE && nat.extN) { if (dc()) ommExtAccept<double4><<<(nat.extN + 255) / 256, 256, 0, s1>>>(nat.extN, nat.extAtom, nat.extF, nat.extF + 3 * nat.extN, nat.fD, &baroS->accept);
                                else ommExtAccept<float4><<<(nat.extN + 255) / 256, 256, 0, s1>>>(nat.extN, nat.extAtom, nat.extF, nat.extF + 3 * nat.extN, nat.f, &baroS->accept); }
        if (loop && !nat.cvs.empty()) {   // (a CustomCVForce's forces where the atoms now are, in the box the choice left)
            ommPosBack<<<G256, 256, 0, s1>>>(n, nat.x, const_cast<float4*>(nb->sysPos), &baroS->accept, dc() ? const_cast<double4*>(nb->sysPosD) : nullptr);
            for (const Native::CVForce& C : nat.cvs) cvLaunch(C, s1, dc() ? (const void*)nb->sysPosD : (const void*)nb->sysPos, false, box, box + 3, true, nullptr);
        }
        nb->boxConstsFrom(box, s1);
        copy(fw, baroF, const_cast<unsigned*>(F), &baroS->accept); copy(g1, baroG, const_cast<unsigned*>(G), &baroS->accept); if (nb->prm.ljpme) copy(g1, baroG + g1, const_cast<unsigned*>(G6), &baroS->accept);
        CK(cudaGetLastError());
    }
    // a new box keeps the graphs (omm's force reads its box from the device; the box in the step kernel's constants is
    // written when it changes) unless another captured force takes the box as a launch argument (periodic custom forces)
    bool boxInGraphs = true; Vec3 icBox[3], seenBox[3];
    omm::IntegratorConsts ic{};   // (the step kernel's constants as this integrator last wrote them, the box apart: executeIn)
    omm::Cluster* units = nullptr; double* invm = nullptr; int* internal = nullptr; unsigned long long* stepCount = nullptr; double* ke = nullptr;
    // (by length and by whether the graph's first step re-sorts: a force counts its evaluations to the next re-sort as
    // it is captured, so a graph replayed from another count re-sorted every graph or never - graphSteps 25 cost 5% of
    // DHFR's NVT against 50. The integrator sets the count instead: a graph re-sorts at its first step (and every
    // OMM_RESORT after it) when the count is within half the graph of the interval, or not at all - two graphs a
    // length. Kept by each force's count at the first step, a run that also read its energy every 100 steps captured
    // fifty graphs.)
    std::map<long long, cudaGraphExec_t> graphs; const void *gPos = nullptr, *gForce = nullptr; cudaStream_t gs = nullptr; ComputeQueue gq;   // (by length)
    void dropGraphs() { for (auto& [len, g] : graphs) CK(cudaGraphExecDestroy(g)); graphs.clear(); }
    // the force's list by timing (omm-md's, md.cu, inside a run): where the pair kernel's cost (growing with the skins)
    // and the rebuilds' (fewer with them) balance depends on the system, the step, the hydrogens' mass and the card, and
    // the force's own choice is a table by size and step. With one omm force whose skins and overflow cap were left out
    // and no barostat, the run's first graphs are timed under candidates - the table's skins and the eight around them
    // (x0.8, x1.25), then the other overflow caps at the best, then once more around a best that moved - and the fastest
    // kept. Every step taken is the run's own: a candidate changes the list, not the forces. Each candidate: two direct
    // steps (the force rebuilds), a graph captured and one run untimed, then graphs for 0.05 s (two at least).
    struct Tune {
        int state = 0 /* 0 not begun, 1 timing, 2 done */, phase = 1 /* 1: the next graph untimed, 2: timed */, stage = 0, count = 0; size_t i = 0;
        std::vector<std::array<double, 3>> cand; std::array<double, 3> base{}, bestC{}, centre{}; double best = 1e30, t = 0; int rings = 0;
        std::chrono::steady_clock::time_point t0;
    } tune;
    void tuneRing(const std::array<double, 3>& c, bool withCentre) {
        tune.cand.clear(); tune.i = 0; tune.centre = c;
        for (double fa : {0.8, 1.0, 1.25}) for (double fb : {0.8, 1.0, 1.25}) if (fa != 1.0 || fb != 1.0) tune.cand.push_back({c[0] * fa, c[1] * fb, c[2]});
        // (the centre last: timed first, in a run begun from rest, it had the first picoseconds' few relists - ApoA1's
        // read 283 us a step for the 298 it runs at, ahead of every other by that alone)
        if (withCentre) tune.cand.push_back(c);
    }
    void tuneApply(const std::array<double, 3>& c) { shared->links[0]->setList(c[0], c[1], (int)c[2]); warm = 0; tune.count = 0; tune.t = 0; tune.phase = 1; }
    void tuneAfterGraph(bool capturedNow, int len) {
        CK(cudaStreamSynchronize(gs));
        const auto now = std::chrono::steady_clock::now();
        if (capturedNow || tune.phase == 1) { tune.phase = 2; tune.t0 = now; return; }
        tune.t += std::chrono::duration<double>(now - tune.t0).count(); tune.t0 = now; tune.count++;
        if (tune.count < 4 || tune.t < 0.12) return;
        const double per = tune.t / (tune.count * (double)len);
        if (per < tune.best) { tune.best = per; tune.bestC = tune.cand[tune.i]; }
        if (++tune.i == tune.cand.size()) {
            // (each stage times its own centre again and is judged among its own candidates: a best carried from an
            // earlier stage was the least of that stage's timings, and of an earlier moment - JAC kept 128 overflow atoms
            // against none, 1.3% slower, by that)
            const bool moved = tune.bestC[0] != tune.centre[0] || tune.bestC[1] != tune.centre[1];
            const auto caps = [&] { tune.cand.clear(); tune.i = 0; for (int c : {0, 128, 1024, (int)omm::EXCAP}) tune.cand.push_back({tune.bestC[0], tune.bestC[1], (double)c}); };
            if (tune.stage == 0) { tune.stage = 1; caps(); tune.best = 1e30; }
            // (then rings around a best that moved, two at most: JAC's 0.136 / 0.136 is two rings from the force's 0.094 / 0.109)
            else if (tune.stage == 1 && (tune.bestC[0] != tune.base[0] || tune.bestC[1] != tune.base[1])) { tune.stage = 2; tune.rings = 1; tuneRing(tune.bestC, true); tune.best = 1e30; }
            else if (tune.stage == 2 && tune.rings < 2 && moved) { tune.rings++; tuneRing(tune.bestC, true); tune.best = 1e30; }
            else {
                tune.state = 2; tuneApply(tune.bestC);
                fprintf(stderr, "OmmLangevinMiddleIntegrator: list by timing: skins %.3f nm (hydrogens %.3f), overflow atoms up to %d, %.1f us a step\n", tune.bestC[0], tune.bestC[1], (int)tune.bestC[2], tune.best * 1e6);
                return;
            }
        }
        tuneApply(tune.cand[tune.i]);
    }
    // omm-md's loop in the graphs (OmmIntegrator.h's nativeLoop; md.cu's capture): the state its own - x, v in double,
    // system order - read from OpenMM's arrays before a call's first such graph (and after a step taken directly) and
    // written back before anything else reads them: a step taken directly, the call's end. The bonded terms omm's
    // (termForces and sumSlotsChunk on the engine's exception stream, into f), read from the System's forces - again
    // when OpenMM says a parameter or a force changed. A graph: the re-sort, then each step's gather, forces and stepUnits.
    struct Native {
        std::string why;             // why not, from the System (empty: it can)
        bool off = false, dirty = true, live = false, used = false, checked = false, excTerms = false;   // (excTerms: the exceptions among the terms, not the engine's kernel)
        OmmSite* dSites = nullptr; int nSites = 0; OmmLocalSite* dLocal = nullptr; int nLocal = 0; OmmSymSite* dSym = nullptr; int nSym = 0;   // (virtual sites: ommSiteForces, ommSitePlace)
        int nU = 0, nSM = 0, npairs = 0; double invM = 0; int* ident = nullptr;   // (ident: every atom its own index - the barostat's kernels on the loop's arrays)
        omm::Unit* dU = nullptr; omm::UnitShape* dShape = nullptr;
        omm::BondTerm* dB = nullptr; omm::AngleTerm* dA = nullptr; omm::TorsionTerm* dT = nullptr; omm::TermSet ts;
        omm::CmapTerm* dCmap = nullptr; omm::CmapMap* dCmapMap = nullptr; float* dCmapCoeff = nullptr; double* dCmapCoeffD = nullptr; int nCmap = 0;   // (CMAPTorsionForce's terms, their maps and coefficients)
        omm::RBTerm* dRB = nullptr; int nRB = 0;   // (RBTorsionForce's)
        double3 *x = nullptr, *v = nullptr; float4* f = nullptr; double4* fD = nullptr /* a double context's force sums */; double* P = nullptr; int *flags = nullptr, *bwork = nullptr; int2* pairs = nullptr; unsigned* span = nullptr;
        // the System's CustomExternalForces (a restraint to a place: OpenMM's kernel takes the box as a launch argument, which
        // a graph would freeze, and its energy changes with a barostat's move): each one's expression compiled as OpenMM
        // compiles it (its ExpressionUtilities' code; OpenMM's own arithmetic) into a kernel that reads the box from the
        // device - the step kernel's, or a trial's - and the loop's positions, adds into f and, on a step that moves the
        // box, keeps each particle's force and the energy: before (extF, extE[0]) and at the trial (extF + 3 extN, extE[1])
        // (the same for a CustomBondForce, CustomAngleForce and CustomTorsionForce - arity 2 to 4: forces alone, inside a molecule)
        struct ExtForce { CUfunction fn = nullptr; int np = 0, base = 0, arity = 1; int* atom = nullptr; double *prm = nullptr, *glob = nullptr;   // (parameters in double: a kernel takes them at its precision)
                          int nE = 0, ng = 0; int *eAtom = nullptr, *eGroup = nullptr; double *eW = nullptr, *gSum = nullptr; void *gPos = nullptr, *gF = nullptr;   // (gPos, gF: the context's precision - float4, or double4 in a double context)   // (nE..: a CustomCentroidBondForce's groups)
                          void** tabs = nullptr; int cv = -1; bool rmsd = false; double refNorm = 0; };   // (rmsd: an RMSDForce - prm its centred reference, gSum its sums, eW its solve's output)   // (tabs: its tabulated functions' coefficients; cv: a collective variable of that CustomCVForce)
        struct CVForce { CUfunction fn = nullptr; int n = 0, first = 0; double *glob = nullptr, *g = nullptr; double* e = nullptr; void** tabs = nullptr; };
        std::vector<CVForce> cvs;
        // a CustomNonbondedForce: a pair kernel compiled from its expression over the engine's list, after the engine's own
        struct PairForce { CUfunction fn = nullptr; double *prm = nullptr, *glob = nullptr; unsigned long long* grp = nullptr; void** tabs = nullptr; int nper = 1; bool fold = false; CUfunction fnDirect = nullptr; CUfunction fnFused = nullptr, fnFusedE = nullptr; int* spRank = nullptr; int* spSlot = nullptr; int* spExStart = nullptr; int* spExAtom = nullptr; int* spExSlot = nullptr; int* aslot = nullptr; int nsp = 0, nex = 0; };   // (fnDirect: the few atoms of a sparse group's smaller sets against every slot, no list - spRank each atom's place among them or -1, spSlot their slots)   // (fold: in the engine's own pair kernel - this one for a group whose list overflowed alone)
        float2* ljTab = nullptr; int* ljClsAtom = nullptr; int ljNc = 0; int* ljScls = nullptr; int ljSlots = 0; bool ljSaid = false;   // (the engine's table: pairLJTable; ljScls: the slots' classes)
        bool directOnExc = false; std::function<void(size_t, cudaStream_t, bool)> directLaunch; std::function<void(size_t, cudaStream_t, bool)> listLaunch; cudaStream_t sPair = nullptr; cudaEvent_t evP0 = nullptr, evP1 = nullptr; bool listBeside = false; int fuseAt = -1; bool fusedRan = false, fuseSaid = false;   // (fuseAt: the force whose expression rides in the engine's own pair kernel, ommPairFused - fusedRan: this evaluation's engine pairs ran it)   // (listBeside: the list kernels forked beside the engine's pair kernel, on sPair - afterPairs joins them)   // (directOnExc: the step's own evaluation runs the direct passes on the exceptions' stream)
        struct PairSlots { void* sprm = nullptr; unsigned long long* sgrp = nullptr; int* rankS = nullptr; size_t bytes = 0; int slots = 0; };   // (rankS: a slot's place among a direct pass's few, -1 none, -2 no atom)   // (a pair force's parameters in slot order: ommSlotParams)
        std::vector<PairSlots> pairS;
        std::vector<PairForce> pairF; double pairVol = 0;   // (pairVol: their long-range corrections' coefficient - the energy times the volume)
        // (the custom forces' device arrays, in the order a build asks for them: a build that asks the same sizes again
        // writes into them - the graphs' pointers hold, and a changed parameter or table costs no capture)
        std::vector<std::pair<void*, size_t>> extBuf; unsigned long long termHash = 0; bool termsBuilt = false;
        static bool same(const ExtForce& a, const ExtForce& b) { return a.fn == b.fn && a.np == b.np && a.base == b.base && a.arity == b.arity && a.atom == b.atom && a.prm == b.prm && a.glob == b.glob && a.nE == b.nE && a.ng == b.ng &&
                                                                 a.eAtom == b.eAtom && a.eGroup == b.eGroup && a.eW == b.eW && a.gSum == b.gSum && a.gPos == b.gPos && a.gF == b.gF && a.tabs == b.tabs && a.cv == b.cv && a.rmsd == b.rmsd && a.refNorm == b.refNorm; }
        static bool same(const CVForce& a, const CVForce& b) { return a.fn == b.fn && a.n == b.n && a.first == b.first && a.glob == b.glob && a.g == b.g && a.e == b.e && a.tabs == b.tabs; }
        std::vector<ExtForce> ext; std::map<std::string, CUmodule> extModules; std::map<std::string, CUfunction> extKernels; int extN = 0; int* extAtom = nullptr; double* extF = nullptr; double* extE = nullptr;   // (extModules: a module by its source; extKernels: a kernel by its source and name)
        void releaseExt() { ext.clear(); cvs.clear(); pairF.clear(); pairVol = 0; ljTab = nullptr; ljClsAtom = nullptr; ljNc = 0; for (auto& b : extBuf) cudaFree(b.first); extBuf.clear(); extAtom = nullptr; extF = nullptr; extE = nullptr; extN = 0; }
        void releaseBuiltin() { for (void* p : {(void*)dB, (void*)dA, (void*)dT, (void*)pairs, (void*)dCmap, (void*)dCmapMap, (void*)dCmapCoeff, (void*)dCmapCoeffD, (void*)dRB}) if (p) cudaFree(p); dCmapCoeffD = nullptr; dRB = nullptr; nRB = 0; dB = nullptr; dA = nullptr; dT = nullptr; pairs = nullptr; dCmap = nullptr; dCmapMap = nullptr; dCmapCoeff = nullptr; nCmap = 0; ts.release(); termsBuilt = false; }
        void releaseTerms() { releaseExt(); releaseBuiltin(); }
        void release() { if (sPair) { cudaStreamDestroy(sPair); cudaEventDestroy(evP0); cudaEventDestroy(evP1); sPair = nullptr; } if (ljScls) cudaFree(ljScls); ljScls = nullptr; for (PairSlots& q : pairS) { if (q.sprm) cudaFree(q.sprm); if (q.sgrp) cudaFree(q.sgrp); if (q.rankS) cudaFree(q.rankS); } pairS.clear(); releaseTerms(); for (void* p : {(void*)fD, (void*)dSites, (void*)dLocal, (void*)dSym, (void*)dU, (void*)dShape, (void*)x, (void*)v, (void*)f, (void*)P, (void*)flags, (void*)bwork, (void*)span, (void*)ident}) if (p) cudaFree(p); dU = nullptr; }
    } nat;
    int seenParam = -1;
    static constexpr int NFL = 2 + omm::EXCAP;   // (a step's flags: relist, the overflow count, the overflow atoms)
    static constexpr int NATIVE_PRIORITY_MIN = 200000;   // (atoms: from here the loop's graphs keep the streams' priorities - the mesh's above the pairs')
    static constexpr float NATIVE_SPAN = 0.4f;   // (a bonded term this much of the box wide, where OpenMM takes it as it stands: the loop is left)
    bool nativeCore(std::string* why = nullptr) const {   // (all but the barostat: baroOn asks it)
        auto no = [&](const char* w) { if (why) *why = w; return false; };
        if (!nat.why.empty()) return no(nat.why.c_str());
        if (nat.off) return no("a bonded term without periodic boundary conditions came to 0.4 of the box wide");
        if (!graphable) return no("a force that cannot be captured into a graph");
        if (shared->links.size() != 1 || !shared->links[0]->nextIn) return no("not one omm force in the context");
        OmmNextIn N; if (!shared->links[0]->nextIn(N, false)) return no("the omm force's engine (not periodic, all pairs, another device's share, or its parts in separate force groups)");
        // (OpenMM's utilities' cutoff: its atoms reordered after a step - not under the loop, whose graphs leave its arrays
        // alone; so only where every such force is one the loop takes itself)
        if (cu.getNonbondedUtilities().getUseCutoff() && !pairForces) return no("a force with a cutoff of OpenMM's own (it reorders the atoms)");
        if (!cu.getUseMixedPrecision() && !cu.getUseDoublePrecision()) return no("not mixed or double precision");
        return true;
    }
    bool nativeOn(std::string* why = nullptr) const {
        if (!nativeCore(why)) return false;
        if (barostat && !baroOn()) { if (why) *why = "a barostat whose moves are OpenMM's own"; return false; }
        return true;
    }
    // (a double context: every force sum and the positions the custom kernels take are double - natF, the engine's sysPosD)
    bool dc() const { return cu.getUseDoublePrecision(); }
    void* natF() { return dc() ? (void*)nat.fD : (void*)nat.f; }
    void groupCentres(const Native::ExtForce& E, cudaStream_t s, const void* pos) {   // (pos null: the loop's x)
        if (!pos) ommGroupCentres<double3><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, nat.x, E.eAtom, E.eGroup, E.eW, E.gSum);
        else if (dc()) ommGroupCentres<double4><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, (const double4*)pos, E.eAtom, E.eGroup, E.eW, E.gSum);
        else ommGroupCentres<float4><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, (const float4*)pos, E.eAtom, E.eGroup, E.eW, E.gSum);
        if (dc()) ommGroupPos<double4><<<(E.ng + 127) / 128, 128, 0, s>>>(E.ng, E.gSum, (double4*)E.gPos, (double4*)E.gF);
        else ommGroupPos<float4><<<(E.ng + 127) / 128, 128, 0, s>>>(E.ng, E.gSum, (float4*)E.gPos, (float4*)E.gF);
    }
    void groupSpread(const Native::ExtForce& E, cudaStream_t s) {
        if (dc()) ommGroupSpread<double4><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, E.eAtom, E.eGroup, E.eW, (const double4*)E.gF, nat.fD);
        else ommGroupSpread<float4><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, E.eAtom, E.eGroup, E.eW, (const float4*)E.gF, nat.f);
    }
    void rmsdValue(const Native::ExtForce& E, cudaStream_t s, const void* pos, double* eOut) {
        if (dc()) ommRmsdSums<double4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const double4*)pos, E.gSum);
        else ommRmsdSums<float4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const float4*)pos, E.gSum);
        ommRmsdSolve<<<1, 1, 0, s>>>(E.np, E.refNorm, E.gSum, E.eW, eOut);
    }
    void rmsdForces(const Native::ExtForce& E, cudaStream_t s, const void* pos, const double* scale) {
        if (dc()) ommRmsdForces<double4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const double4*)pos, E.eW, nat.fD, scale);
        else ommRmsdForces<float4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const float4*)pos, E.eW, nat.f, scale);
    }
    // a CustomCVForce on stream s: the variables' values (each one's energy, forces off; a centroid's centres from the
    // loop's x or from pos), the expression's derivative by each (and its energy into eOut), then - forces - each
    // variable's forces again, scaled by it, into the loop's
    void cvLaunch(const Native::CVForce& C, cudaStream_t s, const void* pos, bool centresFromX, const double* boxD, const double* boxO, bool forces, double* eOut) {
        CK(cudaMemsetAsync(C.e, 0, C.n * 8, s));
        for (int k = 0; k < C.n; k++) {
            const Native::ExtForce& E = nat.ext[C.first + k]; if (!E.fn && !E.rmsd) continue;
            if (E.nE) groupCentres(E, s, centresFromX ? nullptr : pos);
            if (E.rmsd) { rmsdValue(E, s, pos, C.e + k); continue; }
            extLaunch(E, s, E.nE ? E.gPos : pos, boxD, boxO, nullptr, nullptr, C.e + k);
        }
        { const double* e = C.e; const double* gl = C.glob; double* g = C.g; void** tabs = C.tabs; void* args[] = {&e, &gl, &g, &tabs, &eOut};
          if (cuLaunchKernel(C.fn, 1, 1, 1, 1, 1, 1, 0, (CUstream)s, args, nullptr) != CUDA_SUCCESS) throw OpenMMException("OmmLangevinMiddleIntegrator: a CustomCVForce's kernel could not be launched"); }
        if (!forces) return;
        for (int k = 0; k < C.n; k++) {
            const Native::ExtForce& E = nat.ext[C.first + k]; if (!E.fn && !E.rmsd) continue;
            if (E.rmsd) { rmsdForces(E, s, pos, C.g + k); continue; }
            if (E.nE) { extLaunch(E, s, E.gPos, boxD, boxO, E.gF, nullptr, nullptr, C.g + k); groupSpread(E, s); }
            else extLaunch(E, s, pos, boxD, boxO, natF(), nullptr, nullptr, C.g + k);
        }
    }
    void extLaunch(const Native::ExtForce& E, cudaStream_t s, const void* pos, const double* boxD, const double* boxO, void* f, double* keep, double* e, const double* scale = nullptr) {
        int np = E.np; const int* atom = E.atom; const double *prm = E.prm, *glob = E.glob;
        void** tabs = E.tabs; void* args[] = {&np, &atom, &prm, &glob, &pos, &boxD, &boxO, &f, &keep, &e, &scale, &tabs};
        if (cuLaunchKernel(E.fn, (np + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s, args, nullptr) != CUDA_SUCCESS) throw OpenMMException("OmmLangevinMiddleIntegrator: a custom force's kernel could not be launched");
    }
    // the System's bonded forces as omm's terms (their parameters as the forces hold them now)
    // (true: the device's arrays or kernels are not those a captured graph holds)
    bool nativeBuild(ContextImpl& context, cudaStream_t gs) {
        const System& system = context.getSystem();
        CK(cudaStreamSynchronize(gs)); bool changed = false;
        std::vector<omm::BondTerm> hb; std::vector<omm::AngleTerm> ha; std::vector<omm::TorsionTerm> ht; std::vector<omm::ExceptionTerm> hx; std::vector<int2> pr;
        std::vector<omm::CmapTerm> hc; std::vector<omm::CmapMap> hm; std::vector<float> hcf; std::vector<double> hcfD; std::vector<omm::RBTerm> hr;
        for (int i = 0; i < system.getNumForces(); i++) {
            const Force& f = system.getForce(i); const bool plain = !f.usesPeriodicBoundaryConditions();
            if (!((intGroups >> f.getForceGroup()) & 1)) continue;
            // (a double context: the harmonic and torsion forces are compiled kernels in double, as a CustomCVForce's variables are - below; CMAP its own)
            if (dc() && !dynamic_cast<const CMAPTorsionForce*>(&f)) continue;
            if (auto* b = dynamic_cast<const HarmonicBondForce*>(&f))
                for (int k = 0; k < b->getNumBonds(); k++) { int p, q; double r0, kk; b->getBondParameters(k, p, q, r0, kk); hb.push_back({p, q, (float)r0, (float)kk}); if (plain) pr.push_back(make_int2(p, q)); }
            else if (auto* a = dynamic_cast<const HarmonicAngleForce*>(&f))
                for (int k = 0; k < a->getNumAngles(); k++) { int p, q, r; double t0, kk; a->getAngleParameters(k, p, q, r, t0, kk); ha.push_back({p, q, r, (float)t0, (float)kk}); if (plain) { pr.push_back(make_int2(p, q)); pr.push_back(make_int2(q, r)); } }
            else if (auto* t = dynamic_cast<const PeriodicTorsionForce*>(&f))
                for (int k = 0; k < t->getNumTorsions(); k++) { int p, q, r, u, per; double ph, kk; t->getTorsionParameters(k, p, q, r, u, per, ph, kk); ht.push_back({p, q, r, u, per, (float)ph, (float)kk});
                                                                if (plain) { pr.push_back(make_int2(p, q)); pr.push_back(make_int2(q, r)); pr.push_back(make_int2(r, u)); } }
            else if (auto* rb = dynamic_cast<const RBTorsionForce*>(&f))
                for (int k = 0; k < rb->getNumTorsions(); k++) { omm::RBTerm T; double c[6]; rb->getTorsionParameters(k, T.a[0], T.a[1], T.a[2], T.a[3], c[0], c[1], c[2], c[3], c[4], c[5]); for (int j = 0; j < 6; j++) T.c[j] = (float)c[j]; hr.push_back(T);
                                                              if (plain) for (int j = 0; j < 3; j++) pr.push_back(make_int2(T.a[j], T.a[j + 1])); }
            else if (auto* cm = dynamic_cast<const CMAPTorsionForce*>(&f)) {
                const int base = (int)hm.size();
                for (int m = 0; m < cm->getNumMaps(); m++) {
                    int size; std::vector<double> en; cm->getMapParameters(m, size, en);
                    std::vector<std::vector<double>> c; CMAPTorsionForceImpl::calcMapDerivatives(size, en, c);
                    hm.push_back({(int)hcf.size(), size});
                    for (int g = 0; g < size * size; g++) for (int k = 0; k < 16; k++) { hcf.push_back((float)c[g][k]); hcfD.push_back(c[g][k]); }
                }
                for (int k = 0; k < cm->getNumTorsions(); k++) {
                    omm::CmapTerm T; int m; cm->getTorsionParameters(k, m, T.a[0], T.a[1], T.a[2], T.a[3], T.a[4], T.a[5], T.a[6], T.a[7]); T.map = base + m; hc.push_back(T);
                    if (plain) for (int j : {0, 1, 2, 4, 5, 6}) pr.push_back(make_int2(T.a[j], T.a[j + 1]));
                }
            }
        }
        auto up = [](const void* h, size_t bytes) { void* d; CK(cudaMalloc(&d, std::max<size_t>(bytes, 8))); if (bytes) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); return d; };
        // the custom forces: a kernel an expression (with its parameters' names, the kind, whether periodic), the terms'
        // atoms and parameters as the forces hold them now. A bond's, an angle's and a torsion's geometry and forces
        // are OpenMM's own kernels' (bondForce.cc, angleForce.cc, torsionForce.cc), periodic or not as the force says.
        { std::vector<int> extAtoms; const std::vector<Native::ExtForce> oldExt = nat.ext; const std::vector<Native::CVForce> oldCvs = nat.cvs; const std::vector<Native::PairForce> oldPair = nat.pairF; const float2* oldLj = nat.ljTab; const int oldLjNc = nat.ljNc; const int* oldLjCls = nat.ljClsAtom; nat.ext.clear(); nat.cvs.clear(); nat.pairF.clear(); nat.pairVol = 0; nat.ljTab = nullptr; nat.ljClsAtom = nullptr; nat.ljNc = 0; size_t slot = 0;
          auto upR = [&](const void* h, size_t bytes) -> void* {
              const size_t b = std::max<size_t>(bytes, 8); void* d;
              if (slot < nat.extBuf.size() && nat.extBuf[slot].second == b) d = nat.extBuf[slot].first;
              else { changed = true; CK(cudaMalloc(&d, b)); if (slot < nat.extBuf.size()) { cudaFree(nat.extBuf[slot].first); nat.extBuf[slot] = {d, b}; } else nat.extBuf.push_back({d, b}); }
              slot++; if (bytes && h) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); return d;
          };
          // a compiled source's kernel (by the source itself: a tabulated function's shape is in it, its values are not)
          const std::string fDef = std::string("#define OMM_F ") + (dc() ? "double" : "float") + "\n";   // (the force sums' precision: the context's)
          auto kernelOf = [&](const std::string& src, const char* name) {
              const std::string key = src + '\0' + name; auto it = nat.extKernels.find(key);
              if (it == nat.extKernels.end()) { auto m = nat.extModules.find(src); if (m == nat.extModules.end()) m = nat.extModules.emplace(src, cu.createModule(src)).first;
                  it = nat.extKernels.emplace(key, cu.getKernel(m->second, name)).first; }
              return it->second;
          };
          // tabulated functions: OpenMM's placeholders for the parser, its coefficients on the device (a table a
          // pointer in tabs), and the names its generated code reads them by - macros over tabs, typed by the width
          struct Tables { std::map<std::string, Lepton::CustomFunction*> fns; std::vector<const TabulatedFunction*> tfs; std::vector<std::pair<std::string, std::string>> names; std::string defs; void** tabs = nullptr; };
          auto tables = [&](int count, const std::function<const TabulatedFunction&(int)>& get, const std::function<std::string(int)>& name, Tables& T) {
              std::vector<void*> ptrs;
              for (int q = 0; q < count; q++) {
                  const TabulatedFunction& tf = get(q); int width; const std::vector<float> cf = cu.getExpressionUtilities().computeFunctionCoefficients(tf, width);
                  if (width != 1 && width != 2 && width != 4) throw OpenMMException("OmmLangevinMiddleIntegrator: a tabulated function of a width not 1, 2 or 4");
                  T.fns[name(q)] = cu.getExpressionUtilities().getFunctionPlaceholder(tf); T.tfs.push_back(&tf); T.names.push_back({name(q), "ommTab" + std::to_string(q)});
                  T.defs += "#define ommTab" + std::to_string(q) + " ((const float" + (width == 1 ? std::string("") : std::to_string(width)) + "*) tabs[" + std::to_string(q) + "])\n";
                  ptrs.push_back(upR(cf.data(), cf.size() * 4));
              }
              if (count) T.tabs = (void**)upR(ptrs.data(), ptrs.size() * sizeof(void*));
          };
          // one force's kernel and arrays (inner: a CustomCVForce's collective variable - no part in a barostat's move)
          auto make = [&](const Force& f, Native::ExtForce& E, bool inner) -> bool {
              if (auto* rf = dynamic_cast<const RMSDForce*>(&f)) {   // (the listed atoms - every one where none is listed; the reference centred on them, OpenMM's way)
                  std::vector<int> at = rf->getParticles(); if (at.empty()) for (int a = 0; a < n; a++) at.push_back(a);
                  const std::vector<Vec3>& rp = rf->getReferencePositions(); Vec3 mean; for (int a : at) mean += rp[a]; mean /= (double)at.size();
                  std::vector<double> hr3(3 * at.size()); double norm = 0;
                  for (size_t k = 0; k < at.size(); k++) { const Vec3 q = rp[at[k]] - mean; for (int d = 0; d < 3; d++) { hr3[3 * k + d] = q[d]; norm += hr3[3 * k + d] * hr3[3 * k + d]; } }
                  E = Native::ExtForce{}; E.rmsd = true; E.np = (int)at.size(); E.arity = 2; E.refNorm = norm;
                  E.atom = (int*)upR(at.data(), at.size() * 4); E.prm = (double*)upR(hr3.data(), hr3.size() * 8);
                  E.gSum = (double*)upR(nullptr, 13 * 8); CK(cudaMemset(E.gSum, 0, 13 * 8)); E.eW = (double*)upR(nullptr, 16 * 8);
                  return true;
              }
              int arity = 0, kind = 0, np = 0, nper = 0, ng = 0; const CustomCompoundBondForce* compound = nullptr; const CustomCentroidBondForce* centroid = nullptr; std::string expr; std::vector<std::string> pn, gn; std::vector<int> atoms; std::vector<double> hp; std::vector<double> pv;
              // (the values OpenMM's own kernels compute with, so that a double context's loop is its step to rounding: its
              // harmonic, torsion and custom bond / angle / torsion / external kernels hold their parameters, and every custom
              // force its global parameters, in single precision in any context; compound and centroid bonds' per-bond ones in double)
              auto asFloat = [](std::vector<double>& v) { for (double& q : v) q = (double)(float)q; };
              auto take = [&](std::initializer_list<int> at) { for (int a : at) atoms.push_back(a); for (int j = 0; j < nper; j++) hp.push_back(pv[j]); };
              if (auto* ce = dynamic_cast<const CustomExternalForce*>(&f)) {
                  arity = 1; np = ce->getNumParticles(); nper = ce->getNumPerParticleParameters(); ng = ce->getNumGlobalParameters(); expr = ce->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(ce->getPerParticleParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(ce->getGlobalParameterName(k));
                  for (int k = 0; k < np; k++) { int a; ce->getParticleParameters(k, a, pv); asFloat(pv); take({a}); }
              } else if (auto* cb = dynamic_cast<const CustomBondForce*>(&f)) {
                  arity = 2; np = cb->getNumBonds(); nper = cb->getNumPerBondParameters(); ng = cb->getNumGlobalParameters(); expr = cb->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(cb->getPerBondParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(cb->getGlobalParameterName(k));
                  for (int k = 0; k < np; k++) { int a, b; cb->getBondParameters(k, a, b, pv); asFloat(pv); take({a, b}); }
              } else if (auto* ca = dynamic_cast<const CustomAngleForce*>(&f)) {
                  arity = 3; np = ca->getNumAngles(); nper = ca->getNumPerAngleParameters(); ng = ca->getNumGlobalParameters(); expr = ca->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(ca->getPerAngleParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(ca->getGlobalParameterName(k));
                  for (int k = 0; k < np; k++) { int a, b, c; ca->getAngleParameters(k, a, b, c, pv); asFloat(pv); take({a, b, c}); }
              } else if (auto* ct = dynamic_cast<const CustomTorsionForce*>(&f)) {
                  arity = 4; np = ct->getNumTorsions(); nper = ct->getNumPerTorsionParameters(); ng = ct->getNumGlobalParameters(); expr = ct->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(ct->getPerTorsionParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(ct->getGlobalParameterName(k));
                  for (int k = 0; k < np; k++) { int a, b, c, d; ct->getTorsionParameters(k, a, b, c, d, pv); asFloat(pv); take({a, b, c, d}); }
              } else if (auto* cc = dynamic_cast<const CustomCompoundBondForce*>(&f)) {
                  // (its functions of particles are rewritten by OpenMM as functions of points - prepareExpression - and
                  // the forces are the expression's derivatives by each particle's coordinates)
                  compound = cc; kind = 5; arity = cc->getNumParticlesPerBond(); np = cc->getNumBonds(); nper = cc->getNumPerBondParameters(); ng = cc->getNumGlobalParameters(); expr = cc->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(cc->getPerBondParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(cc->getGlobalParameterName(k));
                  std::vector<int> ps; for (int k = 0; k < np; k++) { cc->getBondParameters(k, ps, pv); for (int a : ps) atoms.push_back(a); for (int j = 0; j < nper; j++) hp.push_back(pv[j]); }
              }
              else if (auto* cg = dynamic_cast<const CustomCentroidBondForce*>(&f)) {
                  centroid = cg; kind = 5; arity = cg->getNumGroupsPerBond(); np = cg->getNumBonds(); nper = cg->getNumPerBondParameters(); ng = cg->getNumGlobalParameters(); expr = cg->getEnergyFunction();
                  for (int k = 0; k < nper; k++) pn.push_back(cg->getPerBondParameterName(k)); for (int k = 0; k < ng; k++) gn.push_back(cg->getGlobalParameterName(k));
                  std::vector<int> gs_; for (int k = 0; k < np; k++) { cg->getBondParameters(k, gs_, pv); for (int a : gs_) atoms.push_back(a); for (int j = 0; j < nper; j++) hp.push_back(pv[j]); }
              }
              else if (auto* hbf = dynamic_cast<const HarmonicBondForce*>(inner || dc() ? &f : nullptr)) {   // (as a CustomCVForce's variables: OpenMM's forms as expressions)
                  arity = 2; np = hbf->getNumBonds(); nper = 2; expr = "0.5*k*(r-r0)^2"; pn = {"r0", "k"}; pv.resize(2);
                  for (int k = 0; k < np; k++) { int a, b; hbf->getBondParameters(k, a, b, pv[0], pv[1]); asFloat(pv); take({a, b}); }
              } else if (auto* haf = dynamic_cast<const HarmonicAngleForce*>(inner || dc() ? &f : nullptr)) {
                  arity = 3; np = haf->getNumAngles(); nper = 2; expr = "0.5*k*(theta-theta0)^2"; pn = {"theta0", "k"}; pv.resize(2);
                  for (int k = 0; k < np; k++) { int a, b, c; haf->getAngleParameters(k, a, b, c, pv[0], pv[1]); asFloat(pv); take({a, b, c}); }
              } else if (auto* rbf = dynamic_cast<const RBTorsionForce*>(inner || dc() ? &f : nullptr)) {   // (OpenMM's angle is the dihedral less pi: its cosine the dihedral's, negated)
                  arity = 4; np = rbf->getNumTorsions(); nper = 6; expr = "c0-c1*ct+c2*ct^2-c3*ct^3+c4*ct^4-c5*ct^5; ct=cos(theta)"; pn = {"c0", "c1", "c2", "c3", "c4", "c5"}; pv.resize(6);
                  for (int k = 0; k < np; k++) { int a, b, c, d; rbf->getTorsionParameters(k, a, b, c, d, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5]); asFloat(pv); take({a, b, c, d}); }
              } else if (auto* ptf = dynamic_cast<const PeriodicTorsionForce*>(inner || dc() ? &f : nullptr)) {
                  arity = 4; np = ptf->getNumTorsions(); nper = 3; expr = "k*(1+cos(n*theta-theta0))"; pn = {"n", "theta0", "k"}; pv.resize(3);
                  for (int k = 0; k < np; k++) { int a, b, c, d, per; ptf->getTorsionParameters(k, a, b, c, d, per, pv[1], pv[2]); pv[0] = per; asFloat(pv);
                                                // (OpenMM's kernel multiplies k and the periodicity in single precision: that product here, over the periodicity)
                                                if (per) pv[2] = (double)((float)pv[2] * (float)per) / per; take({a, b, c, d}); }
              }
              if (!kind) kind = arity;
              if (!arity || !np) return false;
              const bool periodic = kind > 1 && f.usesPeriodicBoundaryConditions();
              CUfunction fn = nullptr; Tables TB;
              if (compound) tables(compound->getNumTabulatedFunctions(), [&](int q) -> const TabulatedFunction& { return compound->getTabulatedFunction(q); }, [&](int q) { return compound->getTabulatedFunctionName(q); }, TB);
              if (centroid) tables(centroid->getNumTabulatedFunctions(), [&](int q) -> const TabulatedFunction& { return centroid->getTabulatedFunction(q); }, [&](int q) { return centroid->getTabulatedFunctionName(q); }, TB);
              {
                  std::map<std::string, Lepton::CustomFunction*> fns = TB.fns; if (kind == 1) fns["periodicdistance"] = cu.getExpressionUtilities().getPeriodicDistancePlaceholder();
                  const Lepton::ParsedExpression en = centroid ? CustomCentroidBondForceImpl::prepareExpression(*centroid, fns).optimize() : compound ? CustomCompoundBondForceImpl::prepareExpression(*compound, fns).optimize() : Lepton::Parser::parse(expr, fns).optimize();
                  std::string geo, app;
                  std::map<std::string, Lepton::ParsedExpression> ex; std::map<std::string, std::string> vars;
                  ex["energy += "] = en;
                  if (kind == 5) for (int q = 1; q <= arity; q++) {
                      const std::string i_ = std::to_string(q);
                      for (const char* ax : {"x", "y", "z"}) { const std::string v = ax + i_; ex["real dEd" + v + " = "] = en.differentiate(v).optimize(); vars[v] = "pos" + i_ + "." + ax; }
                      geo += "    const int a" + i_ + " = atom[" + std::to_string(arity) + "*index+" + std::to_string(q - 1) + "];\n    const real4 pos" + i_ + " = posq[a" + i_ + "];\n";
                      app += "    OMM_SUB(a" + i_ + ", make_real3(dEdx" + i_ + ", dEdy" + i_ + ", dEdz" + i_ + "))\n";
                  }
                  else if (kind == 1) { ex["real dEdX = "] = en.differentiate("x").optimize(); ex["real dEdY = "] = en.differentiate("y").optimize(); ex["real dEdZ = "] = en.differentiate("z").optimize(); vars["x"] = "pos1.x"; vars["y"] = "pos1.y"; vars["z"] = "pos1.z"; }
                  else if (kind == 2) { ex["real dEdR = "] = en.differentiate("r").optimize(); vars["r"] = "r"; }
                  else { ex["real dEdAngle = "] = en.differentiate("theta").optimize(); vars["theta"] = "theta"; }
                  for (int k = 0; k < nper; k++) vars[pn[k]] = "((real) prm[" + std::to_string(nper) + "*ommI+" + std::to_string(k) + "])";
                  for (int k = 0; k < ng; k++) vars[gn[k]] = "((real) globals[" + std::to_string(k) + "])";
                  const std::string pbc = periodic ? "APPLY_PERIODIC_TO_DELTA" : "OMM_NO_PBC";
                  static const char* geometry[5] = {"", "    const int a1 = atom[index];\n    const real4 pos1 = posq[a1];\n",
                      // (bondForce.cc)
                      "    const int a1 = atom[2*index], a2 = atom[2*index+1];\n    const real4 pos1 = posq[a1], pos2 = posq[a2];\n"
                      "    real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);\n    OMM_PBC(delta)\n"
                      "    real r = SQRT(delta.x*delta.x + delta.y*delta.y + delta.z*delta.z);\n",
                      // (angleForce.cc)
                      "    const int a1 = atom[3*index], a2 = atom[3*index+1], a3 = atom[3*index+2];\n    const real4 pos1 = posq[a1], pos2 = posq[a2], pos3 = posq[a3];\n"
                      "    real3 v0 = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);\n    real3 v1 = make_real3(pos2.x-pos3.x, pos2.y-pos3.y, pos2.z-pos3.z);\n    OMM_PBC(v0)\n    OMM_PBC(v1)\n"
                      "    real3 cp = oX(v0, v1);\n    real rp = cp.x*cp.x + cp.y*cp.y + cp.z*cp.z;\n    rp = max(SQRT(rp), (real) 1.0e-06f);\n"
                      "    real r21 = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z;\n    real r23 = v1.x*v1.x + v1.y*v1.y + v1.z*v1.z;\n    real dotp = v0.x*v1.x + v0.y*v1.y + v0.z*v1.z;\n"
                      "    real cosine = min(max(dotp*RSQRT(r21*r23), (real) -1), (real) 1);\n    real theta = ACOS(cosine);\n",
                      // (torsionForce.cc)
                      "    const int a1 = atom[4*index], a2 = atom[4*index+1], a3 = atom[4*index+2], a4 = atom[4*index+3];\n    const real4 pos1 = posq[a1], pos2 = posq[a2], pos3 = posq[a3], pos4 = posq[a4];\n"
                      "    real3 v0 = make_real3(pos1.x-pos2.x, pos1.y-pos2.y, pos1.z-pos2.z);\n    real3 v1 = make_real3(pos3.x-pos2.x, pos3.y-pos2.y, pos3.z-pos2.z);\n    real3 v2 = make_real3(pos3.x-pos4.x, pos3.y-pos4.y, pos3.z-pos4.z);\n"
                      "    OMM_PBC(v0)\n    OMM_PBC(v1)\n    OMM_PBC(v2)\n"
                      "    real3 cp0 = oX(v0, v1);\n    real3 cp1 = oX(v1, v2);\n    real cosangle = oD(cp0, cp1)*RSQRT(oD(cp0, cp0)*oD(cp1, cp1));\n    real theta;\n"
                      "    if (cosangle > 0.99f || cosangle < -0.99f) {\n        real3 cross_prod = oX(cp0, cp1);\n        real scale = oD(cp0, cp0)*oD(cp1, cp1);\n"
                      "        theta = ASIN(SQRT(oD(cross_prod, cross_prod)/scale));\n        if (cosangle < 0)\n            theta = (real) 3.14159265358979323846-theta;\n    }\n    else\n        theta = ACOS(cosangle);\n"
                      "    theta = (oD(v0, cp1) >= 0 ? theta : -theta);\n"};
                  static const char* apply[5] = {"", "    real3 force1 = make_real3(-dEdX, -dEdY, -dEdZ);\n    if (keep) { keep[3*index] = force1.x; keep[3*index+1] = force1.y; keep[3*index+2] = force1.z; }\n    OMM_ADD(a1, force1)\n",
                      "    dEdR = (r > 0) ? (dEdR / r) : 0;\n    real3 force1 = oS(delta, dEdR);\n    OMM_ADD(a1, force1)\n    OMM_SUB(a2, force1)\n",
                      "    real3 force1 = oS(oX(v0, cp), dEdAngle/(r21*rp));\n    real3 force3 = oS(oX(cp, v1), dEdAngle/(r23*rp));\n    OMM_ADD(a1, force1)\n    OMM_SUB(a2, oA(force1, force3))\n    OMM_ADD(a3, force3)\n",
                      "    real normCross1 = oD(cp0, cp0);\n    real normSqrBC = oD(v1, v1);\n    real normBC = SQRT(normSqrBC);\n    real normCross2 = oD(cp1, cp1);\n    real dp = RECIP(normSqrBC);\n"
                      "    real4 ff = make_real4((-dEdAngle*normBC)/normCross1, oD(v0, v1)*dp, oD(v2, v1)*dp, (dEdAngle*normBC)/normCross2);\n"
                      "    real3 force1 = oS(cp0, ff.x);\n    real3 force4 = oS(cp1, ff.w);\n    real3 sv = oA(oS(force1, ff.y), oS(force4, -ff.z));\n"
                      "    OMM_ADD(a1, force1)\n    OMM_ADD(a2, oA(sv, oS(force1, -1)))\n    OMM_SUB(a3, oA(sv, force4))\n    OMM_ADD(a4, force4)\n"};
                  const std::string src = fDef + "#ifndef M_PI\n#define M_PI 3.14159265358979323846\n#endif\n" + CudaKernelSources::vectorOps + CommonKernelSources::pointFunctions + TB.defs + std::string(
                      "#define OMM_NO_PBC(d)\n#define OMM_PBC(d) ") + pbc + "(d)\n"
                      "#define OMM_ADD(a_, v_) if (f) { const real3 w_ = v_; atomicAdd(&f[4*(a_)], (OMM_F) (sc_*w_.x)); atomicAdd(&f[4*(a_)+1], (OMM_F) (sc_*w_.y)); atomicAdd(&f[4*(a_)+2], (OMM_F) (sc_*w_.z)); }\n"
                      "#define OMM_SUB(a_, v_) if (f) { const real3 w_ = v_; atomicAdd(&f[4*(a_)], (OMM_F) (-sc_*w_.x)); atomicAdd(&f[4*(a_)+1], (OMM_F) (-sc_*w_.y)); atomicAdd(&f[4*(a_)+2], (OMM_F) (-sc_*w_.z)); }\n"
                      "__device__ real3 oX(real3 a, real3 b) { return make_real3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }\n"
                      "__device__ real oD(real3 a, real3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }\n"
                      "__device__ real3 oS(real3 a, real b) { return make_real3(a.x*b, a.y*b, a.z*b); }\n"
                      "__device__ real3 oA(real3 a, real3 b) { return make_real3(a.x+b.x, a.y+b.y, a.z+b.z); }\n"
                      "extern \"C\" __global__ void ommCustom(int np, const int* __restrict__ atom, const double* __restrict__ prm, const double* __restrict__ globals,\n"
                      "        const real4* __restrict__ posq, const double* __restrict__ boxD, const double* __restrict__ boxO, OMM_F* f, double* __restrict__ keep, double* eOut, const double* scale, void** tabs) {\n"
                      "    const int index = blockIdx.x*blockDim.x+threadIdx.x;\n    if (index >= np) return;\n    const int ommI = index;\n    const real sc_ = scale ? (real) *scale : 1;\n"
                      "    const real4 periodicBoxSize = make_real4((real) boxD[0], (real) boxD[1], (real) boxD[2], 0);\n"
                      "    const real4 invPeriodicBoxSize = make_real4((real) (1/boxD[0]), (real) (1/boxD[1]), (real) (1/boxD[2]), 0);\n"
                      "    const real4 periodicBoxVecX = make_real4(periodicBoxSize.x, 0, 0, 0);\n"
                      "    const real4 periodicBoxVecY = make_real4((real) boxO[0], periodicBoxSize.y, 0, 0);\n"
                      "    const real4 periodicBoxVecZ = make_real4((real) boxO[1], (real) boxO[2], periodicBoxSize.z, 0);\n" + (kind == 5 ? geo : std::string(geometry[kind])) + "    mixed energy = 0;\n" +
                      cu.getExpressionUtilities().createExpressions(ex, vars, TB.tfs, TB.names, "temp", "real", periodic) +
                      (kind == 5 ? app : std::string(apply[kind])) + "    if (eOut) atomicAdd(eOut, (double) energy);\n}\n";
                  fn = kernelOf(src, "ommCustom");
              }
              E = Native::ExtForce{}; E.fn = fn; E.tabs = TB.tabs; E.np = np; E.arity = kind == 1 && !inner ? 1 : 2; E.base = (int)extAtoms.size();   // (arity: 1 a CustomExternalForce - the barostat's; else a bonded one)
              std::vector<double> hg(ng); for (int k = 0; k < ng; k++) hg[k] = (double)(float)context.getParameter(gn[k]);   // (globals too)
              E.atom = (int*)upR(atoms.data(), atoms.size() * 4); E.prm = (double*)upR(hp.data(), hp.size() * 8); E.glob = (double*)upR(hg.data(), hg.size() * 8);
              if (kind == 1 && !inner) extAtoms.insert(extAtoms.end(), atoms.begin(), atoms.end());
              if (centroid) {   // (the groups: each atom's normalised weight, OpenMM's)
                  std::vector<std::vector<double>> wts; CustomCentroidBondForceImpl::computeNormalizedWeights(*centroid, system, wts);
                  std::vector<int> ea, eg; std::vector<double> ew; std::vector<int> ps; std::vector<double> ws;
                  for (int g = 0; g < centroid->getNumGroups(); g++) { centroid->getGroupParameters(g, ps, ws); for (size_t k = 0; k < ps.size(); k++) { ea.push_back(ps[k]); eg.push_back(g); ew.push_back(wts[g][k]); } }
                  E.nE = (int)ea.size(); E.ng = centroid->getNumGroups();
                  E.eAtom = (int*)upR(ea.data(), ea.size() * 4); E.eGroup = (int*)upR(eg.data(), eg.size() * 4); E.eW = (double*)upR(ew.data(), ew.size() * 8);
                  E.gSum = (double*)upR(nullptr, 3 * (size_t)E.ng * 8); CK(cudaMemset(E.gSum, 0, 3 * (size_t)E.ng * 8)); E.gPos = upR(nullptr, E.ng * (dc() ? sizeof(double4) : sizeof(float4))); E.gF = upR(nullptr, E.ng * (dc() ? sizeof(double4) : sizeof(float4)));
              }
              return true;
          };
          for (int i = 0; i < system.getNumForces(); i++) {
              const Force& f = system.getForce(i);
              if (!((intGroups >> f.getForceGroup()) & 1)) continue;
              if (auto* cn = dynamic_cast<const CustomNonbondedForce*>(&f)) {
                  // the pair kernel: the engine's list a group a warp (each entry's image, its mask of the group's atoms in
                  // reach and not excluded), the expression and its derivative by r a pair inside the force's own cutoff -
                  // OpenMM's switching function, its interaction groups (a pair once a group that holds it) - forces into
                  // the engine's slots, the energy into the engine's. A group whose list overflowed its room (the engine
                  // takes its pairs from the columns until the host grows the list): every later slot, by the nearest image
                  const int nper0 = cn->getNumPerParticleParameters(), ncv = cn->getNumComputedValues(), nper = nper0 + ncv, ng = cn->getNumGlobalParameters();   // (a computed value: one more parameter a particle)
                  Tables TB; tables(cn->getNumTabulatedFunctions(), [&](int q) -> const TabulatedFunction& { return cn->getTabulatedFunction(q); }, [&](int q) { return cn->getTabulatedFunctionName(q); }, TB);
                  const Lepton::ParsedExpression en = Lepton::Parser::parse(cn->getEnergyFunction(), TB.fns).optimize();
                  std::map<std::string, Lepton::ParsedExpression> ex; std::map<std::string, std::string> vars;
                  ex["real ommE = "] = en; ex["real dEdR = "] = en.differentiate("r").optimize(); vars["r"] = "r";
                  for (int k = 0; k < nper; k++) { std::string nm, ex_; if (k < nper0) nm = cn->getPerParticleParameterName(k); else cn->getComputedValueParameters(k - nper0, nm, ex_);
                                                   vars[nm + "1"] = "((real) pi_[" + std::to_string(k) + "])"; vars[nm + "2"] = "((real) pj_[" + std::to_string(k) + "])"; }
                  std::vector<double> hg(ng); for (int k = 0; k < ng; k++) { vars[cn->getGlobalParameterName(k)] = "gl[" + std::to_string(k) + "]"; hg[k] = (double)(float)context.getParameter(cn->getGlobalParameterName(k)); }
                  // (of Lennard-Jones form with the omm force's cutoff and switch: into the engine's pair kernel - one such force, a single-precision engine)
                  bool fold = false; std::vector<int> hcls; std::vector<float2> htab; int nc = 0;
                  { const OmmNonbondedForce* of = nullptr; for (int q = 0; q < system.getNumForces(); q++) if (auto* o = dynamic_cast<const OmmNonbondedForce*>(&system.getForce(q))) of = o;
                    const omm::Nonbonded& enb = *shared->links[0]->nb;
                    if (of && !nat.ljTab && !dc() && !enb.prm.dbl && !enb.prm.ljpme) fold = pairLJTable(*cn, context, *of, *shared->links[0], hcls, htab, nc); }
                  if (fold) {   // (the engine's every pair path takes the table - its list, its overflow atoms, a group past its room: no kernel of this force's own)
                      nat.ljTab = (float2*)upR(htab.data(), htab.size() * sizeof(float2)); nat.ljClsAtom = (int*)upR(hcls.data(), hcls.size() * 4); nat.ljNc = nc;
                      if (!nat.ljSaid) { nat.ljSaid = true; fprintf(stderr, "OmmLangevinMiddleIntegrator: the System's CustomNonbondedForce is a Lennard-Jones table of %d classes: in omm's own pair kernel\n", nc); }
                      if (cn->getUseLongRangeCorrection()) nat.pairVol += pairLongRange(*cn, context);
                      continue;
                  }
                  // (sparse: every interaction group has a set of under a twentieth of the atoms - an alchemical term's few against the rest)
                  bool sparse = cn->getNumInteractionGroups() > 0;
                  std::set<int> special;   // (the union of each group's smaller set: every pair a group holds has one of these)
                  for (int q = 0; q < cn->getNumInteractionGroups(); q++) { std::set<int> s1, s2; cn->getInteractionGroupParameters(q, s1, s2); if (20 * std::min(s1.size(), s2.size()) >= (size_t)n) sparse = false; for (int a : (s1.size() <= s2.size() ? s1 : s2)) special.insert(a); }
                  // (direct: so few of them that each against every slot - by the nearest image, no list - is cheaper than walking the list)
                  // (their excluded partners, as a list of atoms each - slots once a graph - in the kernel's shared memory)
                  std::vector<int> spExStart, spEx;
                  if (sparse && special.size() <= 128) { std::vector<std::vector<int>> exOf(n); for (int k = 0; k < cn->getNumExclusions(); k++) { int a, b; cn->getExclusionParticles(k, a, b); if (special.count(a)) exOf[a].push_back(b); if (special.count(b)) exOf[b].push_back(a); }
                      for (int a : special) { spExStart.push_back((int)spEx.size()); spEx.insert(spEx.end(), exOf[a].begin(), exOf[a].end()); } spExStart.push_back((int)spEx.size()); }
                  // (and its shared memory under the 48 KB a block takes statically: the special atoms' positions, forces, parameters, group bits and exclusions - a double context's at 8 bytes)
                  const size_t rb = dc() ? 8 : 4, spBytes = special.size() * (7 * rb + std::max(nper, 1) * rb + 16) + (special.size() + 1 + spEx.size()) * 4 + 6 * rb;
                  const bool direct = sparse && !special.empty() && special.size() <= 128 && spEx.size() <= 4096 && spBytes <= 48 * 1024;   // (none special - a group with an empty set - takes the list kernel, which finds nothing)
                  char num[768]; const double rc = cn->getCutoffDistance(), rs = cn->getSwitchingDistance();
                  snprintf(num, sizeof num, "#define OMM_RC2 ((real) %.17g)\n#define OMM_RS ((real) %.17g)\n#define OMM_RC ((real) %.17g)\n#define OMM_SWITCH %d\n#define OMM_NPER %d\n#define OMM_GROUPS %d\n#define OMM_FT %s\n#define OMM_BOX %s\n#define OMM_PT %s\n#define OMM_NG %d\n#define OMM_ISW ((real) %.17g)\n#define OMM_SPARSE %d\n#define OMM_GOVONLY %d\n#define OMM_NSP %d\n#define OMM_NEX %d\n", rc * rc, rs, rc, cn->getUseSwitchingFunction() ? 1 : 0, std::max(nper, 1), cn->getNumInteractionGroups() ? 1 : 0, shared->links[0]->nb->prm.dbl ? "double" : "float", dc() ? "double" : "float", dc() ? "double" : "float", std::max(ng, 1), cn->getUseSwitchingFunction() ? 1 / (rc - rs) : 0.0, sparse ? 1 : 0, 0, direct ? (int)special.size() : 1, direct ? std::max((int)spEx.size(), 1) : 1);   // (OMM_PT: the parameters' precision, the context's)   // (OMM_BOX: the box the images are shifted by - the engine's double constants in a double context)   // (OMM_FT: the engine's slots' forces - double where its accuracy asks)
                  // (fused: the expression evaluated inside a copy of the engine's own pair kernel - its Coulomb and Lennard-Jones
                  // terms with this force's, one walk of the list for both, where the list kernel was a second walk: a float
                  // engine and context, the list's every entry - not a sparse or direct force's few)
                  std::string fdef = "#define OMM_FUSE 0\n";
                  { const omm::Nonbonded& fe = *shared->links[0]->nb; const omm::PairConsts& EP = *fe.hPC;
                    if (!dc() && !fe.prm.dbl && !fe.prm.ljpme && !sparse && !direct) {
                        char fb[1024]; snprintf(fb, sizeof fb, "#define OMM_FUSE 1\n#define OMM_ERC2 ((float) %.9g)\n#define OMM_EIRC2 ((float) %.9g)\n#define OMM_EIRC ((float) %.9g)\n#define OMM_KC ((float) %.9g)\n#define OMM_ESW %d\n#define OMM_ERSW ((float) %.9g)\n#define OMM_EISW ((float) %.9g)\n",
                                 EP.rc2, EP.inv_rc2, EP.inv_rc, EP.k_coul, EP.swOn, EP.rsw, EP.invSw);
                        fdef = fb; fdef += "__constant__ float OMM_PG[8] = {"; for (int q = 0; q < 8; q++) { char t[40]; snprintf(t, sizeof t, "(float) %.9g%s", EP.pg[q], q < 7 ? ", " : "};\n"); fdef += t; }
                        fdef += "__constant__ float OMM_DPGS[8] = {"; for (int q = 0; q < 8; q++) { char t[40]; snprintf(t, sizeof t, "(float) %.9g%s", EP.dpgs[q], q < 7 ? ", " : "};\n"); fdef += t; }
                        static_assert(omm::NPG == 8, "the fused kernel's polynomials: eight terms"); } }
                  // The kernel, as the engine's own pair kernel: the group's atoms and parameters in shared memory (a
                  // broadcast), a lane an entry of each 32 - the next entry's position and parameters loaded a pass ahead -
                  // and every one of the group's eight atoms computed, an excluded or out-of-range pair a zero by select
                  // (a warp's lanes hold different masks: a branch a pair ran whenever any lane took it).
                  const std::string src = std::string(num) + fdef + TB.defs +
                      "__device__ __forceinline__ real ommPairF(real r2, const OMM_PT* pi_, const OMM_PT* pj_, const real* gl, void** tabs, real& en_) {\n    const real r = SQRT(r2);\n" +
                      cu.getExpressionUtilities().createExpressions(ex, vars, TB.tfs, TB.names, "temp") + R"OMM(
#if OMM_SWITCH
    { const real t = max((r-OMM_RS)*OMM_ISW, (real) 0); const real sw = 1+t*t*t*(-10+t*(15-t*6)); const real dsw = t*t*(-30+t*(60-t*30))*OMM_ISW; dEdR = sw*dEdR + ommE*dsw; ommE *= sw; }   // (no branch: under the switch t is 0)
#endif
    en_ = ommE;
    return -dEdR/r;
}
extern "C" __global__ void ommPair(int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP,
        const real4* __restrict__ spos, const int* __restrict__ slotAtom, const OMM_BOX* __restrict__ box, const OMM_PT* __restrict__ sprm, const double* __restrict__ globals, void** tabs,
        const unsigned long long* __restrict__ sgrp, OMM_FT* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList) {
    __shared__ real4 ip[4][8]; __shared__ OMM_PT iq[4][8*OMM_NPER];
#if OMM_GROUPS
    __shared__ unsigned long long ig[4][16];
#endif
#if OMM_GOVONLY
    if (govf[ngroups] == 0) return;   // (the engine's own kernel takes this force: here only a group whose list overflowed its room - none now)
#endif
    const int g = (blockIdx.x*blockDim.x+threadIdx.x) >> 5, l = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const bool live = g < ngroups;
    if (live && l < 8) {
        const int s = g*8+l; ip[wl][l] = spos[s];
        for (int q = 0; q < OMM_NPER; q++) iq[wl][l*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q];
#if OMM_GROUPS
        ig[wl][2*l] = sgrp[2*s]; ig[wl][2*l+1] = sgrp[2*s+1];
#endif
    }
    __syncthreads();
    if (!live) return;
#if OMM_GOVONLY
    if (!govf[g]) return;
#endif
    real gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (real) globals[q];
    const int lcap = *lcapP; const real ax = box[0], by = box[1], cz = box[2], bx = box[6], cx = box[7], cy = box[8];
    real fi[8][3]; real e = 0;
#pragma unroll
    for (int a = 0; a < 8; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0;
#if OMM_GROUPS
    unsigned long long all1 = 0ull, all2 = 0ull;   // (the groups' sets any of this group's atoms is in)
#pragma unroll
    for (int a = 0; a < 8; a++) { all1 |= ig[wl][2*a]; all2 |= ig[wl][2*a+1]; }
    if (!govf[g] && all1 == 0ull && all2 == 0ull) return;   // (none of its atoms in any group: nothing here, and its later partners' forces are theirs to list)
#endif
    if (!govf[g]) {
        const int len = llen[g]; const size_t base = (size_t) g*lcap;
        int k = l, ent = 0; unsigned int ex = 0;
        if (k < len) { ent = list[base+k]; ex = lexcl[base+k]; }
        real4 pjn; OMM_PT qn[OMM_NPER];
#if !OMM_SPARSE
        pjn = spos[ent >> 6];
#pragma unroll
        for (int q = 0; q < OMM_NPER; q++) qn[q] = sprm[(size_t) (ent >> 6)*OMM_NPER+q];
#endif
#if OMM_GROUPS
        unsigned long long gn1 = sgrp[2*(ent >> 6)], gn2 = sgrp[2*(ent >> 6)+1];
#endif
        for (; k < len; k += 32) {
            const int sj = ent >> 6, code = ent & 63; const unsigned int exc = ex; real4 pj = pjn; OMM_PT qj[OMM_NPER];
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = qn[q];
#if OMM_GROUPS
            const unsigned long long j1 = gn1, j2 = gn2;
#endif
            if (k + 32 < len) {
                ent = list[base+k+32]; ex = lexcl[base+k+32];
#if !OMM_SPARSE
                pjn = spos[ent >> 6];
#pragma unroll
                for (int q = 0; q < OMM_NPER; q++) qn[q] = sprm[(size_t) (ent >> 6)*OMM_NPER+q];
#endif
#if OMM_GROUPS
                gn1 = sgrp[2*(ent >> 6)]; gn2 = sgrp[2*(ent >> 6)+1];
#endif
            }
#if OMM_GROUPS
            if (((all1 & j2) | (all2 & j1)) == 0ull) continue;   // (no group holds a pair of this entry with the group's atoms)
#endif
#if OMM_SPARSE
            pj = spos[sj];   // (few entries come this far: theirs loaded here, not a pass ahead for every entry)
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
#endif
            const real s1 = (real) (code/9-2), s2 = (real) (code/3%3-1), s3 = (real) (code%3-1);
            pj.x += s1*ax+s2*bx+s3*cx; pj.y += s2*by+s3*cy; pj.z += s3*cz;
            real gx = 0, gy = 0, gz = 0;
#pragma unroll
            for (int a = 0; a < 8; a++) {
                const real4 pi = ip[wl][a]; const real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z; const real r2 = dx*dx+dy*dy+dz*dz;
                bool on = ((exc >> a) & 1u) && r2 < OMM_RC2; real m_ = 1;
#if OMM_GROUPS
                { const int c_ = __popcll((ig[wl][2*a] & j2) | (ig[wl][2*a+1] & j1)); on = on && c_ > 0; m_ = (real) c_; }
#endif
                real en_; real fr = ommPairF(on ? r2 : OMM_RC2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                fr = on ? m_*fr : (real) 0; e += on ? m_*en_ : (real) 0;
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], (OMM_FT) gx); atomicAdd(&force[4*sj+1], (OMM_FT) gy); atomicAdd(&force[4*sj+2], (OMM_FT) gz); }
        }
    } else {   // (its list past its room: every later slot, by the nearest image, the exclusions from the atoms' own)
        int ia[8]; for (int a = 0; a < 8; a++) ia[a] = slotAtom[g*8+a];
        for (int sj = l; sj < nslots; sj += 32) {
            const int aj = slotAtom[sj]; if (aj < 0 || (sj >> 3) < g) continue;
            const real4 pj = spos[sj]; OMM_PT qj[OMM_NPER]; for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
            real gx = 0, gy = 0, gz = 0;
            for (int a = 0; a < 8; a++) {
                const int si = g*8+a, ai = ia[a]; if (ai < 0 || ((sj >> 3) == g && sj >= si)) continue;
                bool excl = false; for (int q = exStart[ai]; q < exStart[ai+1]; q++) excl |= exList[q] == aj;
                if (excl) continue;
                const real4 pi = ip[wl][a]; real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
                real s = rint(dz/cz); dz -= s*cz; dy -= s*cy; dx -= s*cx; s = rint(dy/by); dy -= s*by; dx -= s*bx; dx -= ax*rint(dx/ax);
                const real r2 = dx*dx+dy*dy+dz*dz; real m_ = 1;
#if OMM_GROUPS
                m_ = (real) __popcll((ig[wl][2*a] & sgrp[2*sj+1]) | (ig[wl][2*a+1] & sgrp[2*sj]));
#endif
                if (r2 < OMM_RC2 && m_ > 0) { real en_; const real fr = m_*ommPairF(r2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                    e += m_*en_; fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz; }
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], (OMM_FT) gx); atomicAdd(&force[4*sj+1], (OMM_FT) gy); atomicAdd(&force[4*sj+2], (OMM_FT) gz); }
        }
    }
#pragma unroll
    for (int a = 0; a < 8; a++) for (int c = 0; c < 3; c++) { real v = fi[a][c]; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); fi[a][c] = v; }
    if (l < 8) { real vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[4*(g*8+l)], (OMM_FT) vx); atomicAdd(&force[4*(g*8+l)+1], (OMM_FT) vy); atomicAdd(&force[4*(g*8+l)+2], (OMM_FT) vz); }
    if (energy) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0) atomicAdd(energy, ed); }
}
// (a sparse group's few atoms against every slot - their slots found once a graph, ommSpSlots: a thread a slot j against
// all of them, by the nearest image - a pair of two of them taken by the later one's thread alone - their forces summed a
// warp at a time)
extern "C" __global__ void ommPairDirect(int nslots, const real4* __restrict__ spos, const OMM_BOX* __restrict__ box, const OMM_PT* __restrict__ sprm,
        const double* __restrict__ globals, void** tabs, const unsigned long long* __restrict__ sgrp, OMM_FT* force, double* energy,
        const int* __restrict__ rankS, const int* __restrict__ spSlot, const int* __restrict__ spExStart, const int* __restrict__ spExSlot) {
    __shared__ real4 sp[OMM_NSP]; __shared__ OMM_PT sq[OMM_NSP*OMM_NPER]; __shared__ unsigned long long sg[2*OMM_NSP]; __shared__ real sf[OMM_NSP][3];
    __shared__ int sxs[OMM_NSP+1], sxl[OMM_NEX]; __shared__ real sbox[6];   // (sxs, sxl: their excluded partners, as slots; sbox: their box's centre and half extents)
    for (int k = threadIdx.x; k < OMM_NSP; k += blockDim.x) { const int s = spSlot[k]; sp[k] = spos[s]; sg[2*k] = sgrp[2*s]; sg[2*k+1] = sgrp[2*s+1];
        for (int q = 0; q < OMM_NPER; q++) sq[k*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q]; sf[k][0] = sf[k][1] = sf[k][2] = 0; }
    for (int k = threadIdx.x; k <= OMM_NSP; k += blockDim.x) sxs[k] = spExStart[k];
    for (int k = threadIdx.x; k < OMM_NEX; k += blockDim.x) sxl[k] = spExSlot[k];
    const real ax = box[0], by = box[1], cz = box[2], ix = box[3], iy = box[4], iz = box[5], bx = box[6], cx = box[7], cy = box[8];   // (box[3..5]: the inverse lengths)
    const bool rect = bx == 0 && cx == 0 && cy == 0;
    __syncthreads();
    if (threadIdx.x < 32) {   // (their box, each relative to the first by the nearest image: a warp's reduction)
        real lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        for (int k = threadIdx.x; k < OMM_NSP; k += 32) { real dx = sp[k].x-sp[0].x, dy = sp[k].y-sp[0].y, dz = sp[k].z-sp[0].z;
            real t = rint(dz*iz); dz -= t*cz; dy -= t*cy; dx -= t*cx; t = rint(dy*iy); dy -= t*by; dx -= t*bx; dx -= ax*rint(dx*ix);
            lo[0] = min(lo[0], dx); lo[1] = min(lo[1], dy); lo[2] = min(lo[2], dz); hi[0] = max(hi[0], dx); hi[1] = max(hi[1], dy); hi[2] = max(hi[2], dz); }
        for (int c = 0; c < 3; c++) for (int o = 16; o; o >>= 1) { lo[c] = min(lo[c], __shfl_xor_sync(0xffffffffu, lo[c], o)); hi[c] = max(hi[c], __shfl_xor_sync(0xffffffffu, hi[c], o)); }
        if (threadIdx.x == 0) { sbox[0] = sp[0].x+(lo[0]+hi[0])/2; sbox[1] = sp[0].y+(lo[1]+hi[1])/2; sbox[2] = sp[0].z+(lo[2]+hi[2])/2; sbox[3] = (hi[0]-lo[0])/2; sbox[4] = (hi[1]-lo[1])/2; sbox[5] = (hi[2]-lo[2])/2; }
    }
    __syncthreads();
    const int j = blockIdx.x*blockDim.x+threadIdx.x, l = threadIdx.x & 31;
    const int rj = j < nslots ? rankS[j] : -2; const bool live = rj > -2;   // (-2: no atom in the slot)
    const unsigned lv = __ballot_sync(0xffffffffu, live); bool skip = !lv;   // (skip: the whole warp's - no return, the block's barrier below)
    real4 pj = live ? spos[j] : make_real4(0, 0, 0, 0);
    if (rect && !skip) {   // (the warp's own box at these positions: past the cutoff from theirs, nothing more read - most warps, since the slots are in space's order)
        const int lead = __ffs(lv)-1; real4 p0; p0.x = __shfl_sync(0xffffffffu, pj.x, lead); p0.y = __shfl_sync(0xffffffffu, pj.y, lead); p0.z = __shfl_sync(0xffffffffu, pj.z, lead);
        real d[3] = {pj.x-p0.x, pj.y-p0.y, pj.z-p0.z}; d[0] -= ax*rint(d[0]*ix); d[1] -= by*rint(d[1]*iy); d[2] -= cz*rint(d[2]*iz);
        real lo[3], hi[3]; for (int c = 0; c < 3; c++) { lo[c] = live ? d[c] : (real) 1e30; hi[c] = live ? d[c] : (real) -1e30;
            for (int o = 16; o; o >>= 1) { lo[c] = min(lo[c], __shfl_xor_sync(0xffffffffu, lo[c], o)); hi[c] = max(hi[c], __shfl_xor_sync(0xffffffffu, hi[c], o)); } }
        const real L[3] = {ax, by, cz}, IL[3] = {ix, iy, iz}, c0[3] = {p0.x, p0.y, p0.z}; real gap2 = 0;
        for (int c = 0; c < 3; c++) { real D = c0[c]+(lo[c]+hi[c])/2-sbox[c]; D -= L[c]*rint(D*IL[c]); const real g = max(fabs(D)-(hi[c]-lo[c])/2-sbox[3+c], (real) 0); gap2 += g*g; }
        skip = gap2 >= OMM_RC2;
    }
    if (!skip) {
    real gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (real) globals[q];
    OMM_PT qj[OMM_NPER]; unsigned long long j1 = 0ull, j2 = 0ull;
    for (int q = 0; q < OMM_NPER; q++) qj[q] = live ? sprm[(size_t) j*OMM_NPER+q] : (OMM_PT) 0;
    if (live) { j1 = sgrp[2*j]; j2 = sgrp[2*j+1]; }
    real gx = 0, gy = 0, gz = 0, e = 0;
    for (int k = 0; k < OMM_NSP; k++) {   // (not split over a grid's y: each split repeats the warp's box, and beside the engine's pairs the threads were not short)
        const real4 pi = sp[k]; real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
        real t = rint(dz*iz); dz -= t*cz; dy -= t*cy; dx -= t*cx; t = rint(dy*iy); dy -= t*by; dx -= t*bx; dx -= ax*rint(dx*ix);
        const real r2 = dx*dx+dy*dy+dz*dz;
        const int c_ = __popcll((sg[2*k] & j2) | (sg[2*k+1] & j1));
        bool on = live && c_ > 0 && r2 < OMM_RC2 && (rj < 0 || k < rj);
        if (on) for (int q = sxs[k]; q < sxs[k+1]; q++) on = on && sxl[q] != j;
        if (!__any_sync(0xffffffffu, on)) continue;
        real en_; real fr = ommPairF(on ? r2 : OMM_RC2, &sq[k*OMM_NPER], qj, gl, tabs, en_);
        fr = on ? (real) c_*fr : (real) 0; e += on ? (real) c_*en_ : (real) 0;
        gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
        { real vx = fr*dx, vy = fr*dy, vz = fr*dz;
            for (int o = 16; o; o >>= 1) { vx += __shfl_xor_sync(0xffffffffu, vx, o); vy += __shfl_xor_sync(0xffffffffu, vy, o); vz += __shfl_xor_sync(0xffffffffu, vz, o); }
            if (l == 0) { atomicAdd(&sf[k][0], vx); atomicAdd(&sf[k][1], vy); atomicAdd(&sf[k][2], vz); } }
    }
    if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*j], (OMM_FT) gx); atomicAdd(&force[4*j+1], (OMM_FT) gy); atomicAdd(&force[4*j+2], (OMM_FT) gz); }
    if (energy) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0 && ed != 0) atomicAdd(energy, ed); }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < OMM_NSP; k += blockDim.x) if (sf[k][0] != 0 || sf[k][1] != 0 || sf[k][2] != 0) { const int s = spSlot[k];
        atomicAdd(&force[4*s], (OMM_FT) sf[k][0]); atomicAdd(&force[4*s+1], (OMM_FT) sf[k][1]); atomicAdd(&force[4*s+2], (OMM_FT) sf[k][2]); }
}
#if OMM_FUSE
// The engine's pair kernel (groupForcesT, float, no table or LJPME) with this force's expression in the same pass: the
// engine's terms (OpenMM's Coulomb split by the engine's polynomial, the Lorentz-Berthelot LJ switched) and the
// expression's, each under its own cutoff, a pair's two forces summed before the atomics. A group whose list overflowed
// its room: every later slot by the nearest image, both terms (the engine's own kernel takes those from the columns).
__device__ __forceinline__ float ommRsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ommDPg(float u) { float s = OMM_DPGS[6];
#pragma unroll
    for (int j = 5; j >= 0; j--) s = s*u+OMM_DPGS[j]; return s; }
__device__ __forceinline__ float ommPg(float u) { float s = OMM_PG[7];
#pragma unroll
    for (int j = 6; j >= 0; j--) s = s*u+OMM_PG[j]; return s; }
__device__ __forceinline__ void ommLjSw(float r2, float ir, float& elj, float& frlj) {
#if OMM_ESW
    const float r = r2*ir; if (r <= OMM_ERSW) return;
    const float x = (r-OMM_ERSW)*OMM_EISW, S = 1+x*x*x*(-10+x*(15-6*x)), dS = x*x*(-30+x*(60-30*x))*OMM_EISW;
    frlj = frlj*S-elj*dS*ir; elj *= S;
#endif
}
template <bool EN>
__device__ __forceinline__ void ommFusedBody(int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP,
        const float4* __restrict__ spos, const float2* __restrict__ slj, const int* __restrict__ slotAtom, const float* __restrict__ box, const float* __restrict__ sprm, const double* __restrict__ globals, void** tabs,
        const unsigned long long* __restrict__ sgrp, float* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList) {
    __shared__ float4 ip[4][8]; __shared__ float2 il[4][8]; __shared__ float iq[4][8*OMM_NPER];
#if OMM_GROUPS
    __shared__ unsigned long long ig[4][16];
#endif
    const int g = (blockIdx.x*blockDim.x+threadIdx.x) >> 5, l = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const bool live = g < ngroups;
    const int lcap = *lcapP; const size_t base = (size_t) g*lcap;
    int k = l, ent = 0, len = 0, gov = 0; unsigned int ex = 0;
    if (live) { len = llen[g]; gov = govf[g]; if (k < len && !gov) { ent = __ldg(list+base+k); ex = __ldg(lexcl+base+k); } }
    float4 pjn = __ldg(spos+(ent >> 6)); float2 ljn = __ldg(slj+(ent >> 6)); float qn[OMM_NPER];
#pragma unroll
    for (int q = 0; q < OMM_NPER; q++) qn[q] = __ldg(sprm+(size_t) (ent >> 6)*OMM_NPER+q);
#if OMM_GROUPS
    unsigned long long gn1 = __ldg(sgrp+2*(ent >> 6)), gn2 = __ldg(sgrp+2*(ent >> 6)+1);
#endif
    if (live && l < 8) {
        const int s = g*8+l; float4 p = spos[s]; p.w *= OMM_KC; ip[wl][l] = p; il[wl][l] = slj[s];
        for (int q = 0; q < OMM_NPER; q++) iq[wl][l*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q];
#if OMM_GROUPS
        ig[wl][2*l] = sgrp[2*s]; ig[wl][2*l+1] = sgrp[2*s+1];
#endif
    }
    __syncthreads();
    if (!live) return;
    float gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (float) globals[q];
    const float ax = box[0], by = box[1], cz = box[2], bx = box[6], cx = box[7], cy = box[8];
    float fi[8][3]; float e = 0;
#pragma unroll
    for (int a = 0; a < 8; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0;
#if OMM_GROUPS
    unsigned long long all1 = 0ull, all2 = 0ull;
#pragma unroll
    for (int a = 0; a < 8; a++) { all1 |= ig[wl][2*a]; all2 |= ig[wl][2*a+1]; }
#endif
    if (!gov) {
        for (; k < len; k += 32) {
            const int sj = ent >> 6, code = ent & 63; const unsigned int exc = ex; float4 pj = pjn; const float2 lj = ljn; float qj[OMM_NPER];
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = qn[q];
#if OMM_GROUPS
            const unsigned long long j1 = gn1, j2 = gn2;
#endif
            if (k + 32 < len) {
                ent = __ldg(list+base+k+32); ex = __ldg(lexcl+base+k+32); pjn = __ldg(spos+(ent >> 6)); ljn = __ldg(slj+(ent >> 6));
#pragma unroll
                for (int q = 0; q < OMM_NPER; q++) qn[q] = __ldg(sprm+(size_t) (ent >> 6)*OMM_NPER+q);
#if OMM_GROUPS
                gn1 = __ldg(sgrp+2*(ent >> 6)); gn2 = __ldg(sgrp+2*(ent >> 6)+1);
#endif
            }
            const float s1 = (float) (code/9-2), s2 = (float) (code/3%3-1), s3 = (float) (code%3-1);
            pj.x += s1*ax+s2*bx+s3*cx; pj.y += s2*by+s3*cy; pj.z += s3*cz;
#if OMM_GROUPS
            const bool cAny = ((all1 & j2) | (all2 & j1)) != 0ull;   // (a group holds a pair of this entry: the expression at all)
#endif
            float gx = 0, gy = 0, gz = 0;
#pragma unroll
            for (int a = 0; a < 8; a++) {
                const float4 pi = ip[wl][a]; const float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z; const float r2 = dx*dx+dy*dy+dz*dz;
                const bool m = (exc >> a) & 1u;
                const bool onE = m && r2 < OMM_ERC2; const float rs = onE ? r2 : OMM_ERC2;
                const float ir = ommRsq(rs), ir2 = ir*ir, u = rs*OMM_EIRC2, qq = onE ? pi.w*pj.w : 0.f;
                float fr = qq*(ir*ir2+ommDPg(u));
                if (EN) e += qq*(ir-ommPg(u)*OMM_EIRC);
                const float2 li = il[wl][a];
                if (li.y != 0.f) {   // (uniform: the group's atom has LJ)
                    const float ep24 = onE ? li.y*lj.y : 0.f, sg = li.x+lj.x, sr2 = sg*sg*ir2, sr6 = sr2*sr2*sr2;
                    float elj = (1.f/6.f)*ep24*(sr6*sr6-sr6), frlj = ep24*sr6*(2.f*sr6-1.f)*ir2;
                    ommLjSw(rs, ir, elj, frlj); fr += frlj; if (EN) e += elj;
                }
                bool on = m && r2 < OMM_RC2; float m_ = 1;
#if OMM_GROUPS
                if (cAny) { const int c_ = __popcll((ig[wl][2*a] & j2) | (ig[wl][2*a+1] & j1)); on = on && c_ > 0; m_ = (float) c_; } else on = false;
#endif
                { float en_; const float fc = ommPairF(on ? r2 : OMM_RC2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                  fr += on ? m_*fc : 0.f; if (EN) e += on ? m_*en_ : 0.f; }
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], gx); atomicAdd(&force[4*sj+1], gy); atomicAdd(&force[4*sj+2], gz); }
        }
    } else {   // (its list past its room: every later slot by the nearest image, the exclusions from the atoms' own - both terms)
        int ia[8]; for (int a = 0; a < 8; a++) ia[a] = slotAtom[g*8+a];
        for (int sj = l; sj < nslots; sj += 32) {
            const int aj = slotAtom[sj]; if (aj < 0 || (sj >> 3) < g) continue;
            const float4 pj = spos[sj]; const float2 lj = slj[sj]; float qj[OMM_NPER]; for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
            float gx = 0, gy = 0, gz = 0;
            for (int a = 0; a < 8; a++) {
                const int si = g*8+a, ai = ia[a]; if (ai < 0 || ((sj >> 3) == g && sj >= si)) continue;
                bool excl = false; for (int q = exStart[ai]; q < exStart[ai+1]; q++) excl |= exList[q] == aj;
                if (excl) continue;
                const float4 pi = ip[wl][a]; float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
                float s = rintf(dz/cz); dz -= s*cz; dy -= s*cy; dx -= s*cx; s = rintf(dy/by); dy -= s*by; dx -= s*bx; dx -= ax*rintf(dx/ax);
                const float r2 = dx*dx+dy*dy+dz*dz; float fr = 0;
                if (r2 < OMM_ERC2) {
                    const float ir = ommRsq(r2), ir2 = ir*ir, u = r2*OMM_EIRC2, qq = pi.w*pj.w;
                    fr = qq*(ir*ir2+ommDPg(u)); if (EN) e += qq*(ir-ommPg(u)*OMM_EIRC);
                    const float ep24 = il[wl][a].y*lj.y;
                    if (ep24 != 0.f) { const float sg = il[wl][a].x+lj.x, sr2 = sg*sg*ir2, sr6 = sr2*sr2*sr2;
                        float elj = (1.f/6.f)*ep24*(sr6*sr6-sr6), frlj = ep24*sr6*(2.f*sr6-1.f)*ir2; ommLjSw(r2, ir, elj, frlj); fr += frlj; if (EN) e += elj; }
                }
                float m_ = 1;
#if OMM_GROUPS
                m_ = (float) __popcll((ig[wl][2*a] & sgrp[2*sj+1]) | (ig[wl][2*a+1] & sgrp[2*sj]));
#endif
                if (r2 < OMM_RC2 && m_ > 0) { float en_; fr += m_*ommPairF(r2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_); if (EN) e += m_*en_; }
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], gx); atomicAdd(&force[4*sj+1], gy); atomicAdd(&force[4*sj+2], gz); }
        }
    }
#pragma unroll
    for (int a = 0; a < 8; a++)
#pragma unroll
        for (int c = 0; c < 3; c++) { float v = fi[a][c]; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); fi[a][c] = v; }
    if (l < 8) { float vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[4*(g*8+l)], vx); atomicAdd(&force[4*(g*8+l)+1], vy); atomicAdd(&force[4*(g*8+l)+2], vz); }
    if (EN) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0) atomicAdd(energy, ed); }
}
#define OMM_FUSED_ARGS int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP, \
        const float4* __restrict__ spos, const float2* __restrict__ slj, const int* __restrict__ slotAtom, const float* __restrict__ box, const float* __restrict__ sprm, const double* __restrict__ globals, void** tabs, \
        const unsigned long long* __restrict__ sgrp, float* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList
#define OMM_FUSED_PASS ngroups, nslots, list, lexcl, llen, lcapP, spos, slj, slotAtom, box, sprm, globals, tabs, sgrp, force, energy, govf, exStart, exList
extern "C" __global__ void __launch_bounds__(128) ommPairFused(OMM_FUSED_ARGS) { ommFusedBody<false>(OMM_FUSED_PASS); }
extern "C" __global__ void __launch_bounds__(128) ommPairFusedE(OMM_FUSED_ARGS) { ommFusedBody<true>(OMM_FUSED_PASS); }
#endif
)OMM";
                  Native::PairForce P; P.fn = kernelOf(src, "ommPair"); if (fdef[17] == '1') { P.fnFused = kernelOf(src, "ommPairFused"); P.fnFusedE = kernelOf(src, "ommPairFusedE"); } P.tabs = TB.tabs; P.nper = std::max(nper, 1); P.fold = fold;
                  std::vector<double> hp((size_t)n * std::max(nper, 1), 0.0); std::vector<double> pv;
                  std::map<std::vector<double>, std::vector<double>> seenCV;
                  for (int a = 0; a < n; a++) { cn->getParticleParameters(a, pv); for (double& q_ : pv) q_ = (double)(float)q_; for (int k = 0; k < nper0; k++) hp[(size_t)a * nper + k] = pv[k];
                                                if (ncv) { const std::vector<double> cvv = pairComputed(*cn, context, pv, seenCV); for (int k = 0; k < ncv; k++) hp[(size_t)a * nper + nper0 + k] = cvv[k]; } }
                  P.prm = (double*)upR(hp.data(), hp.size() * 8); P.glob = (double*)upR(hg.data(), hg.size() * 8);
                  if (cn->getNumInteractionGroups()) {
                      std::vector<unsigned long long> bits(2 * (size_t)n, 0ull); std::set<int> s1, s2;
                      for (int q = 0; q < cn->getNumInteractionGroups(); q++) { cn->getInteractionGroupParameters(q, s1, s2); for (int a : s1) bits[2 * a] |= 1ull << q; for (int a : s2) bits[2 * a + 1] |= 1ull << q; }
                      P.grp = (unsigned long long*)upR(bits.data(), bits.size() * 8);
                  }
                  if (direct) { std::vector<int> rank(n, -1); int r = 0; for (int a : special) rank[a] = r++;
                      P.fnDirect = kernelOf(src, "ommPairDirect"); P.nsp = r;
                      P.spRank = (int*)upR(rank.data(), rank.size() * 4); std::vector<int> z(r, 0); P.spSlot = (int*)upR(z.data(), z.size() * 4);
                      if (spEx.empty()) spEx.push_back(-1); P.nex = (int)spEx.size(); P.spExStart = (int*)upR(spExStart.data(), spExStart.size() * 4); P.spExAtom = (int*)upR(spEx.data(), spEx.size() * 4);
                      std::vector<int> zx(spEx.size(), -1); P.spExSlot = (int*)upR(zx.data(), zx.size() * 4); std::vector<int> za(n, -1); P.aslot = (int*)upR(za.data(), za.size() * 4); }
                  if (cn->getUseLongRangeCorrection()) nat.pairVol += pairLongRange(*cn, context);
                  nat.pairF.push_back(P); continue;
              }
              if (auto* cv = dynamic_cast<const CustomCVForce*>(&f)) {
                  // a CustomCVForce: each collective variable a force of the kinds above - its energy the variable's
                  // value (a first pass, forces off), then the expression's derivative by each variable (one thread;
                  // OpenMM evaluates it on the host), then the variable's forces again, scaled by it, into the loop's
                  Native::CVForce C; C.n = cv->getNumCollectiveVariables();
                  for (int k = 0; k < C.n; k++) { Native::ExtForce E; if (!make(cv->getCollectiveVariable(k), E, true)) E = Native::ExtForce{}; nat.ext.push_back(E); nat.ext.back().cv = (int)nat.cvs.size(); if (k == 0) C.first = (int)nat.ext.size() - 1; }
                  Tables TB; tables(cv->getNumTabulatedFunctions(), [&](int q) -> const TabulatedFunction& { return cv->getTabulatedFunction(q); }, [&](int q) { return cv->getTabulatedFunctionName(q); }, TB);
                  const Lepton::ParsedExpression en = Lepton::Parser::parse(cv->getEnergyFunction(), TB.fns).optimize();
                  std::map<std::string, Lepton::ParsedExpression> ex; std::map<std::string, std::string> vars; std::string store, load;
                  ex["energy += "] = en;
                  for (int k = 0; k < C.n; k++) {
                      const std::string k_ = std::to_string(k), nm = cv->getCollectiveVariableName(k);
                      ex["real ommD" + k_ + " = "] = en.differentiate(nm).optimize(); vars[nm] = "ommV" + k_;
                      load += "    const real ommV" + k_ + " = (real) e[" + k_ + "];\n"; store += "    g[" + k_ + "] = ommD" + k_ + ";\n";
                  }
                  std::vector<double> hg(cv->getNumGlobalParameters());
                  for (int k = 0; k < cv->getNumGlobalParameters(); k++) { vars[cv->getGlobalParameterName(k)] = "((real) globals[" + std::to_string(k) + "])"; hg[k] = (double)(float)context.getParameter(cv->getGlobalParameterName(k)); }
                  const std::string src = TB.defs + "extern \"C\" __global__ void ommCVOuter(const double* __restrict__ e, const double* __restrict__ globals, double* __restrict__ g, void** tabs, double* eOut) {\n" + load + "    mixed energy = 0;\n" +
                      cu.getExpressionUtilities().createExpressions(ex, vars, TB.tfs, TB.names, "temp") + store + "    if (eOut) *eOut += (double) energy;\n}\n";
                  C.fn = kernelOf(src, "ommCVOuter"); C.tabs = TB.tabs;
                  C.glob = (double*)upR(hg.data(), hg.size() * 8);
                  C.e = (double*)upR(nullptr, C.n * 8); C.g = (double*)upR(nullptr, C.n * 8);
                  nat.cvs.push_back(C); continue;
              }
              Native::ExtForce E; if (make(f, E, false)) nat.ext.push_back(E);
          }
          nat.extN = (int)extAtoms.size();
          nat.extAtom = nullptr; nat.extF = nullptr; nat.extE = nullptr;
          if (nat.extN) { nat.extAtom = (int*)upR(extAtoms.data(), extAtoms.size() * 4); nat.extF = (double*)upR(nullptr, 6 * (size_t)nat.extN * 8); }
          if (nat.extN || !nat.cvs.empty()) nat.extE = (double*)upR(nullptr, 16);
          if (slot < nat.extBuf.size()) { for (size_t k = slot; k < nat.extBuf.size(); k++) cudaFree(nat.extBuf[k].first); nat.extBuf.resize(slot); changed = true; }
          if (oldExt.size() != nat.ext.size() || oldCvs.size() != nat.cvs.size() || oldPair.size() != nat.pairF.size()) changed = true;
          if (oldLj != nat.ljTab || oldLjNc != nat.ljNc || oldLjCls != nat.ljClsAtom) changed = true;
          for (size_t k = 0; k < nat.pairF.size() && !changed; k++) changed = oldPair[k].fn != nat.pairF[k].fn || oldPair[k].prm != nat.pairF[k].prm || oldPair[k].glob != nat.pairF[k].glob || oldPair[k].grp != nat.pairF[k].grp || oldPair[k].tabs != nat.pairF[k].tabs || oldPair[k].fnDirect != nat.pairF[k].fnDirect || oldPair[k].spRank != nat.pairF[k].spRank;
          for (size_t k = 0; k < nat.ext.size() && !changed; k++) changed = !Native::same(oldExt[k], nat.ext[k]);
          for (size_t k = 0; k < nat.cvs.size() && !changed; k++) changed = !Native::same(oldCvs[k], nat.cvs[k]); }
        // the exceptions the constraints leave, with the bonded terms (omm-md's way: no atomics, one kernel) - the engine's
        // own values, as its kernel would take them; with LJPME or without a mesh they stay the engine's kernel's
        OmmLink& L = *shared->links[0]; omm::Nonbonded& nb = *L.nb; const int nx = L.excFree();
        nat.excTerms = nb.meshOn() && !nb.prm.ljpme && !nb.prm.dbl;
        if (nat.excTerms && nx > 0) {
            std::vector<int> ei(nx), ej(nx); std::vector<float4> ep(nx);
            CK(cudaMemcpy(ei.data(), nb.ei, nx * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ej.data(), nb.ej, nx * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ep.data(), nb.eprm, nx * sizeof(float4), cudaMemcpyDeviceToHost));
            // (under a barostat only where every one is inside a molecule: a move's energies are the engine's, and a rigid
            // molecule's own exceptions do not change with it)
            if (barostat) { const auto& mols = context.getMolecules(); std::vector<int> mo(n); for (size_t m = 0; m < mols.size(); m++) for (int a : mols[m]) mo[a] = (int)m;
                            for (int e = 0; e < nx && nat.excTerms; e++) nat.excTerms = mo[ei[e]] == mo[ej[e]]; }
            for (int e = 0; e < nx && nat.excTerms; e++) { hx.push_back({ei[e], ej[e], ep[e].x, ep[e].y, ep[e].z}); if (!nb.prm.excPBC) pr.push_back(make_int2(ei[e], ej[e])); }
        }
        // the bonded terms: built again only where what the forces hold is not what was built (a custom force's update
        // reads the System's every force - the terms' arrays, and the graphs over them, kept)
        unsigned long long h = 1469598103934665603ull;
        auto mix = [&](const void* q, size_t bytes) { const unsigned char* c = (const unsigned char*)q; h ^= bytes; h *= 1099511628211ull; for (size_t k = 0; k < bytes; k++) { h ^= c[k]; h *= 1099511628211ull; } };
        mix(hb.data(), hb.size() * sizeof(omm::BondTerm)); mix(ha.data(), ha.size() * sizeof(omm::AngleTerm)); mix(ht.data(), ht.size() * sizeof(omm::TorsionTerm)); mix(hx.data(), hx.size() * sizeof(omm::ExceptionTerm));
        mix(hc.data(), hc.size() * sizeof(omm::CmapTerm)); mix(hm.data(), hm.size() * sizeof(omm::CmapMap)); mix(hcf.data(), hcf.size() * 4); mix(hr.data(), hr.size() * sizeof(omm::RBTerm)); mix(pr.data(), pr.size() * sizeof(int2));
        { const int e_ = nat.excTerms; mix(&e_, 4); }
        if (!nat.termsBuilt || h != nat.termHash) {
            nat.releaseBuiltin(); changed = true;
            nat.dB = (omm::BondTerm*)up(hb.data(), hb.size() * sizeof(omm::BondTerm)); nat.dA = (omm::AngleTerm*)up(ha.data(), ha.size() * sizeof(omm::AngleTerm));
            nat.dT = (omm::TorsionTerm*)up(ht.data(), ht.size() * sizeof(omm::TorsionTerm));
            nat.dCmap = (omm::CmapTerm*)up(hc.data(), hc.size() * sizeof(omm::CmapTerm)); nat.dCmapMap = (omm::CmapMap*)up(hm.data(), hm.size() * sizeof(omm::CmapMap)); nat.dCmapCoeff = (float*)up(hcf.data(), hcf.size() * 4); if (dc()) nat.dCmapCoeffD = (double*)up(hcfD.data(), hcfD.size() * 8); nat.nCmap = (int)hc.size();
            nat.dRB = (omm::RBTerm*)up(hr.data(), hr.size() * sizeof(omm::RBTerm)); nat.nRB = (int)hr.size();
            nat.pairs = (int2*)up(pr.data(), pr.size() * sizeof(int2)); nat.npairs = (int)pr.size();
            nat.ts.build(n, hb, ha, ht, hx);
            nat.termHash = h; nat.termsBuilt = true;
        }
        nat.dirty = false; nat.checked = false;
        return changed;
    }
    void nativeIn(cudaStream_t gs) {
        OmmNextIn N; shared->links[0]->nextIn(N, false);
        CK(cudaMemsetAsync(nat.P, 0, (3 + 4 * omm::PBINS) * 8, gs));
        if (dc()) ommNativeIn<double4><<<(n + 255) / 256, 256, 0, gs>>>(n, internal, (const double4*)cu.getPosq().getDevicePointer(), nullptr, (const double4*)cu.getVelm().getDevicePointer(), nat.x, nat.v, N.out, nat.P + 3, N.blown, N.outD);
        else ommNativeIn<float4><<<(n + 255) / 256, 256, 0, gs>>>(n, internal, (const float4*)cu.getPosq().getDevicePointer(), (const float4*)cu.getPosqCorrection().getDevicePointer(),
                                                   (const double4*)cu.getVelm().getDevicePointer(), nat.x, nat.v, N.out, nat.P + 3, N.blown, N.outD);
        nat.live = true;
    }
    void nativeSpan(cudaStream_t gs) { if (nat.npairs) ommNativeSpan<<<(nat.npairs + 255) / 256, 256, 0, gs>>>(nat.npairs, nat.pairs, nat.x, nat.span); }
    // (read after the stream is idle: the loop left for good where a term came that wide)
    void nativeSpanRead() {
        unsigned b; CK(cudaMemcpy(&b, nat.span, 4, cudaMemcpyDeviceToHost)); float w; memcpy(&w, &b, 4);
        if (w > NATIVE_SPAN && !nat.off) {
            nat.off = true; dropGraphs();
            fprintf(stderr, "OmmLangevinMiddleIntegrator: a bonded term without periodic boundary conditions is %.2f of the box wide: the step on OpenMM's arrays from here (omm-md's loop takes bonded terms by the nearest image)\n", w);
        }
    }
    void nativeOut(cudaStream_t gs) {
        if (!nat.live) return;
        if (dc()) ommNativeOut<<<(n + 255) / 256, 256, 0, gs>>>(n, internal, nat.x, nat.v, nullptr, nullptr, (double4*)cu.getVelm().getDevicePointer(), (double4*)cu.getPosq().getDevicePointer());
        else ommNativeOut<<<(n + 255) / 256, 256, 0, gs>>>(n, internal, nat.x, nat.v, (float4*)cu.getPosq().getDevicePointer(), (float4*)cu.getPosqCorrection().getDevicePointer(), (double4*)cu.getVelm().getDevicePointer());
        nativeSpan(gs);
        nat.live = false;
    }
    // len steps of omm-md's loop into the capture on gs (md.cu's graph)
    void nativeCapture(int len, cudaStream_t gs, bool dev, int phase) {   // (dev: the barostat's moves on the device, the graph's first step `phase` steps after the last)
        OmmLink& L = *shared->links[0]; omm::Nonbonded& nb = *L.nb; OmmNextIn N; L.nextIn(N, false);
        float4* posq = N.out; const int cap = std::all_of(nat.pairF.begin(), nat.pairF.end(), [](const Native::PairForce& P) { return P.fnDirect != nullptr; }) ? std::min(N.cap, nb.ovCap) : 0;   // (a CustomNonbondedForce's list kernel takes the list alone: no overflow atoms - an atom past its half skin is a relist; a direct pass reads the slots, not the list)
        const bool rf = nb.relistFirst, eh = nb.exceptionsHere; const int nx = nb.nexcNow;
        nb.relistFirst = false; nb.nexcNow = L.excFree(); nb.exceptionsHere = !nat.excTerms;   // (the relist beside the mesh: ahead of it loses with the bonded terms on the exception stream; the exceptions the constraints leave - the engine's kernel's only where they are not among the terms)
        struct Restore { omm::Nonbonded& nb; bool rf, eh; int nx; ~Restore() { nb.relistFirst = rf; nb.exceptionsHere = eh; nb.nexcNow = nx; nb.extra = nullptr; nb.besidePairs = nullptr; nb.beforePairs = nullptr; nb.overflow = nullptr; nb.afterPairs = nullptr; nb.ownPairs = nullptr; nb.ljTab = nullptr; nb.ljCls = nullptr; nb.ljNc = 0; } } restore{nb, rf, eh, nx};
        if (nat.ljTab) {   // (the engine's table for these graphs' evaluations - not a step taken directly's: OpenMM's own kernel takes the force there)
            if (nat.ljSlots != nb.maxSlots) { if (nat.ljScls) cudaFree(nat.ljScls); CK(cudaMalloc(&nat.ljScls, (size_t)nb.maxSlots * 4)); nat.ljSlots = nb.maxSlots; }
            nb.ljTab = nat.ljTab; nb.ljCls = nat.ljScls; nb.ljNc = nat.ljNc;
        }
        if (!nat.pairF.empty()) {
            void* pcp; CK(cudaGetSymbolAddress(&pcp, omm::PC)); const void* pcBox = (const char*)pcp + offsetof(omm::PairConsts, L);
            if (dc()) { void* pd; CK(cudaGetSymbolAddress(&pd, omm::PCD)); pcBox = (const char*)pd + offsetof(omm::PairConstsD, L); static_assert(offsetof(omm::PairConstsD, bx) == offsetof(omm::PairConstsD, L) + 6 * sizeof(double) && offsetof(omm::PairConstsD, cy) == offsetof(omm::PairConstsD, L) + 8 * sizeof(double), "L, invL, bx, cx, cy"); } const int* lcapP = (const int*)((const char*)pcp + offsetof(omm::PairConsts, lcap));
            static_assert(offsetof(omm::PairConsts, bx) == offsetof(omm::PairConsts, L) + 6 * sizeof(float) && offsetof(omm::PairConsts, cy) == offsetof(omm::PairConsts, L) + 8 * sizeof(float), "L, invL, bx, cx, cy");
            const omm::DirectArgs da = nb.directArgs();
            // (the parameters' slot-order arrays, the engine's slots' size)
            nat.pairS.resize(nat.pairF.size());
            for (size_t q = 0; q < nat.pairF.size(); q++) {
                Native::PairSlots& Q = nat.pairS[q]; const size_t bytes = (size_t)nb.maxSlots * nat.pairF[q].nper * (dc() ? 8 : 4);
                if (Q.bytes != bytes || Q.slots != nb.maxSlots || (bool)Q.sgrp != (bool)nat.pairF[q].grp || (bool)Q.rankS != (bool)nat.pairF[q].fnDirect) {
                    if (Q.sprm) cudaFree(Q.sprm); if (Q.sgrp) cudaFree(Q.sgrp); if (Q.rankS) cudaFree(Q.rankS); Q.sgrp = nullptr; Q.rankS = nullptr;
                    CK(cudaMalloc(&Q.sprm, bytes)); if (nat.pairF[q].grp) CK(cudaMalloc(&Q.sgrp, 2 * (size_t)nb.maxSlots * 8)); if (nat.pairF[q].fnDirect) CK(cudaMalloc(&Q.rankS, (size_t)nb.maxSlots * 4)); Q.bytes = bytes; Q.slots = nb.maxSlots;
                }
            }
            if (!nat.sPair) { int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); int pr = lo; CK(cudaStreamGetPriority(gs, &pr));
                CK(cudaStreamCreateWithPriority(&nat.sPair, cudaStreamNonBlocking, pr)); CK(cudaEventCreateWithFlags(&nat.evP0, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&nat.evP1, cudaEventDisableTiming)); }   // (the list kernels' stream beside the pairs: besidePairs)
            // (a sparse group's few atoms - their slots found once a graph - each against every slot: the list not walked)
            nat.directLaunch = [this, &nb, pcBox](size_t pi_, cudaStream_t s1, bool withEnergy) {
                const Native::PairForce& P = nat.pairF[pi_]; const Native::PairSlots& Q = nat.pairS[pi_];
                int ns = nb.maxSlots; const void* spos = dc() ? (const void*)nb.sposD : (const void*)nb.spos; const void* box = pcBox; const void* sprm = Q.sprm; const double* glob = P.glob; void** tabs = P.tabs; const unsigned long long* sgrp = Q.sgrp;
                void* force = nb.prm.dbl ? (void*)nb.fslotD : (void*)nb.fslot; double* en = withEnergy ? nb.energy : nullptr;
                const int *rankS = Q.rankS, *spSlot = P.spSlot, *spExStart = P.spExStart, *spExSlot = P.spExSlot;
                void* a2[] = {&ns, &spos, &box, &sprm, &glob, &tabs, &sgrp, &force, &en, &rankS, &spSlot, &spExStart, &spExSlot};
                const CUresult r2 = cuLaunchKernel(P.fnDirect, (ns + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s1, a2, nullptr);
                if (r2 != CUDA_SUCCESS) { const char* nm = nullptr; cuGetErrorName(r2, &nm); throw OpenMMException(std::string("OmmLangevinMiddleIntegrator: a CustomNonbondedForce's kernel (its sparse groups' direct pass) could not be launched: ") + (nm ? nm : "?")); }
            };
            nat.listLaunch = [this, &nb, pcBox, lcapP, da](size_t pi_, cudaStream_t s1, bool withEnergy) {
                    const Native::PairForce& P = nat.pairF[pi_]; const Native::PairSlots& Q = nat.pairS[pi_];
                    int ng = nb.maxGroups, ns = nb.maxSlots; const int *list = nb.list, *llen = nb.llen, *slotAtom = nb.slotAtom, *govf = nb.govf, *exStart = da.exStart, *exList = da.exList, *lc = lcapP;
                    const unsigned char* lexcl = (const unsigned char*)nb.lexcl; const void* spos = dc() ? (const void*)nb.sposD : (const void*)nb.spos; const void* box = pcBox; const void* sprm = Q.sprm; const double* glob = P.glob; void** tabs = P.tabs; const unsigned long long* sgrp = Q.sgrp;   // (the slots' positions at the context's precision)
                    void* force = nb.prm.dbl ? (void*)nb.fslotD : (void*)nb.fslot; double* en = withEnergy ? nb.energy : nullptr;
                    void* args[] = {&ng, &ns, &list, &lexcl, &llen, &lc, &spos, &slotAtom, &box, &sprm, &glob, &tabs, &sgrp, &force, &en, &govf, &exStart, &exList};
                    if (cuLaunchKernel(P.fn, (ng * 32 + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s1, args, nullptr) != CUDA_SUCCESS) throw OpenMMException("OmmLangevinMiddleIntegrator: a CustomNonbondedForce's kernel could not be launched");
            };
            // (one force's expression inside the engine's own pair kernel: a float engine on its plain list path, no table)
            nat.fuseAt = -1; nat.fusedRan = false;
            if (!nb.prm.dbl && !nb.prm.ljpme && !nb.prm.allPairs && !nb.prm.internalBox && !nb.sorted && !nat.ljTab)
                for (size_t q = 0; q < nat.pairF.size(); q++) if (nat.pairF[q].fnFused) { nat.fuseAt = (int)q; break; }
            if (nat.fuseAt >= 0 && !nat.fuseSaid) { nat.fuseSaid = true; fprintf(stderr, "OmmLangevinMiddleIntegrator: the System's CustomNonbondedForce's expression is evaluated in omm's own pair kernel, beside its Coulomb and Lennard-Jones\n"); }
            if (nat.fuseAt >= 0) nb.ownPairs = [this, &nb, pcBox, lcapP, da](cudaStream_t s1, bool withEnergy) {
                const Native::PairForce& P = nat.pairF[nat.fuseAt]; const Native::PairSlots& Q = nat.pairS[nat.fuseAt];
                int ng = nb.maxGroups, ns = nb.maxSlots; const int *list = nb.list, *llen = nb.llen, *slotAtom = nb.slotAtom, *govf = nb.govf, *exStart = da.exStart, *exList = da.exList, *lc = lcapP;
                const unsigned char* lexcl = (const unsigned char*)nb.lexcl; const void* spos = nb.spos; const void* slj = nb.slj; const void* box = pcBox; const void* sprm = Q.sprm; const double* glob = P.glob; void** tabs = P.tabs; const unsigned long long* sgrp = Q.sgrp;
                void* force = nb.fslot; double* en = withEnergy ? nb.energy : nullptr;
                void* args[] = {&ng, &ns, &list, &lexcl, &llen, &lc, &spos, &slj, &slotAtom, &box, &sprm, &glob, &tabs, &sgrp, &force, &en, &govf, &exStart, &exList};
                if (cuLaunchKernel(withEnergy ? P.fnFusedE : P.fnFused, (ng * 32 + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s1, args, nullptr) != CUDA_SUCCESS) throw OpenMMException("OmmLangevinMiddleIntegrator: a CustomNonbondedForce's kernel (in the engine's pairs) could not be launched");
                nat.fusedRan = true; return true;
            };
            nb.afterPairs = [this](cudaStream_t s1, bool withEnergy) {
                const bool beside = nat.listBeside; nat.listBeside = false; const bool fused = nat.fusedRan; nat.fusedRan = false;
                if (beside) CK(cudaStreamWaitEvent(s1, nat.evP1, 0));   // (the list kernels ran beside the pairs: joined here)
                for (size_t pi_ = 0; pi_ < nat.pairF.size(); pi_++) {
                    const Native::PairForce& P = nat.pairF[pi_];
                    if (P.fnDirect) { if (!nat.directOnExc) nat.directLaunch(pi_, s1, withEnergy); continue; }   // (the step's own: on the exceptions' stream - beside the engine's pairs, not after them)
                    if ((int)pi_ == nat.fuseAt) { if (!fused) throw OpenMMException("OmmLangevinMiddleIntegrator: the engine's pairs did not take the CustomNonbondedForce they were to (an evaluation off the plain pair path)"); continue; }
                    if (!beside) nat.listLaunch(pi_, s1, withEnergy);   // (forked beside the engine's pair kernel where the evaluation calls besidePairs: the step's own)
                }
            };
        }
        const omm::TermSet& T = nat.ts;
        const void* cpos = dc() ? (const void*)N.outD : (const void*)posq;   // (the custom kernels' positions, the context's precision)
        void* icp; CK(cudaGetSymbolAddress(&icp, omm::IC)); const double* icL = (const double*)((const char*)icp + offsetof(omm::IntegratorConsts, L));   // (the step kernel's box)
        const double* icOff = (const double*)((const char*)icp + offsetof(omm::IntegratorConsts, off));
        const int plain = (T.nTerms + 255) / 256; const bool persistent = plain > 16 * nat.nSM;   // (bonded.cuh: where the plain grid is many times what the device holds)
        const double w = std::min({nb.width(0), nb.width(1), nb.width(2)});
        nb.rebuild(posq, gs);
        // (the re-sort lays the slots out - a relist rebuilds lists, not slots: the pair forces' parameters, and the
        // engine's table's classes, into slot order here, once a graph)
        if (nat.ljTab) ommSlotClass<<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(nb.maxSlots, nb.slotAtom, nat.ljClsAtom, nat.ljScls);
        for (size_t q = 0; q < nat.pairF.size(); q++) {
            const Native::PairForce& P = nat.pairF[q]; const Native::PairSlots& Q = nat.pairS[q];
            if (dc()) ommSlotParams<double><<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(nb.maxSlots, nb.slotAtom, P.nper, P.prm, (double*)Q.sprm, P.grp, Q.sgrp);
            else ommSlotParams<float><<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(nb.maxSlots, nb.slotAtom, P.nper, P.prm, (float*)Q.sprm, P.grp, Q.sgrp);
            if (P.fnDirect) { ommSpSlots<<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(nb.maxSlots, nb.slotAtom, P.spRank, P.spSlot, Q.rankS, P.aslot); ommSpExcl<<<(P.nex + 255) / 256, 256, 0, gs>>>(P.nex, P.spExAtom, P.aslot, P.spExSlot); }
        }
        for (int s = 0; s < len; s++) {
            int* seen = nat.flags + (s + 1) % 2 * NFL;   // set by the step before
            int* mine = nat.flags + s % 2 * NFL;         // this step's integration sets it; cleared by its gather first
            const bool mv = dev && (phase + s) % baroFreq == baroFreq - 1;   // (this step moves the box: OmmBarostat.cuh)
            // (the step after a move: the list, the old box's, rebuilt if the move was accepted)
            if (dev && s > 0 && (phase + s - 1) % baroFreq == baroFreq - 1) ommOrFlag<<<1, 1, 0, gs>>>(seen, &baroS->accept);
            nb.gatherAndClear(posq, nat.f, n, gs, omm::StepStart{mine, stepCount, nat.P, nullptr, nat.P + 3, nat.bwork, std::max(1, cmFreq)});
            if (dc()) CK(cudaMemsetAsync(nat.fD, 0, n * sizeof(double4), gs));   // (a double context's force sums)
            if (s > 0) nb.beforePairs = [&nb, posq, seen, mv](cudaStream_t s1) { nb.relist(posq, s1, mv ? nullptr : seen, nullptr); };   // (before a move the list is rebuilt whatever the drift: its trial reuses it)
            else nb.beforePairs = [&nb, posq](cudaStream_t s1) { nb.relistIfNotTaken(posq, s1); };
              // (a layout that did not fit is not taken: the old one's lists from where the atoms are)
            nb.extra = [&](cudaStream_t s2) {
                if (nat.directOnExc) for (size_t q = 0; q < nat.pairF.size(); q++) if (nat.pairF[q].fnDirect) nat.directLaunch(q, s2, mv);   // (no list: from the gathered slots, beside the engine's pairs)
                if (mv && nat.extE) CK(cudaMemsetAsync(nat.extE, 0, 16, s2));
                // (a CustomCVForce: on a step that moves the box its energy alone here - its forces after the choice, where the atoms then are: baroHook)
                for (const Native::CVForce& C : nat.cvs) cvLaunch(C, s2, cpos, true, icL, icOff, !mv, mv ? nat.extE : nullptr);
                for (const Native::ExtForce& E : nat.ext) {
                    if (E.cv < 0 && E.rmsd) { rmsdValue(E, s2, cpos, nullptr); rmsdForces(E, s2, cpos, nullptr); continue; }
                    if (E.cv >= 0 || !E.fn) continue;
                    if (E.nE) {   // (a CustomCentroidBondForce: the centres, the bonds over them, the groups' forces to their atoms)
                        groupCentres(E, s2, nullptr); extLaunch(E, s2, E.gPos, icL, icOff, E.gF, nullptr, nullptr); groupSpread(E, s2);
                        continue;
                    }
                    const bool keep = mv && E.arity == 1; extLaunch(E, s2, cpos, icL, icOff, natF(), keep ? nat.extF + 3 * E.base : nullptr, keep ? nat.extE : nullptr);
                }
                if (nat.nCmap && dc()) ommCmapD<<<(nat.nCmap + 127) / 128, 128, 0, s2>>>(nat.nCmap, nat.dCmap, nat.dCmapMap, nat.dCmapCoeffD, nat.x, nat.fD);
                else if (nat.nCmap) omm::cmapForces<<<(nat.nCmap + 127) / 128, 128, 0, s2>>>(nat.nCmap, nat.dCmap, nat.dCmapMap, nat.dCmapCoeff, posq, nat.f);
                if (nat.nRB) omm::rbForces<<<(nat.nRB + 127) / 128, 128, 0, s2>>>(nat.nRB, nat.dRB, posq, nat.f);
                if (!T.nTerms) return;
                omm::termForces<false><<<persistent ? nat.nSM : plain, 256, 0, s2>>>(T.TB, nat.dB, nat.dA, nat.dT, T.x, T.tl, posq, T.slot, nullptr, persistent ? nat.bwork : nullptr);
                omm::sumSlotsChunk<<<((T.nSlots + omm::SCH - 1) / omm::SCH * 32 + 127) / 128, 128, 0, s2>>>(T.nSlots, T.slot, nat.f);
            };
            nb.overflow = s > 0 && cap > 0 && !mv ? seen : nullptr;   // (a graph starts with a re-sort: nothing overflows)
            nb.besidePairs = [&](cudaStream_t s1, bool withEnergy) {   // (the list kernels beside the engine's pair kernel: DHFR's is a partial wave)
                bool any = false;
                for (size_t q = 0; q < nat.pairF.size(); q++) { if (nat.pairF[q].fnDirect || (int)q == nat.fuseAt) continue;
                    if (!any) { any = true; CK(cudaEventRecord(nat.evP0, s1)); CK(cudaStreamWaitEvent(nat.sPair, nat.evP0, 0)); }
                    nat.listLaunch(q, nat.sPair, withEnergy); }
                if (any) { CK(cudaEventRecord(nat.evP1, nat.sPair)); nat.listBeside = true; }
            };
            nat.directOnExc = true; nb.forces(mv, gs, true);   // (a move's: with the energy)
            nat.directOnExc = false; nb.besidePairs = nullptr; nb.extra = nullptr; nb.beforePairs = nullptr; nb.overflow = nullptr;
            if (mv) {   // (the trial and the choice on the engine; an accepted move's scaling on the loop's positions, and the step kernel's box)
                baroHook(gs, true);
                ommBaroApply<double3><<<(n + 255) / 256, 256, 0, gs>>>(n, nat.x, nat.ident, baroMol, baroCentre, baroInv, baroS);
                void* ic; CK(cudaGetSymbolAddress(&ic, omm::IC)); ommBaroIC<<<1, 1, 0, gs>>>(baroS, (omm::IntegratorConsts*)ic);
            }
            omm::StepArgs sa{nat.nU, nat.dU, nat.dShape, nat.x, nat.v, nat.f, nb.fslot, nb.inv, posq, nb.ref, 0.f, mine, nat.P, nat.P + 3, nat.invM, stepCount, nb.sortRef, nb.driftBits, cap};
            sa.blown = nb.blown; sa.far2 = (float)(0.25 * w * w);
            const bool dblE = nb.prm.dbl; if (dblE) { sa.fslotD = nb.fslotD; sa.posqD = N.outD; }   // (the engine in double - an accuracy float cannot reach: its forces and the positions it takes)
            if (dc()) { sa.fD = nat.fD;
                if (nat.nSites) ommSiteForces<double4><<<(nat.nSites + 127) / 128, 128, 0, gs>>>(nat.nSites, nat.dSites, nat.x, nat.fD, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nLocal) ommLocalForces<double4><<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(nat.nLocal, nat.dLocal, nat.x, nat.fD, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nSym) ommSymForces<double4><<<(nat.nSym + 127) / 128, 128, 0, gs>>>(nat.nSym, nat.dSym, nat.fD, nb.fslot, nb.inv, sa.fslotD);
            } else {
                if (nat.nSites) ommSiteForces<float4><<<(nat.nSites + 127) / 128, 128, 0, gs>>>(nat.nSites, nat.dSites, nat.x, nat.f, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nLocal) ommLocalForces<float4><<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(nat.nLocal, nat.dLocal, nat.x, nat.f, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nSym) ommSymForces<float4><<<(nat.nSym + 127) / 128, 128, 0, gs>>>(nat.nSym, nat.dSym, nat.f, nb.fslot, nb.inv, sa.fslotD);
            }
            // (Nose-Hoover: the kick, the chain from its kinetic energy, the rest of the step - phases 1 and 2. The
            // constraint components past a water or a star: their kernels beside the units', on the loop's arrays)
            static_assert(OMM_PBINS == omm::PBINS, "the kinetic energy's bins");
            sa.nhScale = nhState ? nhState + 16 : nullptr; sa.keBins = keBins;
            for (int ph = nh ? 1 : 0; ph <= (nh ? 2 : 0); ph++) {
                if (nat.nU) {
                    if (dblE) { if (ph == 0) omm::stepUnitsD<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa); else if (ph == 1) omm::stepUnitsKickD<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa); else omm::stepUnitsRestD<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa); }
                    else if (ph == 0) omm::stepUnits<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa);
                    else if (ph == 1) omm::stepUnitsKick<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa);
                    else omm::stepUnitsRest<<<(nat.nU + 31) / 32, 32, 0, gs>>>(sa);
                }
                // (the kernel the context's precision set up - its shared memory's size is that instantiation's attribute; the loop's arrays either way)
                if (big.ncomp && dc()) ommBigStep<double4><<<big.ncomp, OMM_BIGT, bigShared, gs>>>(big, nullptr, nullptr, nullptr, nullptr, nullptr, 0, stepCount, -1, nullptr, nullptr, 0, nullptr, ph, sa.nhScale, keBins, sa);
                else if (big.ncomp) ommBigStep<float4><<<big.ncomp, OMM_BIGT, bigShared, gs>>>(big, nullptr, nullptr, nullptr, nullptr, nullptr, 0, stepCount, -1, nullptr, nullptr, 0, nullptr, ph, sa.nhScale, keBins, sa);
                if (grid.NC) {
                    const int cb = (grid.NC + 255) / 256, ab = (grid.NA + 255) / 256;
                    auto solve = [&](int q) {
                        ommGridStart<<<cb, 256, 0, gs>>>(grid, q);
                        for (int k = 0; k <= grid.P[q]; k++) { ommGridRes<<<cb, 256, 0, gs>>>(grid, q, k); if (k < grid.P[q]) ommGridPass<<<cb, 256, 0, gs>>>(grid, q, k); }
                        ommGridTail<<<1, 1024, 0, gs>>>(grid, q);
                    };
                    if (ph != 2) { ommGridIn<float4><<<ab, 256, 0, gs>>>(grid, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 0, sa); solve(0); if (ph == 1) ommGridKE<<<ab, 256, 0, gs>>>(grid, keBins); }
                    if (ph != 1) { ommGridMid<<<ab, 256, 0, gs>>>(grid, stepCount, -1, ph == 2 ? sa.nhScale : nullptr); solve(1); ommGridOut<float4><<<ab, 256, 0, gs>>>(grid, nullptr, nullptr, nullptr, nullptr, nullptr, sa); }
                }
                if (ph == 1) switch (nhK.len) {
#define OMM_CHAIN(L) case L: ommChain<L><<<1, OMM_PBINS, 0, gs>>>(nhK, keBins, nhState, nhState + 16); break;
                    OMM_CHAIN(1) OMM_CHAIN(2) OMM_CHAIN(3) OMM_CHAIN(4) OMM_CHAIN(5) OMM_CHAIN(6) OMM_CHAIN(7) OMM_CHAIN(8)
#undef OMM_CHAIN
                }
            }
            if (nat.nSites) ommSitePlace<<<(nat.nSites + 127) / 128, 128, 0, gs>>>(nat.nSites, nat.dSites, sa);
            if (nat.nLocal) ommLocalPlace<<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(nat.nLocal, nat.dLocal, sa);
            if (nat.nSym) ommSymPlace<<<(nat.nSym + 127) / 128, 128, 0, gs>>>(nat.nSym, nat.dSym, sa);
        }
        ommAdvanceCtx<<<1, 1, 0, gs>>>(ctxStep, len);   // (the noise's counter moved with each step's gather)
        CK(cudaGetLastError());
    }
    void setBoxConstants(const Vec3* b, cudaStream_t st) {   // (the step kernel's box: wrapd)
        double L[6] = {b[0][0], b[1][1], b[2][2], 1 / b[0][0], 1 / b[1][1], 1 / b[2][2]};
        CK(cudaMemcpyToSymbolAsync(omm::IC, L, sizeof L, offsetof(omm::IntegratorConsts, L), cudaMemcpyHostToDevice, st)); for (int k = 0; k < 3; k++) icBox[k] = b[k];
        const double off[3] = {b[1][0], b[2][0], b[2][1]};   // (a triclinic box's off-diagonal: wrapv)
        CK(cudaMemcpyToSymbolAsync(omm::IC, off, sizeof off, offsetof(omm::IntegratorConsts, off), cudaMemcpyHostToDevice, st));
        static_assert(offsetof(omm::IntegratorConsts, invL) == offsetof(omm::IntegratorConsts, L) + 3 * sizeof(double), "L then invL");
    }
};

void IntegrateOmmLangevinMiddleKernel::initialize(const System& system, const OmmLangevinMiddleIntegrator& integ) {
    cu.getPlatformData().initializeContexts(system);   // (an integrator's kernel initialises the context's arrays: OpenMM's own do)
    ContextSelector selector(cu);
    if (cu.getUseDoublePrecision() == false && cu.getUseMixedPrecision() == false)
        throw OmmNotNative("single precision (omm's step keeps positions and velocities in double: mixed or double precision)");
    n = system.getNumParticles(); K = integ.getGraphSteps(); intGroups = integ.getIntegrationForceGroups();
    for (int i = 0; i < n && !vsites; i++) vsites = system.isVirtualSite(i);
    nh = integ.nhChain > 0;
    if (K < 1) throw OpenMMException("OmmLangevinMiddleIntegrator: graphSteps must be at least 1");
    std::vector<double> mass(n), wv(n);
    for (int i = 0; i < n; i++) { mass[i] = system.getParticleMass(i); wv[i] = mass[i] == 0 ? 0 : 1 / mass[i]; }
    // constraint clusters (connected components of the constraint graph): waters (SETTLE) and stars (SHAKE), as omm-md's
    std::vector<int> parent(n); for (int i = 0; i < n; i++) parent[i] = i;
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    std::vector<int> ci, cj; std::vector<double> cd;
    for (int k = 0; k < system.getNumConstraints(); k++) {
        int p, q; double d; system.getConstraintParameters(k, p, q, d);
        if (mass[p] == 0 && mass[q] == 0) continue;   // (two fixed atoms: left out, as OpenMM leaves it)
        ci.push_back(p); cj.push_back(q); cd.push_back(d); parent[root(p)] = root(q);
    }
    const int nc = ci.size();
    // a component that is not a water or a star (AllBonds' chains, HAngles' triangles) is a 'big' one: ommBigStep's
    std::vector<char> bigRoot(n, 0);
    { std::vector<int> cna(n, 0), cnc(n, 0), deg(n, 0), maxDeg(n, 0);
      for (int k = 0; k < nc; k++) { deg[ci[k]]++; deg[cj[k]]++; cnc[root(ci[k])]++; }
      for (int i = 0; i < n; i++) if (deg[i]) { const int r = root(i); cna[r]++; maxDeg[r] = std::max(maxDeg[r], deg[i]); }
      std::vector<std::vector<int>> consOf(n);
      for (int k = 0; k < nc; k++) { const int r = root(ci[k]); if (cna[r] == 3 && cnc[r] == 3) consOf[r].push_back(k); }
      for (int r = 0; r < n; r++) {
          if (!cnc[r]) continue;
          bool ok = cna[r] <= 4 && cnc[r] <= 3 && cnc[r] == cna[r] - 1 && maxDeg[r] == cnc[r];   // a star
          if (cna[r] == 3 && cnc[r] == 3) {   // a water: an oxygen and two hydrogens of one mass, two equal O-H lengths
              int o = -1, h[2], nh2 = 0; std::vector<int> at;
              for (int k : consOf[r]) for (int a : {ci[k], cj[k]}) if (std::find(at.begin(), at.end(), a) == at.end()) at.push_back(a);
              for (int a : at) { if (mass[a] > 10) o = a; else if (nh2 < 2) h[nh2++] = a; }
              double dOH = -1; ok = o >= 0 && nh2 == 2 && std::fabs(mass[h[0]] - mass[h[1]]) < 1e-9;
              for (int k : consOf[r]) if (ok && (ci[k] == o || cj[k] == o)) { if (dOH < 0) dOH = cd[k]; else if (std::fabs(cd[k] - dOH) > 1e-9) ok = false; }
          }
          bigRoot[r] = !ok;
      } }
    std::vector<int> clusterOf(n, -1); std::vector<omm::Cluster> hc;
    for (int k = 0; k < nc; k++) {
        const int r = root(ci[k]);
        if (bigRoot[r]) continue;
        if (clusterOf[r] < 0) { clusterOf[r] = hc.size(); omm::Cluster C{}; hc.push_back(C); }
        omm::Cluster& C = hc[clusterOf[r]];
        auto local = [&](int a) { for (int t = 0; t < C.na; t++) if (C.atom[t] == a) return t;
                                  if (C.na == 4) throw OmmNotNative("a constraint cluster of more than 4 atoms (omm's step takes the waters and X-H stars HBonds makes)");
                                  C.atom[C.na] = a; return C.na++; };
        if (C.nc == 3) throw OmmNotNative("a constraint cluster of more than 3 constraints (omm's step takes the waters and X-H stars HBonds makes)");
        const int p = local(ci[k]), q = local(cj[k]);
        C.ca[C.nc] = p; C.cb[C.nc] = q; C.d2[C.nc] = cd[k] * cd[k]; C.nc++;
    }
    for (omm::Cluster& C : hc) {
        C.water = 0;
        if (C.na == 3 && C.nc == 3) {   // a water: an oxygen with two hydrogens of equal mass, two equal O-H lengths
            int o = -1; for (int t = 0; t < 3; t++) if (mass[C.atom[t]] > 10) o = t;
            double dOH = -1, dHH = -1; bool ok = o >= 0;
            for (int k = 0; k < 3 && ok; k++) {
                const double d = std::sqrt(C.d2[k]);
                if (C.ca[k] == o || C.cb[k] == o) { if (dOH < 0) dOH = d; else if (std::fabs(d - dOH) > 1e-9) ok = false; } else dHH = d;
            }
            const int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
            if (ok && dHH > 0 && std::fabs(mass[C.atom[h1]] - mass[C.atom[h2]]) < 1e-9) {
                const int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
                for (int k = 0; k < 3; k++) { auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); }; C.ca[k] = rm(C.ca[k]); C.cb[k] = rm(C.cb[k]); }
                C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2]; C.water = 1; C.dOH = dOH; C.dHH = dHH;
                continue;
            }
        }
        int centre = -1;   // a star: one atom in every constraint
        for (int t = 0; t < C.na && centre < 0; t++) { bool all = true; for (int k = 0; k < C.nc; k++) all &= (C.ca[k] == t || C.cb[k] == t); if (all) centre = t; }
        if (centre < 0 || C.na != C.nc + 1) throw OmmNotNative("a constraint cluster that is neither a water nor an X-H star (omm's step takes the shapes HBonds makes)");
        omm::Cluster S = C; int at[4]; float d2[3]; at[0] = C.atom[centre];
        for (int k = 0; k < C.nc; k++) { const int other = C.ca[k] == centre ? C.cb[k] : C.ca[k]; at[k + 1] = C.atom[other]; d2[k] = C.d2[k]; }
        for (int t = 0; t < C.na; t++) S.atom[t] = at[t];
        for (int k = 0; k < C.nc; k++) { S.ca[k] = 0; S.cb[k] = k + 1; S.d2[k] = d2[k]; }
        C = S;
    }
    std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
    // the big components' arrays
    { std::vector<int> compOf(n, -1), order; int ncomp = 0;
      // the components that are a block each first (ommBigStep: those that fit one's shared memory, or all by
      // constraint_kernel='block'), then the others (ommGrid*). A block where it fits: many components are many blocks
      // side by side, each done when it is done (Cellulose's 108 chains: 123 ns/day in blocks, 86 on the grid, where
      // every component takes the passes the worst needs); one component is about the same either way (DHFR: the grid
      // 2-10% ahead in most settings, 4% behind at 4 fs)
      int nb = 0;
      { std::vector<int> cntA(n, 0), cntC(n, 0); int dev = 0, optin = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        for (int i = 0; i < n; i++) cntA[root(i)]++;
        for (int k = 0; k < nc; k++) cntC[root(ci[k])]++;
        auto fits = [&](int r) { const size_t A = cntA[r], C = cntC[r]; return A <= 65535 && C <= 65535 && std::max((3 * A + 4 * C + 3) * 4, 24 * A) + 1032 <= (size_t)optin; };
        for (int pass = 0; pass < 2; pass++) {
            for (int k = 0; k < nc; k++) { const int r = root(ci[k]); if (!bigRoot[r] || compOf[r] >= 0) continue;
                const bool block = integ.constraintKernel == 1 || (integ.constraintKernel == 0 && fits(r));
                if (block && !fits(r)) throw OpenMMException("OmmLangevinMiddleIntegrator: constraint_kernel='block' with a constraint component of " + std::to_string(cntA[r]) + " atoms and " + std::to_string(cntC[r]) + " constraints - past one block's shared memory on this card (" + std::to_string(optin >> 10) + " KB): 'auto' or 'grid'");
                if (block == (pass == 0)) compOf[r] = ncomp++; }
            if (pass == 0) nb = ncomp;
        } }
      if (ncomp) {
          std::vector<std::vector<int>> atomsOf(ncomp), consOf(ncomp);
          for (int i = 0; i < n; i++) { const int r = root(i); if (bigRoot[r] && compOf[r] >= 0) { bool has = false; for (int k = 0; k < 1; k++) has = true; if (has) atomsOf[compOf[r]].push_back(i); } }
          for (int k = 0; k < nc; k++) { const int r = root(ci[k]); if (bigRoot[r]) consOf[compOf[r]].push_back(k); }
          std::vector<int> aOff(1, 0), cOff(1, 0), atom, ca, cb, acStart, acIdx; std::vector<double> len, S; std::vector<std::vector<std::pair<int, double>>> nbOf;
          std::vector<int> place(n, -1);
          for (int m = 0; m < ncomp; m++) {
              for (int a : atomsOf[m]) { place[a] = atom.size(); atom.push_back(a); inCl[a] = 1; }
              aOff.push_back(atom.size());
              const int cbase = ca.size();
              std::vector<std::vector<int>> inc(atomsOf[m].size());   // an atom's constraints (index << 1 | end)
              const int abase = aOff[m];
              for (int k : consOf[m]) {
                  const int c = ca.size(); ca.push_back(place[ci[k]]); cb.push_back(place[cj[k]]); len.push_back(cd[k]);
                  if (wv[ci[k]] + wv[cj[k]] == 0) throw OpenMMException("OmmLangevinMiddleIntegrator: a constraint between two massless particles");
                  S.push_back(1 / std::sqrt(wv[ci[k]] + wv[cj[k]]));
                  inc[place[ci[k]] - abase].push_back(c << 1); inc[place[cj[k]] - abase].push_back(c << 1 | 1);
              }
              cOff.push_back(ca.size());
              for (size_t i = 0; i < inc.size(); i++) { acStart.push_back(acIdx.size()); for (int e : inc[i]) acIdx.push_back(e); }
              nbOf.resize(ca.size());
              for (int c = cbase; c < (int)ca.size(); c++) {
                  for (int end = 0; end < 2; end++) {
                      const int at = end ? cb[c] : ca[c];
                      for (int e : inc[at - abase]) { const int j = e >> 1; if (j == c) continue;
                          nbOf[c].push_back({j, ((e & 1) == end ? -1.0 : 1.0) * wv[atom[at]] * S[c] * S[j]}); }
                  }
              }
          }
          acStart.push_back(acIdx.size());
          // (the rest at the first step: K takes the structure's angles where they are not the force field's)
          const System* sysp = &system; const double tolC = integ.getConstraintTolerance();
          bigBuild = [=](const std::vector<Vec3>& pos) mutable {
          const size_t NA = atom.size(), NC = ca.size();
          // K: the inverse of the coupling matrix at the reference angles - where two constraints share an atom, the
          // angle a third constraint between their other atoms fixes, else the HarmonicAngleForce term's (OpenMM's CCMA
          // makes those choices) - unless the structure's own angle, at the first step, is more than 0.12 in its cosine
          // from that, and then the structure's: a ring's angles are not its force field's equilibrium ones (a
          // histidine's five: 120 degrees each by the force field, 105-110 in the ring), and with those K was wrong
          // exactly there - the rings' constraints were the last to converge, 0.37 a pass where the rest were 0.2
          // (DHFR: 4.5 position passes a step to 3, 5.2 velocity passes to 4.5). Under 0.12 the difference is the
          // structure's thermal motion, and the force field's angle is the better mean (every angle from the structure:
          // HAngles 10 velocity passes for 6). M_cj = delta + w_shared S_c S_j cos(angle).
          std::map<std::pair<int, int>, double> consLen; std::map<std::tuple<int, int, int>, double> angle0;
          for (int k = 0; k < nc; k++) consLen[{std::min(ci[k], cj[k]), std::max(ci[k], cj[k])}] = cd[k];
          for (int f = 0; f < sysp->getNumForces(); f++) if (auto* ha = dynamic_cast<const HarmonicAngleForce*>(&sysp->getForce(f)))
              for (int q = 0; q < ha->getNumAngles(); q++) { int p1, p2, p3; double th, kk; ha->getAngleParameters(q, p1, p2, p3, th, kk); angle0[{std::min(p1, p3), p2, std::max(p1, p3)}] = th; }
          std::vector<std::vector<std::pair<int, double>>> Kof(NC);
          const double kCut = 0.02;
          for (int m = 0; m < ncomp; m++) {
              const int cbase = cOff[m], N = cOff[m + 1] - cbase;
              std::vector<std::vector<std::pair<int, double>>> M(N);
              for (int c = 0; c < N; c++) for (auto& e : nbOf[cbase + c]) {
                  const int j = e.first, g = cbase + c;
                  const int shared = (ca[g] == ca[j] || ca[g] == cb[j]) ? ca[g] : cb[g], oc = ca[g] == shared ? cb[g] : ca[g], oj = ca[j] == shared ? cb[j] : ca[j];
                  const int as = atom[shared], a1 = atom[oc], a2 = atom[oj]; double cs = 0; bool known = false;
                  auto t3 = consLen.find({std::min(a1, a2), std::max(a1, a2)});
                  if (t3 != consLen.end()) { cs = (len[g] * len[g] + len[j] * len[j] - t3->second * t3->second) / (2 * len[g] * len[j]); known = true; }
                  else { auto an = angle0.find({std::min(a1, a2), as, std::max(a1, a2)}); if (an != angle0.end()) { cs = std::cos(an->second); known = true; } }
                  { double v1[3], v2[3], n1 = 0, n2 = 0, dt = 0;   // (the angle as the structure has it)
                    for (int k = 0; k < 3; k++) { v1[k] = pos[a1][k] - pos[as][k]; v2[k] = pos[a2][k] - pos[as][k]; n1 += v1[k] * v1[k]; n2 += v2[k] * v2[k]; dt += v1[k] * v2[k]; }
                    const double sc = n1 * n2 > 0 ? dt / std::sqrt(n1 * n2) : cs;
                    if (std::isfinite(sc) && (!known || std::fabs(sc - cs) > 0.12)) { cs = sc; known = true; } }
                  if (known) M[c].push_back({j - cbase, wv[as] * S[g] * S[j] * cs});
              }
              // reverse Cuthill-McKee, a banded Cholesky factor, a column of the inverse a constraint
              std::vector<int> perm, pos(N, -1); perm.reserve(N);
              { std::vector<char> seen(N, 0);
                for (int s0 = 0; s0 < N; s0++) { if (seen[s0]) continue;
                    int start = s0;
                    for (int pass = 0; pass < 2; pass++) {   // a far node of the start's: a narrower band
                        std::vector<int> q{start}; std::vector<char> v2(N, 0); v2[start] = 1;
                        for (size_t h = 0; h < q.size(); h++) for (auto& e : M[q[h]]) if (!v2[e.first] && !seen[e.first]) { v2[e.first] = 1; q.push_back(e.first); }
                        start = q.back();
                    }
                    std::vector<int> q{start}; seen[start] = 1;
                    for (size_t h = 0; h < q.size(); h++) { std::vector<int> nx; for (auto& e : M[q[h]]) if (!seen[e.first]) { seen[e.first] = 1; nx.push_back(e.first); }
                        std::sort(nx.begin(), nx.end(), [&](int x, int y) { return M[x].size() < M[y].size(); }); for (int x : nx) q.push_back(x); }
                    for (int x : q) perm.push_back(x);
                } }
              std::reverse(perm.begin(), perm.end()); for (int i = 0; i < N; i++) pos[perm[i]] = i;
              int bw = 0; for (int c = 0; c < N; c++) for (auto& e : M[c]) bw = std::max(bw, std::abs(pos[c] - pos[e.first]));
              const int bs = bw + 1; std::vector<double> L((size_t)N * bs, 0.0);   // L(i, j), i - bw <= j <= i, at L[i * bs + (j - i + bw)]
              auto Lr = [&](int i, int j) -> double& { return L[(size_t)i * bs + (j - i + bw)]; };
              for (int c = 0; c < N; c++) { Lr(pos[c], pos[c]) = 1; for (auto& e : M[c]) if (pos[e.first] < pos[c]) Lr(pos[c], pos[e.first]) += e.second; }
              for (int i = 0; i < N; i++) {
                  for (int j = std::max(0, i - bw); j <= i; j++) {
                      double v = Lr(i, j); for (int k = std::max(std::max(0, i - bw), j - bw); k < j; k++) v -= Lr(i, k) * Lr(j, k);
                      if (j == i) { if (v <= 0) throw OpenMMException("OmmLangevinMiddleIntegrator: the constraints' coupling matrix is not positive definite (redundant constraints?)"); Lr(i, i) = std::sqrt(v); }
                      else Lr(i, j) = v / Lr(j, j);
                  }
              }
              const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency())); std::vector<std::thread> th;
              for (int w = 0; w < nth; w++) th.emplace_back([&, w]() {
                  std::vector<double> x(N);
                  for (int col = w; col < N; col += nth) {
                      std::fill(x.begin(), x.end(), 0.0); x[col] = 1;
                      for (int i = col; i < N; i++) { double v = x[i]; for (int k = std::max(col, i - bw); k < i; k++) v -= Lr(i, k) * x[k]; x[i] = v / Lr(i, i); }
                      for (int i = N - 1; i >= 0; i--) { double v = x[i]; for (int k = i + 1; k <= std::min(N - 1, i + bw); k++) v -= Lr(k, i) * x[k]; x[i] = v / Lr(i, i); }
                      auto& row = Kof[cbase + perm[col]];
                      for (int i = 0; i < N; i++) if (std::fabs(x[i]) > kCut || i == col) row.push_back({cbase + perm[i], x[i]});
                  }
              });
              for (auto& t : th) t.join();
          }
          // the kernel's arrays. A component's atoms and constraints start at a multiple of 32 (a warp's 32 are a group
          // of K's layout, and of the atoms' constraints'); the constraints are numbered by their rows' lengths, the
          // atoms (in the shared arrays) by their constraints' number, the longest first
          int maxA = 0, maxC = 0; std::vector<int> cOffP(1, 0), aOffP(1, 0), aCnt, cCnt;
          for (int m = 0; m < nb; m++) {
              const int A = aOff[m + 1] - aOff[m], C = cOff[m + 1] - cOff[m]; maxA = std::max(maxA, A); maxC = std::max(maxC, C); aCnt.push_back(A); cCnt.push_back(C);
              aOffP.push_back(aOffP.back() + A); cOffP.push_back(cOffP.back() + C);
              if (m + 1 < nb) { aOffP.back() = (aOffP.back() + 31) & ~31; cOffP.back() = (cOffP.back() + 31) & ~31; }
          }
          // (shared: the atoms' corrections, the residuals, the constraints' corrections - and under them, the atoms' positions in double)
          bigShared = std::max((3 * (size_t)maxA + 4 * (size_t)maxC + 3) * 4, 24 * (size_t)maxA); bigShared = (bigShared + 7) & ~(size_t)7;
          const size_t NAP = aOffP.back(), NCP = cOffP.back(), NGA = (NAP + 31) / 32, NGC = (NCP + 31) / 32;
          std::vector<unsigned short> cA(NCP, 0), cB(NCP, 0), perm(NAP, 0); std::vector<float> cS(NCP, 0), cInvD(NCP, 0), aWf(NAP, 0); std::vector<double> cDd(NCP, 1), aW(NAP, 0);
          std::vector<int> kOff(NGC, 0), kLen(NGC, 0), aiOff(NGA, 0), aiDeg(NGA, 0), aInc, atomP(NAP, 0), newOf(NC); std::vector<unsigned> kE;
          double kMax = 0; for (auto& row : Kof) for (auto& e : row) kMax = std::max(kMax, std::fabs(e.second));
          const double kScale = kMax / 32767;
          for (int m = 0; m < nb; m++) {
              const int cb0 = cOff[m], N = cOff[m + 1] - cb0, ab0 = aOff[m], A = aOff[m + 1] - ab0; std::vector<int> ord(N), aord(A), aNew(A);
              for (int c = 0; c < N; c++) ord[c] = cb0 + c;
              std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return Kof[x].size() > Kof[y].size(); });
              for (int c = 0; c < N; c++) newOf[ord[c]] = c;   // (the place in the component)
              auto degOf = [&](int i) { return acStart[i + 1] - acStart[i]; };
              for (int i = 0; i < A; i++) aord[i] = ab0 + i;
              std::stable_sort(aord.begin(), aord.end(), [&](int x, int y) { return degOf(x) > degOf(y); });
              for (int i = 0; i < A; i++) aNew[aord[i] - ab0] = i;
              for (int c = 0; c < N; c++) { const int o = ord[c], g = cOffP[m] + c; cA[g] = aNew[ca[o] - ab0]; cB[g] = aNew[cb[o] - ab0]; cS[g] = (float)S[o]; cInvD[g] = (float)(1 / len[o]); cDd[g] = len[o]; }
              for (int g0 = 0; g0 < N; g0 += 32) {
                  int L = 0; for (int c = g0; c < std::min(N, g0 + 32); c++) L = std::max(L, (int)Kof[ord[c]].size());
                  L = (L + 3) & ~3; const size_t at = kE.size(); kOff[(cOffP[m] + g0) >> 5] = (int)at; kLen[(cOffP[m] + g0) >> 5] = L;
                  kE.resize(at + (size_t)L * 32, 0u);
                  for (int c = g0; c < std::min(N, g0 + 32); c++) { const auto& row = Kof[ord[c]];
                      for (size_t q = 0; q < row.size(); q++) kE[at + q * 32 + (c - g0)] = (unsigned)newOf[row[q].first] | (unsigned)(unsigned short)(short)std::lround(row[q].second / kScale) << 16; }
              }
              for (int i = 0; i < A; i++) { atomP[aOffP[m] + i] = atom[ab0 + i]; aW[aOffP[m] + i] = wv[atom[ab0 + i]]; perm[aOffP[m] + i] = aNew[i]; aWf[aOffP[m] + aNew[i]] = (float)wv[atom[ab0 + i]]; }
              for (int g0 = 0; g0 < A; g0 += 32) {
                  int D = 0; for (int i = g0; i < std::min(A, g0 + 32); i++) D = std::max(D, degOf(aord[i]));
                  const size_t at = aInc.size(); aiOff[(aOffP[m] + g0) >> 5] = (int)at; aiDeg[(aOffP[m] + g0) >> 5] = D; aInc.resize(at + (size_t)D * 32, N << 1);
                  for (int i = g0; i < std::min(A, g0 + 32); i++) for (int q = 0; q < degOf(aord[i]); q++) { const int e = acIdx[acStart[aord[i]] + q]; aInc[at + (size_t)q * 32 + (i - g0)] = newOf[e >> 1] << 1 | (e & 1); }
              }
          }
          auto up = [&](const void* h, size_t bytes) { void* d; CK(cudaMalloc(&d, std::max<size_t>(bytes, 8))); if (bytes) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); bigMem.push_back(d); return d; };
          auto work = [&](size_t bytes) { void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemset(d, 0, bytes)); bigMem.push_back(d); return d; };
          big.ncomp = nb; big.maxA = maxA; big.maxC = maxC; big.kScale = (float)kScale; big.NC = NCP;
          big.aOff = (int*)up(aOffP.data(), aOffP.size() * 4); big.cOff = (int*)up(cOffP.data(), cOffP.size() * 4); big.aCnt = (int*)up(aCnt.data(), aCnt.size() * 4); big.cCnt = (int*)up(cCnt.data(), cCnt.size() * 4); big.atom = (int*)up(atomP.data(), NAP * 4);
          big.aiOff = (int*)up(aiOff.data(), NGA * 4); big.aiDeg = (int*)up(aiDeg.data(), NGA * 4); big.aInc = (int*)up(aInc.data(), aInc.size() * 4);
          big.kOff = (int*)up(kOff.data(), NGC * 4); big.kLen = (int*)up(kLen.data(), NGC * 4); big.kE = (unsigned*)up(kE.data(), kE.size() * 4);
          big.cA = (unsigned short*)up(cA.data(), NCP * 2); big.cB = (unsigned short*)up(cB.data(), NCP * 2); big.perm = (unsigned short*)up(perm.data(), NAP * 2);
          big.cS = (float*)up(cS.data(), NCP * 4); big.cInvD = (float*)up(cInvD.data(), NCP * 4); big.aWf = (float*)up(aWf.data(), NAP * 4);
          big.cD = (double*)up(cDd.data(), NCP * 8); big.aW = (double*)up(aW.data(), NAP * 8);
          big.cBv = (float*)work(3 * NCP * 4); big.cPrev = (float*)work(NCP * 4); big.cRV = (double*)work(NCP * 8); big.cDU = (double*)work(3 * NCP * 8); big.X = (double*)work(3 * NAP * 8); big.V = (double*)work(3 * NAP * 8);
          big.flag = (int*)work(16); big.maxIt = 60; big.tol = (float)tolC;
          if (cu.getUseDoublePrecision()) CK(cudaFuncSetAttribute(ommBigStep<double4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bigShared));
          else CK(cudaFuncSetAttribute(ommBigStep<float4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bigShared));
          // the components past a block: ommGrid*'s arrays, the same K (its rows a group of 32 constraints at a time)
          const int ga0 = aOff[nb], gc0 = cOff[nb], GA = (int)NA - ga0, GC = (int)NC - gc0;
          if (GC) {
              std::vector<int> ord(GC), gnew(GC); for (int c = 0; c < GC; c++) ord[c] = gc0 + c;
              std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return Kof[x].size() > Kof[y].size(); });
              for (int c = 0; c < GC; c++) gnew[ord[c] - gc0] = c;
              const int NG = (GC + 31) / 32; int D = 0; for (int i = ga0; i < (int)NA; i++) D = std::max(D, acStart[i + 1] - acStart[i]);
              std::vector<int> gA(GC), gB(GC), kOff(NG), kLen(NG), nOff(NG), nLen(NG), kJ, nJ, gInc((size_t)D * GA, -1), gAtom(GA); std::vector<float> gS(GC), gInvD(GC), kV, nC; std::vector<double> gD(GC), gW(GA);
              for (int i = 0; i < GA; i++) { gAtom[i] = atom[ga0 + i]; gW[i] = wv[atom[ga0 + i]]; for (int q = acStart[ga0 + i]; q < acStart[ga0 + i + 1]; q++) gInc[(size_t)(q - acStart[ga0 + i]) * GA + i] = gnew[(acIdx[q] >> 1) - gc0] << 1 | (acIdx[q] & 1); }
              for (int c = 0; c < GC; c++) { const int o = ord[c]; gA[c] = ca[o] - ga0; gB[c] = cb[o] - ga0; gS[c] = (float)S[o]; gInvD[c] = (float)(1 / len[o]); gD[c] = len[o]; }
              for (int g0 = 0; g0 < GC; g0 += 32) {
                  const int g1 = std::min(GC, g0 + 32); int L = 0, Ln = 0;
                  for (int c = g0; c < g1; c++) { const int o = ord[c]; L = std::max(L, (int)Kof[o].size()); Ln = std::max(Ln, acStart[ca[o] + 1] - acStart[ca[o]] + acStart[cb[o] + 1] - acStart[cb[o]]); }
                  L = (L + 3) & ~3; size_t at = kJ.size(); kOff[g0 >> 5] = (int)at; kLen[g0 >> 5] = L; kJ.resize(at + (size_t)L * 32, 0); kV.resize(at + (size_t)L * 32, 0.f);
                  for (int c = g0; c < g1; c++) { const auto& row = Kof[ord[c]]; for (size_t q = 0; q < row.size(); q++) { kJ[at + q * 32 + (c - g0)] = gnew[row[q].first - gc0]; kV[at + q * 32 + (c - g0)] = (float)row[q].second; } }
                  at = nJ.size(); nOff[g0 >> 5] = (int)at; nLen[g0 >> 5] = Ln; nJ.resize(at + (size_t)Ln * 32, 0); nC.resize(at + (size_t)Ln * 32, 0.f);
                  for (int c = g0; c < g1; c++) { const int o = ord[c]; int q = 0;   // x_a - x_b's correction: + w_a sum over a's constraints, - w_b over b's (each +-F by its end there)
                      for (int end = 0; end < 2; end++) { const int ap = end ? cb[o] : ca[o];
                          for (int e = acStart[ap]; e < acStart[ap + 1]; e++, q++) { nJ[at + (size_t)q * 32 + (c - g0)] = gnew[(acIdx[e] >> 1) - gc0]; nC[at + (size_t)q * 32 + (c - g0)] = (float)((end ? -1.0 : 1.0) * ((acIdx[e] & 1) ? 1.0 : -1.0) * wv[atom[ap]]); } } }
              }
              grid.NA = GA; grid.NC = GC; grid.D = D; grid.tol = (float)tolC;
              gridPairs(tolC);
              grid.atom = (int*)up(gAtom.data(), GA * 4); grid.aInc = (int*)up(gInc.data(), gInc.size() * 4); grid.cA = (int*)up(gA.data(), GC * 4); grid.cB = (int*)up(gB.data(), GC * 4);
              grid.nbOff = (int*)up(nOff.data(), NG * 4); grid.nbLen = (int*)up(nLen.data(), NG * 4); grid.nbJ = (int*)up(nJ.data(), nJ.size() * 4); grid.nbC = (float*)up(nC.data(), nC.size() * 4);
              grid.kOff = (int*)up(kOff.data(), NG * 4); grid.kLen = (int*)up(kLen.data(), NG * 4); grid.kJ = (int*)up(kJ.data(), kJ.size() * 4); grid.kV = (float*)up(kV.data(), kV.size() * 4);
              grid.cS = (float*)up(gS.data(), GC * 4); grid.cInvD = (float*)up(gInvD.data(), GC * 4); grid.cD = (double*)up(gD.data(), GC * 8); grid.aW = (double*)up(gW.data(), GA * 8);
              grid.X = (double*)work(3 * (size_t)GA * 8); grid.V = (double*)work(3 * (size_t)GA * 8); grid.B = (double*)work(3 * (size_t)GC * 8); grid.rv = (double*)work((size_t)GC * 8); grid.du = (double*)work(3 * (size_t)GC * 8);
              grid.lam = (double*)work((size_t)GC * 8); grid.F = (double*)work(3 * (size_t)GC * 8); grid.r = (float*)work((size_t)GC * 4); grid.prev = (float*)work((size_t)GC * 4);
              grid.worst = (int*)work(2 * OMM_GRIDW * 4); grid.done = (int*)work(8); grid.tail = (int*)work(8); grid.flag = (int*)work(16);
          }
          };
      } }
    for (int i = 0; i < n; i++) if (!inCl[i]) { omm::Cluster U{}; U.atom[0] = i; U.na = 1; hc.push_back(U); }
    nunits = hc.size();
    CK(cudaMalloc(&units, nunits * sizeof(omm::Cluster))); CK(cudaMemcpy(units, hc.data(), nunits * sizeof(omm::Cluster), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&invm, n * 8)); CK(cudaMemcpy(invm, wv.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&internal, n * 4)); CK(cudaMalloc(&stepCount, 8)); CK(cudaMemset(stepCount, 0, 8)); CK(cudaMalloc(&ke, 8)); CK(cudaMalloc(&ctxStep, 8)); CK(cudaMalloc(&mom, 2 * sizeof(double4))); CK(cudaMalloc(&momBins, OMM_PBINS * sizeof(double4))); CK(cudaMemset(momBins, 0, OMM_PBINS * sizeof(double4))); CK(cudaMemset(mom, 0, 2 * sizeof(double4)));
    CK(cudaStreamCreate(&gs)); gq = std::make_shared<CudaQueue>((CUstream)gs);
    const double dt = integ.getStepSize(), kB = 0.00831446261815324;
    ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-integ.getFriction() * dt); ic.kT = kB * integ.getTemperature();
    ic.seed = integ.getRandomNumberSeed() ? (unsigned)integ.getRandomNumberSeed() : (unsigned)std::random_device{}();   // (0: a fresh seed, as OpenMM's)
    ic.tol = (float)integ.getConstraintTolerance();
    Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c);
    ic.L[0] = a[0]; ic.L[1] = b[1]; ic.L[2] = c[2]; for (int k = 0; k < 3; k++) ic.invL[k] = 1 / ic.L[k];   // (wrapv: a cluster split by the box)
    ic.off[0] = b[0]; ic.off[1] = c[0]; ic.off[2] = c[1];
    CK(cudaMemcpyToSymbol(omm::IC, &ic, sizeof ic)); shared->constsOf = this;
    // a run of steps can be one graph only if every force evaluates on the device alone and keeps no state between steps
    // a graph would freeze: the forces known to (the bonded, the custom bonded and external ones, omm's), the
    // CMMotionRemover, which the graph does itself, and a MonteCarloBarostat, whose moves are on steps taken directly.
    // Anything else - another barostat, OpenMM's NonbondedForce (its list checks its size on the host), a force from
    // another plugin - and the steps are taken one at a time, OpenMM's way.
    for (int i = 0; i < system.getNumForces(); i++) {
        const Force& f = system.getForce(i);
        if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) { cmFreq = std::max(1, cm->getFrequency()); continue; }
        // (OpenMM's four Monte Carlo barostats count their calls the same way and move the box through the same kernel;
        // two in one System, or one with frequency 0, and the steps are taken one at a time)
        { int fq = -1;
          if (auto* mc = dynamic_cast<const MonteCarloBarostat*>(&f)) { fq = mc->getFrequency(); devBaroOk = integ.deviceBarostat && !barostat; baroKind = 0; }
          else if (auto* ma = dynamic_cast<const MonteCarloAnisotropicBarostat*>(&f)) { fq = ma->getFrequency(); devBaroOk = integ.deviceBarostat && !barostat && (ma->getScaleX() || ma->getScaleY() || ma->getScaleZ()); baroKind = 1; }
          else if (auto* mb = dynamic_cast<const MonteCarloMembraneBarostat*>(&f)) { fq = mb->getFrequency(); devBaroOk = integ.deviceBarostat && !barostat; baroKind = 2; }
          else if (auto* mf = dynamic_cast<const MonteCarloFlexibleBarostat*>(&f)) { fq = mf->getFrequency(); devBaroOk = integ.deviceBarostat && !barostat && mf->getScaleMoleculesAsRigid(); baroKind = 3; }
          if (fq > 0 && !barostat) { barostat = true; baroFreq = fq; baroForce = &f; continue; } }
        // (a CustomExternalForce: its energy is not a rigid molecule's to keep, and periodic it takes the box as a launch
        // argument - both omm-md's loop's own kernel's to take; outside the loop the barostat's moves are OpenMM's, and
        // with a periodic one the steps are taken one at a time: executeIn)
        if (dynamic_cast<const CustomExternalForce*>(&f)) { externalForce = true; if (f.usesPeriodicBoundaryConditions()) periodicExt = true; }
        // (a CustomCentroidBondForce: a kernel of omm-md's loop's; OpenMM's own is not known to run in a graph - outside the loop the steps are taken one at a time)
        else if (dynamic_cast<const CustomCentroidBondForce*>(&f) || dynamic_cast<const RMSDForce*>(&f) || cvNative(f)) { needLoop = true; continue; }
        // (a CustomNonbondedForce the loop takes: OpenMM's own keeps a list of its utilities' - the host between steps)
        else if (pairNative(f, system)) { needLoop = true; pairForces = true; continue; }
        else if ((dynamic_cast<const CustomGBForce*>(&f) || dynamic_cast<const GBSAOBCForce*>(&f)) && shared->deviceForces.count(&f)) continue;   // (a CustomGBForce or GBSAOBCForce in omm's own kernels: OmmGB.cuh - on the device alone)   // (a CustomCVForce of the loop's kinds: OpenMM evaluates its expression on the host)
        else if (!dynamic_cast<const OmmNonbondedForce*>(&f) && f.usesPeriodicBoundaryConditions()) boxInGraphs = false;
        if (dynamic_cast<const HarmonicBondForce*>(&f) || dynamic_cast<const HarmonicAngleForce*>(&f) || dynamic_cast<const PeriodicTorsionForce*>(&f) ||
            dynamic_cast<const RBTorsionForce*>(&f) || dynamic_cast<const CMAPTorsionForce*>(&f) || dynamic_cast<const CustomBondForce*>(&f) ||
            dynamic_cast<const CustomAngleForce*>(&f) || dynamic_cast<const CustomTorsionForce*>(&f) || dynamic_cast<const CustomExternalForce*>(&f) ||
            dynamic_cast<const CustomCompoundBondForce*>(&f) || dynamic_cast<const OmmNonbondedForce*>(&f)) continue;
        if (graphable) fprintf(stderr, "OmmLangevinMiddleIntegrator: the System's %s needs the host between steps: stepping one at a time\n", f.getName().c_str());
        graphable = false;
    }
    if (!baroForce || !boxInGraphs || !graphable) devBaroOk = false;
    if (barostat && !boxInGraphs && graphable) {
        fprintf(stderr, "OmmLangevinMiddleIntegrator: a periodic force beside the barostat takes the box as a launch argument: stepping one at a time\n");
        graphable = false;
    }
    icBox[0] = seenBox[0] = a; icBox[1] = seenBox[1] = b; icBox[2] = seenBox[2] = c;
    // omm-md's loop in the graphs (Native): what the System must be for it
    { auto no = [&](const std::string& w) { if (nat.why.empty()) nat.why = w; };
      if (!integ.nativeLoop) no("nativeLoop is off");
      std::vector<OmmSite> hSites; std::vector<OmmLocalSite> hLocal; std::vector<OmmSymSite> hSym;
      for (int i = 0; i < n; i++) if (system.isVirtualSite(i)) {
          const VirtualSite& vs = system.getVirtualSite(i); OmmSite T{}; T.site = i;
          if (auto* s2 = dynamic_cast<const TwoParticleAverageSite*>(&vs)) { T.kind = 2; for (int k = 0; k < 2; k++) { T.p[k] = s2->getParticle(k); T.w[k] = s2->getWeight(k); } }
          else if (auto* s3 = dynamic_cast<const ThreeParticleAverageSite*>(&vs)) { T.kind = 3; for (int k = 0; k < 3; k++) { T.p[k] = s3->getParticle(k); T.w[k] = s3->getWeight(k); } }
          else if (auto* so = dynamic_cast<const OutOfPlaneSite*>(&vs)) { T.kind = 4; for (int k = 0; k < 3; k++) T.p[k] = so->getParticle(k); T.w[0] = so->getWeight12(); T.w[1] = so->getWeight13(); T.w[2] = so->getWeightCross(); }
          else if (auto* lc = dynamic_cast<const LocalCoordinatesSite*>(&vs)) {
              OmmLocalSite L{}; L.site = i; L.np = lc->getNumParticles();
              if (L.np > 4) { no("a LocalCoordinatesSite of more than four atoms"); break; }
              std::vector<double> wo, wx, wy; lc->getOriginWeights(wo); lc->getXWeights(wx); lc->getYWeights(wy); const Vec3 lp = lc->getLocalPosition();
              for (int k = 0; k < L.np; k++) { L.p[k] = lc->getParticle(k); L.wo[k] = wo[k]; L.wx[k] = wx[k]; L.wy[k] = wy[k]; if (system.isVirtualSite(L.p[k])) no("a virtual site placed from another"); }
              for (int d = 0; d < 3; d++) L.l[d] = lp[d];
              hLocal.push_back(L); continue;
          }
          else if (auto* sy = dynamic_cast<const SymmetrySite*>(&vs)) {
              OmmSymSite Y{}; Y.site = i; Y.p = sy->getParticle(0); Y.box = sy->getUseBoxVectors(); Vec3 rx, ry, rz; sy->getRotationMatrix(rx, ry, rz); const Vec3 off = sy->getOffsetVector();
              for (int d = 0; d < 3; d++) { Y.R[d] = rx[d]; Y.R[3 + d] = ry[d]; Y.R[6 + d] = rz[d]; Y.t[d] = off[d]; }
              if (system.isVirtualSite(Y.p)) no("a virtual site placed from another");
              hSym.push_back(Y); symSites = true; continue;
          }
          else { no("a virtual site of a kind omm-md's loop does not place"); break; }
          for (int k = 0; k < (T.kind == 2 ? 2 : 3); k++) if (system.isVirtualSite(T.p[k])) no("a virtual site placed from another");
          hSites.push_back(T);
      }
      const int groups = integ.getIntegrationForceGroups(); int ommForces = 0;
      for (int i = 0; i < system.getNumForces(); i++) {
          const Force& f = system.getForce(i);
          if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) continue;   // (every frequency: the step's start zeroes the momentum it removes on the steps between)
          if (&f == baroForce) continue;   // (the barostat, its moves on the device: nativeOn)
          if (dynamic_cast<const OmmNonbondedForce*>(&f)) ommForces++;
          else if (!dynamic_cast<const HarmonicBondForce*>(&f) && !dynamic_cast<const HarmonicAngleForce*>(&f) && !dynamic_cast<const PeriodicTorsionForce*>(&f) && !dynamic_cast<const CMAPTorsionForce*>(&f) && !dynamic_cast<const RBTorsionForce*>(&f) && !dynamic_cast<const CustomExternalForce*>(&f) &&
                   !dynamic_cast<const CustomBondForce*>(&f) && !dynamic_cast<const CustomAngleForce*>(&f) && !dynamic_cast<const CustomTorsionForce*>(&f) &&
                   !dynamic_cast<const CustomCompoundBondForce*>(&f) &&
                   !dynamic_cast<const CustomCentroidBondForce*>(&f) && !dynamic_cast<const RMSDForce*>(&f) && !cvNative(f) && !pairNative(f, system)) no("the System's " + f.getName());
          // (a force outside the integration's groups is no part of the step - but a barostat's move takes every force's
          // energy: one whose energy a move changes keeps the loop off beside a barostat)
          if (!((groups >> f.getForceGroup()) & 1) && (dynamic_cast<const OmmNonbondedForce*>(&f) || (baroForce && (dynamic_cast<const CustomExternalForce*>(&f) || dynamic_cast<const CustomCVForce*>(&f) || dynamic_cast<const RMSDForce*>(&f) || dynamic_cast<const CustomNonbondedForce*>(&f))))) no("a force outside the integration's force groups");
      }
      if (ommForces != 1) no("not one omm force in the System");
      if (nat.why.empty()) {
          // the step kernel's units, compact (integrate.cuh's Unit and UnitShape; md.cu)
          std::vector<omm::Unit> hU; std::vector<omm::UnitShape> hS; std::map<std::vector<double>, int> seen; double total = 0;
          for (int i = 0; i < n; i++) total += mass[i];
          for (int u = 0; u < nunits; u++) {
              const omm::Cluster& C = hc[u]; omm::UnitShape S{};
              if (C.na == 1 && system.isVirtualSite(C.atom[0])) continue;   // (a site: ommSitePlace's)
              hU.push_back(omm::Unit{}); omm::Unit& U_ = hU.back(); S.na = C.na; S.nc = C.nc; S.water = C.water; S.dOH = C.dOH; S.dHH = C.dHH;
              std::vector<double> key = {(double)C.na, (double)C.nc, (double)C.water, C.dOH, C.dHH};
              for (int k = 0; k < 3; k++) { S.d2[k] = k < C.nc ? C.d2[k] : 0.f; key.push_back(S.d2[k]); }
              for (int t = 0; t < 4; t++) { S.w[t] = t < C.na ? wv[C.atom[t]] : 0; key.push_back(S.w[t]); U_.atom[t] = C.atom[t < C.na ? t : 0]; }
              auto it = seen.find(key); if (it == seen.end()) { it = seen.emplace(key, (int)hS.size()).first; hS.push_back(S); }
              U_.shape = it->second;
          }
          nat.nU = (int)hU.size(); nat.nSites = (int)hSites.size(); nat.nLocal = (int)hLocal.size(); nat.nSym = (int)hSym.size();
          if (nat.nSym) { CK(cudaMalloc(&nat.dSym, hSym.size() * sizeof(OmmSymSite))); CK(cudaMemcpy(nat.dSym, hSym.data(), hSym.size() * sizeof(OmmSymSite), cudaMemcpyHostToDevice)); }
          if (nat.nLocal) { CK(cudaMalloc(&nat.dLocal, hLocal.size() * sizeof(OmmLocalSite))); CK(cudaMemcpy(nat.dLocal, hLocal.data(), hLocal.size() * sizeof(OmmLocalSite), cudaMemcpyHostToDevice)); }
          if (nat.nSites) { CK(cudaMalloc(&nat.dSites, hSites.size() * sizeof(OmmSite))); CK(cudaMemcpy(nat.dSites, hSites.data(), hSites.size() * sizeof(OmmSite), cudaMemcpyHostToDevice)); }
          nat.invM = cmFreq && total > 0 ? 1 / total : 0;   // (no CMMotionRemover: no removal)
          CK(cudaMalloc(&nat.dU, hU.size() * sizeof(omm::Unit))); CK(cudaMemcpy(nat.dU, hU.data(), hU.size() * sizeof(omm::Unit), cudaMemcpyHostToDevice));
          CK(cudaMalloc(&nat.dShape, hS.size() * sizeof(omm::UnitShape))); CK(cudaMemcpy(nat.dShape, hS.data(), hS.size() * sizeof(omm::UnitShape), cudaMemcpyHostToDevice));
          CK(cudaMalloc(&nat.x, n * sizeof(double3))); CK(cudaMalloc(&nat.v, n * sizeof(double3))); CK(cudaMalloc(&nat.f, n * sizeof(float4)));
          if (cu.getUseDoublePrecision()) CK(cudaMalloc(&nat.fD, n * sizeof(double4)));
          CK(cudaMalloc(&nat.P, (3 + 4 * omm::PBINS) * 8)); CK(cudaMemset(nat.P, 0, (3 + 4 * omm::PBINS) * 8));
          CK(cudaMalloc(&nat.flags, 2 * NFL * 4)); CK(cudaMemset(nat.flags, 0, 2 * NFL * 4));
          CK(cudaMalloc(&nat.bwork, 16)); CK(cudaMemset(nat.bwork, 0, 16)); CK(cudaMalloc(&nat.span, 4)); CK(cudaMemset(nat.span, 0, 4));
          { std::vector<int> id(n); for (int i = 0; i < n; i++) id[i] = i; CK(cudaMalloc(&nat.ident, n * 4)); CK(cudaMemcpy(nat.ident, id.data(), n * 4, cudaMemcpyHostToDevice)); }
          CK(cudaDeviceGetAttribute(&nat.nSM, cudaDevAttrMultiProcessorCount, cu.getDeviceIndex()));
      } }
    if (nh) {
        if (integ.nhChain > 8) throw OpenMMException("OmmNoseHooverIntegrator: a chain of at most 8 beads");
        static const double W1[] = {1.0}, W3[] = {0.828981543588751, -0.657963087177502, 0.828981543588751},
            W5[] = {0.2967324292201065, 0.2967324292201065, -0.186929716880426, 0.2967324292201065, 0.2967324292201065},
            W7[] = {0.78451361047756, 0.235573213359357, -1.17767998417887, 1.31518632068391, -1.17767998417887, 0.235573213359357, 0.78451361047756};
        const double* W = integ.nhYS == 1 ? W1 : integ.nhYS == 3 ? W3 : integ.nhYS == 5 ? W5 : integ.nhYS == 7 ? W7 : nullptr;
        if (!W) throw OpenMMException("OmmNoseHooverIntegrator: the number of Yoshida-Suzuki weights must be 1, 3, 5 or 7");
        if (integ.nhMTS < 1) throw OpenMMException("OmmNoseHooverIntegrator: at least one multiple time step");
        // (OpenMM's count: three a particle with mass, less the constraints, less three with a CMMotionRemover)
        int massive = 0; for (int i = 0; i < n; i++) massive += system.getParticleMass(i) > 0;
        nhK.len = integ.nhChain; nhK.mts = integ.nhMTS; nhK.nys = integ.nhYS; nhK.ndof = 3 * massive - nc - (cmFreq ? 3 : 0);
        for (int k = 0; k < integ.nhYS; k++) nhK.w[k] = W[k];
        nhK.kT = kB * integ.getTemperature(); nhK.dt = (float)dt; nhK.freq = (float)integ.nhFrequency;
        CK(cudaMalloc(&nhState, 17 * 8)); CK(cudaMemset(nhState, 0, 17 * 8)); { const double one = 1; CK(cudaMemcpy(nhState + 16, &one, 8, cudaMemcpyHostToDevice)); }
        CK(cudaMalloc(&keBins, OMM_PBINS * 8)); CK(cudaMemset(keBins, 0, OMM_PBINS * 8));
    }
}

void IntegrateOmmLangevinMiddleKernel::oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, cudaStream_t st, int offset, bool captured, bool move, int next) {
    // the step's start as OpenMM's integrators take it: the forces' updates (a CMMotionRemover, a barostat), or inside a
    // graph the CMMotionRemover's removal on the device
    // (the barostat's moves on the device: OpenMM's barostat is not called - the other forces' updates as ContextImpl makes them)
    // omm's force, when it is the context's one and every atom is a unit's, with nothing moving atoms or forces behind the
    // step kernel (single or mixed precision; no virtual sites): its forces are read by the step kernel from the engine's
    // slots - no ommOut - and, when a step follows in the graph (next; 2: a barostat's move), that step's positions go to
    // the engine from the step kernel - no ommIn (OmmForce.cu: OmmSlotForces, OmmNextIn). Both kernels were passes over
    // every atom alone on the device, 39 and 19 us of Cellulose's step
    OmmNextIn N; OmmSlotForces F;
    const bool own = captured && !cu.getUseDoublePrecision() && !(shared->links.size() == 1 && shared->links[0]->nb->prm.dbl) && !big.ncomp && !grid.NC && !vsites && shared->links.size() == 1 && shared->links[0]->nextIn && shared->links[0]->nextIn(N, next == 2);
    if (!own || !next) N = OmmNextIn{};
    if (own) { F.fslot = shared->links[0]->nb->fslot; F.slotOf = shared->links[0]->nb->inv; }
    if (!captured && baroOn()) { bool invalid = false; for (ForceImpl* fi : context.getForceImpls()) if (fi != baro) fi->updateContextState(context, invalid); shared->baroMoved = false; }
    else if (!captured) { shared->baroMoved = false; context.updateContextState(); if (baro) baroCalls++; }
    else if (cmFreq) {
        double4* velm = (double4*)cu.getVelm().getDevicePointer();
        ommMomentumBins<<<1, OMM_PBINS, 0, st>>>(momBins, mom, ctxStep, offset, cmFreq, offset > 0);
        if (offset == 0) ommMomentum<<<(n + 255) / 256, 256, 0, st>>>(n, velm, mom, ctxStep, offset, cmFreq);
    }
    // (after a barostat's move the buffer holds this state's forces already - OmmShared - and a rejected move leaves only
    // the list to bring back to the old box; not with virtual sites, whose forces OpenMM moves at an evaluation's end,
    // nor with a CustomNonbondedForce, whose forces it leaves out when asked for the energy alone)
    if (!captured && shared->baroMoved && shared->baroForcesOk && graphable && !vsites && !pairForces) {
        if (shared->baroRejected) for (OmmLink* l : shared->links) l->listOnly(context);
    } else {
        if (own) shared->links[0]->noOut = true;
        if (move) shared->links[0]->beforeOut = [this](cudaStream_t s1) { baroHook(s1); };
        try { context.calcForcesAndEnergy(true, false, integ.getIntegrationForceGroups()); } catch (...) { if (move) shared->links[0]->beforeOut = nullptr; if (own) shared->links[0]->noOut = false; throw; }
        if (move) shared->links[0]->beforeOut = nullptr;
        if (own && shared->links[0]->noOut) { shared->links[0]->noOut = false; N = OmmNextIn{}; F = OmmSlotForces{}; }   // (not in the integration's force groups: not evaluated)
    }
    for (OmmLink* l : shared->links) if (l->pending) { CK(cudaStreamWaitEvent(st, l->done, 0)); l->pending = false; }   // (omm's forces, beside OpenMM's: OmmForce.cu)
    if (move) {   // (an accepted move: OpenMM's positions scaled - after its bonded kernel has read them - and the step kernel's box)
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        if (cu.getUseDoublePrecision()) ommBaroApply<double4><<<(n + 255) / 256, 256, 0, st>>>(n, (double4*)cu.getPosq().getDevicePointer(), atomIndex, baroMol, baroCentre, baroInv, baroS);
        else ommBaroApply<float4><<<(n + 255) / 256, 256, 0, st>>>(n, (float4*)cu.getPosq().getDevicePointer(), atomIndex, baroMol, baroCentre, baroInv, baroS);
        void* ic; CK(cudaGetSymbolAddress(&ic, omm::IC)); ommBaroIC<<<1, 1, 0, st>>>(baroS, (omm::IntegratorConsts*)ic);
    }
    const long long* force = (const long long*)cu.getLongForceBuffer().getDevicePointer();
    double4* velm = (double4*)cu.getVelm().getDevicePointer();
    // (Nose-Hoover: the kick, the chain from its kinetic energy, the rest of the step - phases 1 and 2)
    for (int phase = nh ? 1 : 0; phase <= (nh ? 2 : 0); phase++) {
        const int cmf = captured && phase != 2 ? cmFreq : 0; double4* bins = captured && cmFreq && phase != 1 ? momBins : nullptr;
        if (cu.getUseDoublePrecision())
            ommIntegrate<double4><<<std::max(1, (nunits + 31) / 32), 32, 0, st>>>(nunits, units, internal, (double4*)cu.getPosq().getDevicePointer(), nullptr, velm, force, cu.getPaddedNumAtoms(), invm, stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState + 16, keBins);
        else
            ommIntegrate<float4><<<std::max(1, (nunits + 31) / 32), 32, 0, st>>>(nunits, units, internal, (float4*)cu.getPosq().getDevicePointer(), (float4*)cu.getPosqCorrection().getDevicePointer(), velm, force, cu.getPaddedNumAtoms(), invm, stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState + 16, keBins, N, F);
    if (big.ncomp || grid.NC) {   // (the components past a water or a star: their step, beside the units')
        const int pad = cu.getPaddedNumAtoms(); const bool dbl = cu.getUseDoublePrecision();
        void* posq = (void*)cu.getPosq().getDevicePointer(); float4* corr = dbl ? nullptr : (float4*)cu.getPosqCorrection().getDevicePointer();
        if (big.ncomp) {
            if (dbl) ommBigStep<double4><<<big.ncomp, OMM_BIGT, bigShared, st>>>(big, internal, (double4*)posq, nullptr, velm, force, pad, stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState + 16, keBins);
            else ommBigStep<float4><<<big.ncomp, OMM_BIGT, bigShared, st>>>(big, internal, (float4*)posq, corr, velm, force, pad, stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState + 16, keBins);
        }
        if (grid.NC) {
            const int cb = (grid.NC + 255) / 256, ab = (grid.NA + 255) / 256;
            auto solve = [&](int ph) {
                ommGridStart<<<cb, 256, 0, st>>>(grid, ph);
                for (int k = 0; k <= grid.P[ph]; k++) { ommGridRes<<<cb, 256, 0, st>>>(grid, ph, k); if (k < grid.P[ph]) ommGridPass<<<cb, 256, 0, st>>>(grid, ph, k); }
                ommGridTail<<<1, 1024, 0, st>>>(grid, ph);
            };
            if (phase != 2) {
                if (dbl) ommGridIn<double4><<<ab, 256, 0, st>>>(grid, internal, (double4*)posq, nullptr, velm, force, pad, mom, ctxStep, offset, cmf);
                else ommGridIn<float4><<<ab, 256, 0, st>>>(grid, internal, (float4*)posq, corr, velm, force, pad, mom, ctxStep, offset, cmf);
                solve(0);
                if (phase == 1) ommGridKE<<<ab, 256, 0, st>>>(grid, keBins);
            }
            if (phase != 1) {
                ommGridMid<<<ab, 256, 0, st>>>(grid, stepCount, offset, phase == 2 ? nhState + 16 : nullptr);
                solve(1);
                if (dbl) ommGridOut<double4><<<ab, 256, 0, st>>>(grid, internal, (double4*)posq, nullptr, velm, bins);
                else ommGridOut<float4><<<ab, 256, 0, st>>>(grid, internal, (float4*)posq, corr, velm, bins);
            }
        }
    }

        if (phase == 1) switch (nhK.len) {
#define OMM_CHAIN(L) case L: ommChain<L><<<1, OMM_PBINS, 0, st>>>(nhK, keBins, nhState, nhState + 16); break;
            OMM_CHAIN(1) OMM_CHAIN(2) OMM_CHAIN(3) OMM_CHAIN(4) OMM_CHAIN(5) OMM_CHAIN(6) OMM_CHAIN(7) OMM_CHAIN(8)
#undef OMM_CHAIN
        }
    }
    CK(cudaGetLastError());   // (a step kernel that could not be launched - its block past the device's registers - is an error here, not a run that integrates nothing)
    cu.getIntegrationUtilities().computeVirtualSites();   // (massless sites placed from their atoms' new positions)
    if (captured) {   // (the step's end, for the next step's forces to start from: OmmShared's evPrev - this kernel's
                      // event, made in its CUDA context and gone with it: the shared record outlives a context, and a
                      // later one at the same address found the old context's event there - a crash in a suite's 30th case)
        if (!evPrev) CK(cudaEventCreateWithFlags(&evPrev, cudaEventDisableTiming));
        shared->evPrev = evPrev; CK(cudaEventRecord(evPrev, st)); shared->prevSet = true;
    }
    if (N.out) shared->links[0]->posIn = true;
    if (!captured) shared->evalsSinceStep = 0;
}

void IntegrateOmmLangevinMiddleKernel::execute(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps) {
    try { executeIn(context, integ, steps); } catch (std::runtime_error& e) { throw OpenMMException(std::string("OmmLangevinMiddleIntegrator: ") + e.what()); }
}
void IntegrateOmmLangevinMiddleKernel::executeIn(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps) {
    ContextSelector selector(cu);
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    const double dt = integ.getStepSize();
    if (dt != ic.dt || shared->constsOf != this) {   // (setStepSize since the last call, or another of a CompoundIntegrator's wrote its own)
        if (nh && dt != ic.dt) { nhK.dt = (float)dt; dropGraphs(); }   // (the chain takes its step as a launch argument)
        ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-integ.getFriction() * dt);
        CK(cudaMemcpyToSymbolAsync(omm::IC, &ic, sizeof ic, 0, cudaMemcpyHostToDevice, st)); shared->constsOf = this;
        icBox[0] = Vec3();   // (the box written again below)
    }
    relabel(st);   // (positions set, or the atoms reordered, since the last call)
    gridSteps = steps;
    if (bigBuild) { std::vector<Vec3> p; context.getPositions(p); bigBuild(p); bigBuild = nullptr; }
    if (const double tol = integ.getConstraintTolerance(); (float)tol != ic.tol) {   // (setConstraintTolerance since the last call)
        ic.tol = big.tol = grid.tol = (float)tol; gridPairs(tol);
        CK(cudaMemcpyToSymbolAsync(omm::IC, &ic.tol, sizeof ic.tol, offsetof(omm::IntegratorConsts, tol), cudaMemcpyHostToDevice, st));
        if (big.ncomp || grid.NC) dropGraphs();   // (their kernels take it as a launch argument)
    }
    if (barostat && !baro) for (ForceImpl* fi : context.getForceImpls()) if (&fi->getOwner() == baroForce) baro = fi;
    if (barostat && !baro) throw OpenMMException("OmmLangevinMiddleIntegrator: the System's barostat has no ForceImpl in the context");
    if (barostat && graphable) {   // (setFrequency since the last call - 0 turns a barostat off: OpenMM's own reads it every step)
        const int fq = baroKind == 0 ? static_cast<const MonteCarloBarostat*>(baroForce)->getFrequency() : baroKind == 1 ? static_cast<const MonteCarloAnisotropicBarostat*>(baroForce)->getFrequency() :
                       baroKind == 2 ? static_cast<const MonteCarloMembraneBarostat*>(baroForce)->getFrequency() : static_cast<const MonteCarloFlexibleBarostat*>(baroForce)->getFrequency();
        if (fq != baroFreq) { dropGraphs(); baroFreq = fq; baroResync = true; }
    }
    if (barostat && spanMol < 0) {
        // the device's moves keep each molecule rigid and evaluate no bonded term again: every angle, torsion and
        // compound bond must then be inside one molecule (bonds and centroid bonds make OpenMM's molecules)
        const System& sys_ = context.getSystem(); const auto& mols = context.getMolecules(); std::vector<int> mo(n);
        for (size_t m = 0; m < mols.size(); m++) for (int a_ : mols[m]) mo[a_] = (int)m;
        spanMol = symSites ? 1 : 0;   // (a SymmetrySite is not its molecule's rigid part: a move's are OpenMM's)
        if (!shared->baroRigid) spanMol = 1;
        for (int i = 0; i < sys_.getNumForces(); i++) if (dynamic_cast<const RMSDForce*>(&sys_.getForce(i))) spanMol = 1;   // (an RMSDForce of the System's own: its energy changes with a move - as a CustomCVForce's variable it is taken at the trial)
        auto chk = [&](std::initializer_list<int> at) { for (int a_ : at) if (mo[a_] != mo[*at.begin()]) spanMol = 1; };
        for (int i = 0; i < sys_.getNumForces() && !spanMol; i++) {
            const Force& f = sys_.getForce(i); int p[8], q; double d[6]; std::vector<double> pv; std::vector<int> ps;
            if (auto* ha = dynamic_cast<const HarmonicAngleForce*>(&f)) for (int k = 0; k < ha->getNumAngles(); k++) { ha->getAngleParameters(k, p[0], p[1], p[2], d[0], d[1]); chk({p[0], p[1], p[2]}); }
            else if (auto* pt = dynamic_cast<const PeriodicTorsionForce*>(&f)) for (int k = 0; k < pt->getNumTorsions(); k++) { pt->getTorsionParameters(k, p[0], p[1], p[2], p[3], q, d[0], d[1]); chk({p[0], p[1], p[2], p[3]}); }
            else if (auto* rb = dynamic_cast<const RBTorsionForce*>(&f)) for (int k = 0; k < rb->getNumTorsions(); k++) { rb->getTorsionParameters(k, p[0], p[1], p[2], p[3], d[0], d[1], d[2], d[3], d[4], d[5]); chk({p[0], p[1], p[2], p[3]}); }
            else if (auto* cm = dynamic_cast<const CMAPTorsionForce*>(&f)) for (int k = 0; k < cm->getNumTorsions(); k++) { cm->getTorsionParameters(k, q, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]); chk({p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]}); }
            else if (auto* ca = dynamic_cast<const CustomAngleForce*>(&f)) for (int k = 0; k < ca->getNumAngles(); k++) { ca->getAngleParameters(k, p[0], p[1], p[2], pv); chk({p[0], p[1], p[2]}); }
            else if (auto* ct = dynamic_cast<const CustomTorsionForce*>(&f)) for (int k = 0; k < ct->getNumTorsions(); k++) { ct->getTorsionParameters(k, p[0], p[1], p[2], p[3], pv); chk({p[0], p[1], p[2], p[3]}); }
            else if (auto* cc = dynamic_cast<const CustomCompoundBondForce*>(&f)) for (int k = 0; k < cc->getNumBonds(); k++) { cc->getBondParameters(k, ps, pv); for (int a_ : ps) if (mo[a_] != mo[ps[0]]) spanMol = 1; }
        }
    }
    // what a user changed since the last call (OpenMM tells the integrator: stateChanged): new positions - the first steps
    // taken directly, so the force sees them (and rebuilds its list); new parameters, which OpenMM's kernels take as
    // arguments - captured again; a new box - the first steps taken directly too, so omm's force takes it (captured
    // again where a periodic force takes the box as an argument)
    Vec3 bx[3]; context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
    if (bx[0] != seenBox[0] || bx[1] != seenBox[1] || bx[2] != seenBox[2]) { warm = 0; if (!boxInGraphs || (periodicExt && !nativeOn())) dropGraphs(); }
    if (integ.positionsChanged) warm = 0;
    if (integ.getIntegrationForceGroups() != intGroups) {   // (the graphs hold the old groups' forces, and omm-md's loop was built for them)
        intGroups = integ.getIntegrationForceGroups(); dropGraphs(); warm = 0; nat.used = false;
        if (nat.why.empty()) nat.why = "the integration's force groups changed since the Context was made or reinitialized";
    }
    if (integ.parametersChanged) { dropGraphs(); warm = 0; }   // (direct steps first: a force takes new values on a step it is called on)
    // (a force's updateParametersInContext, or a parameter: omm-md's loop's bonded terms read again before its next graph)
    if (integ.systemChanged || integ.parametersChanged) nat.dirty = true;   // (the graphs dropped by the build, where its arrays changed)
    integ.positionsChanged = integ.parametersChanged = integ.systemChanged = false;
    tuneOn = integ.tuneList; if (tune.state == 1) tune.phase = 1;   // (a timing does not span two calls: the host's time between them)
    // (the noise's counter is the context's step count too: a checkpoint restores that, so a run loaded from one replays
    // the same noise - a counter of the integrator's own, from 0, drew a different stream: 0.11 nm apart in 200 steps)
    // (but never behind what it has drawn: setState and setStepCount take the step count back too. Ahead of the count by
    // whole periods of the CMMotionRemover, whose phase it is in omm-md's loop)
    long long noise = context.getStepCount();
    if (integ.noiseUsed > noise) { const int period = std::max(1, cmFreq); noise += (integ.noiseUsed - noise + period - 1) / period * period; }
    integ.noiseUsed = noise + steps;
    { const long long t = context.getStepCount(); CK(cudaMemcpyAsync(ctxStep, &t, 8, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(stepCount, &noise, 8, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); }
    while (steps > 0) {
        const void* pos = (const void*)cu.getPosq().getDevicePointer(); const void* frc = (const void*)cu.getLongForceBuffer().getDevicePointer();
        if (pos != gPos || frc != gForce) { dropGraphs(); gPos = pos; gForce = frc; }
        context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
        if (bx[0] != icBox[0] || bx[1] != icBox[1] || bx[2] != icBox[2]) setBoxConstants(bx, st);
        // the run's next graph: K steps, or with a barostat the steps up to its next move (0: this step moves it)
        int len = K;
        const bool dev = baroOn();
        // (a call's last steps: a graph of their length, not one at a time - however few when the device's barostat's
        // move is due, which a step taken directly leaves to the next graph: a run stepped a step a call would never move its box)
        if (steps < len && (steps >= 4 || (dev && sinceMove % baroFreq == baroFreq - 1))) len = steps;
        if (barostat && !dev && !baroResync && integ.deviceBarostat && !baroSaid && warm >= 2) { baroSaid = true; fprintf(stderr, "OmmLangevinMiddleIntegrator: the barostat's moves are OpenMM's own, on steps taken directly (on the device: one of OpenMM's four Monte Carlo barostats - moving molecules rigidly - one omm force whole in the integration's groups, a CustomExternalForce only in omm-md's loop, every angle, torsion and compound bond inside one molecule, a box with room for the list's skins)\n"); }
        if (dev && !baroS) baroSetup(context);
        if (baro && baroFreq > 0 && !dev) len = baroResync ? 0 : std::min<long long>(len, (baroFreq - (baroCalls + 1) % baroFreq) % baroFreq);
        // (the device's moves: offset s of a graph moves when it is the baroFreq-th step since the last move)
        const int phase = dev ? sinceMove % baroFreq : 0; const bool moves = dev && phase + len >= baroFreq;
        for (OmmLink* l : shared->links) if (l->wantsDirect && l->wantsDirect()) warm = 0;   // (a force to be called: OmmForce.cu)
        if (shared->generation != seenGeneration) { dropGraphs(); seenGeneration = shared->generation; }   // (a force joined, left or was built again)
        // (an omm force's parameters changed: omm-md's loop's terms and charges are its own copies - steps taken directly first, the force's charges in with them, and the terms read again)
        if (shared->paramGeneration != seenParam) { seenParam = shared->paramGeneration; if (nat.why.empty()) { nat.dirty = true; if (nat.used) { dropGraphs(); warm = 0; } } }
        // (a periodic CustomExternalForce beside a barostat outside omm-md's loop: OpenMM's kernel takes the box as a launch argument, a graph's frozen)
        const bool hostBox = ((barostat && periodicExt) || needLoop) && warm >= 2 && !nativeOn();
        if (hostBox && !hostBoxSaid && !(baroResync && baroFreq > 0)) { hostBoxSaid = true; std::string why; nativeOn(&why); fprintf(stderr, "OmmLangevinMiddleIntegrator: %s, outside omm-md's loop (%s): stepping one at a time\n", needLoop ? "a CustomCentroidBondForce, RMSDForce, CustomCVForce or CustomNonbondedForce" : "a periodic CustomExternalForce beside the barostat", why.c_str()); }
        if (graphable && !hostBox && warm >= 2 && len > 0 && steps >= len) {
            const bool native = nativeOn();   // (omm-md's loop: a graph of it re-sorts at its start)
            bool sortFirst = native; for (OmmLink* l : shared->links) sortFirst |= *l->sinceSort + len / 2 >= OMM_RESORT;
            const long long key = 2LL * len + sortFirst + (dev ? (long long)(phase + 1) << 32 : 0) + (native ? 1LL << 62 : 0);
            if (native) {
                if (nat.dirty && nativeBuild(context, gs)) dropGraphs();
                if (!nat.live) nativeIn(gs);
                if (!nat.checked) { nativeSpan(gs); CK(cudaStreamSynchronize(gs)); nativeSpanRead(); nat.checked = true; if (nat.off) { nat.live = false; continue; } }   // (the positions as they came: nothing to write back)
            } else nativeOut(gs);
            if (moves) baroUpload(context, st);
            std::vector<int> since; for (OmmLink* l : shared->links) since.push_back(*l->sinceSort);
            cudaGraphExec_t& graph = graphs[key]; const bool capturedNow = !graph;
            if (!graph) {
                for (OmmLink* l : shared->links) *l->sinceSort = sortFirst ? OMM_RESORT - 1 : -1000000;   // (the count as the capture reads it: a re-sort at the first step, or none)
                // len steps, OpenMM's force evaluation with them, captured from OpenMM's stream; a force that synchronises or
                // reads back on the host breaks the capture, and the steps are then taken one at a time from here on
                cudaGraph_t g = nullptr; bool ok = true;
                // (OpenMM works on the legacy default stream, which cannot be captured: its current queue is pointed at
                // our stream - blocking, so ordered with the default stream's work - for the capture, and the graph runs there)
                cu.setCurrentQueue(gq);
                CK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeRelaxed));
                shared->dynamicsOnly = true; shared->prevSet = false;   // (omm's forces leave out what the constraints take: OmmForce.cu)
                try {
                    if (native) nativeCapture(len, gs, dev, phase);
                    else {
                    for (int s = 0; s < len; s++) {
                        const bool mv = dev && (phase + s) % baroFreq == baroFreq - 1;
                        // (the step after a move: the list, the old box's, rebuilt if the move was accepted)
                        if (dev && s > 0 && (phase + s - 1) % baroFreq == baroFreq - 1) shared->links[0]->relistIf = &baroS->accept;
                        const int next = s + 1 < len ? (dev && (phase + s + 1) % baroFreq == baroFreq - 1 ? 2 : 1) : 0;
                        try { oneStep(context, integ, gs, s, true, mv, next); } catch (...) { if (dev) shared->links[0]->relistIf = nullptr; throw; }
                        if (dev) shared->links[0]->relistIf = nullptr;
                    }
                    ommAdvance<<<1, 1, 0, gs>>>(stepCount, ctxStep, len);
                    }
                } catch (std::exception& ex) { ok = false; fprintf(stderr, "OmmLangevinMiddleIntegrator: capturing a step: %s\n", ex.what()); }
                shared->dynamicsOnly = false; shared->prevSet = false; for (OmmLink* l : shared->links) { l->pending = false; l->posIn = false; }
                const cudaError_t e = cudaStreamEndCapture(gs, &g);
                cu.restoreDefaultQueue();
                // (omm-md's loop below NATIVE_PRIORITY_MIN atoms without the streams' priorities, as md.cu's graph: with them the
                // mesh runs beside the pairs and both slow - ApoA1 566 against 580; from there with them - Cellulose 148.6 against 145.5)
                if (!ok || e != cudaSuccess || cudaGraphInstantiate(&graph, g, native && n < NATIVE_PRIORITY_MIN ? 0 : cudaGraphInstantiateFlagUseNodePriority) != cudaSuccess) {
                    cudaGetLastError(); if (g) cudaGraphDestroy(g); graphs.erase(key); dropGraphs(); graphable = false;
                    for (size_t i = 0; i < since.size(); i++) *shared->links[i]->sinceSort = since[i];
                    fprintf(stderr, "OmmLangevinMiddleIntegrator: a force cannot be captured into a graph; stepping one at a time\n");
                    continue;
                }
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(graph, gs)); nat.used = native;
            const bool tuning = tuneOn && tune.state < 2 && len == K && !baro && shared->links.size() == 1 && shared->links[0]->tunable && shared->links[0]->tunable();
            for (size_t i = 0; i < since.size(); i++) *shared->links[i]->sinceSort = sortFirst ? (len - 1) % OMM_RESORT : since[i] + len;
            if (moves) {
                // (a move the graph's last step: the list is rebuilt after an accepted one by the step that follows, which
                // may be any - a re-sort there, whichever way the move went)
                if ((phase + len) % baroFreq == 0) *shared->links[0]->sinceSort = OMM_RESORT;
                baroStale = true;
            }
            if (dev) sinceMove = (phase + len) % baroFreq;
            // (the barostat's calls for these steps: each only counts - the next that moves is this run's next step)
            if (baro && !dev) {
                bool invalid = false; shared->baroMoved = false;
                for (int s = 0; s < len; s++) baro->updateContextState(context, invalid); baroCalls += len;
                if (shared->baroMoved) throw OpenMMException("OmmLangevinMiddleIntegrator: the barostat moved the box on a call that only counts (its frequency is not what its Force says)");
            }
            // (the force's flags - a list or spread tile past its room - every few graphs: a synchronisation, ~0.1% of the run)
            if (!shared->links.empty() && ++launches % 4 == 0) {
                CK(cudaStreamSynchronize(gs));
                for (OmmLink* l : shared->links) { l->nb->checkFlags("OmmLangevinMiddleIntegrator"); if (l->nb->listsStale) { shared->generation++; warm = 0; } }   // (a list grown: steps taken directly, the force rebuilding it, graphs captured again)
            }
            // the box the moves left, for the host's mirrors - every few graphs (a synchronisation; until then the
            // device's box is ahead of the host's, which nothing between graphs reads: OpenMM reorders its atoms, by the
            // host's box, only with a cutoff of its own utilities - then every graph), before a step taken directly
            // and at the call's end
            if (baroStale && ((cu.getNonbondedUtilities().getUseCutoff() && !native) || launches % 4 == 0 || warm < 2)) baroCatchUp(context, st);
            context.setTime(context.getTime() + len * dt); context.setStepCount(context.getStepCount() + len); steps -= len;
            // (OpenMM's arrays are not the loop's: its atoms are reordered - and its molecules wrapped - on the steps taken directly)
            if (!native) { cu.reorderAtoms(); if (cu.getAtomsWereReordered()) { relabel(st); warm = 0; } }
            for (OmmLink* l : shared->links) *l->seenReorder = cu.getStepsSinceReorder() - 1;   // (as the run's last step would have left it: OmmForce.cu)
            if (tuning) {
                if (tune.state == 0) {
                    int c; shared->links[0]->getList(tune.base[0], tune.base[1], c); tune.base[2] = c;
                    tune.state = 1; tune.bestC = tune.base; tuneRing(tune.base, true); tuneApply(tune.cand[0]);
                } else tuneAfterGraph(capturedNow, len);
            }
            continue;
        } else {
            baroCatchUp(context, st); nativeOut(gs);
            // (a move due in a call that ends before any graph - a parameter or positions set every step or two: OpenMM's barostat makes it)
            if (dev && sinceMove == baroFreq - 1 && warm + steps <= 2) { bool invalid = false; for (int s = 0; s < baroFreq; s++) baro->updateContextState(context, invalid); sinceMove = -1; }
            oneStep(context, integ, st, 0, false); ommAdvance<<<1, 1, 0, st>>>(stepCount, ctxStep, 1);
            if (devBaroOk && sinceMove < baroFreq - 1) sinceMove++;   // (counted from the first step, before the force's engine is there to say it can take the moves)
            if (baroResync && shared->baroMoved) { baroResync = false; baroCalls = sinceMove = 0; }
            context.setTime(context.getTime() + dt); context.setStepCount(context.getStepCount() + 1); steps--; warm++;
            context.getPeriodicBoxVectors(seenBox[0], seenBox[1], seenBox[2]);   // (the box omm's force took on this step)
        }
        cu.reorderAtoms(); if (cu.getAtomsWereReordered()) relabel(st);
        if (cu.getAtomsWereReordered()) warm = 0;   // (a step taken directly next, so the force sees the reordering)
    }
    baroCatchUp(context, st);
    if (nat.live) { nativeOut(gs); CK(cudaStreamSynchronize(gs)); nativeSpanRead(); }
    if (big.ncomp || grid.NC) { CK(cudaStreamSynchronize(st)); CK(cudaStreamSynchronize(gs)); checkBig(); }
    if (grid.NC) {   // (a solve's pairs: two more where the tail ran in over a tenth of this call's steps)
        int tl[2]; CK(cudaMemcpy(tl, grid.tail, 8, cudaMemcpyDeviceToHost)); bool more = false;
        for (int ph = 0; ph < 2; ph++) { if (gridSteps >= 50 && (tl[ph] - gridTail[ph]) * 10 > gridSteps && grid.P[ph] < OMM_GRIDW - 3) { grid.P[ph] += 2; more = true; } gridTail[ph] = tl[ph]; }
        if (more) dropGraphs();
    }
    if (launches) { CK(cudaStreamSynchronize(gs)); for (OmmLink* l : shared->links) l->nb->checkFlags("OmmLangevinMiddleIntegrator"); }
}

double IntegrateOmmLangevinMiddleKernel::kineticEnergy() {
    cu.pushAsCurrent();
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    CK(cudaMemsetAsync(ke, 0, 8, st));
    ommKinetic<<<(n + 255) / 256, 256, 0, st>>>(n, (const double4*)cu.getVelm().getDevicePointer(), ke);
    double e; CK(cudaMemcpyAsync(&e, ke, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    cu.popAsCurrent();
    return e;
}

// ---- the integrator
OmmLangevinMiddleIntegrator::OmmLangevinMiddleIntegrator(double T, double gamma, double dt, int k, bool tune) : temperature(T), friction(gamma), graphSteps(k), tuneList(tune) {
    setStepSize(dt); setConstraintTolerance(1e-5);
}
void OmmLangevinMiddleIntegrator::initialize(ContextImpl& c) {
    context = &c; owner = &c.getOwner(); noiseUsed = 0;
    std::string why;
    if (c.getPlatform().getName() != "CUDA") why = "the " + c.getPlatform().getName() + " platform (omm's step kernel is CUDA's)";
    else try {
        kernel = c.getPlatform().createKernel(IntegrateOmmLangevinMiddleKernel::Name(), c);
        kernel.getAs<IntegrateOmmLangevinMiddleKernel>().initialize(c.getSystem(), *this);
    } catch (OmmNotNative& e) { why = e.what(); kernel = Kernel(); }
    if (why.empty()) return;
    if (nhChain > 0) throw OpenMMException("omm's NoseHooverIntegrator: " + why + " - openmm.NoseHooverIntegrator steps such a context");
    // OpenMM's LangevinMiddleIntegrator, the same scheme and settings, stepping this context in its stead (step below:
    // OpenMM's own step loop), omm's forces evaluated as under any of OpenMM's integrators
    fprintf(stderr, "OmmLangevinMiddleIntegrator: %s: OpenMM's LangevinMiddleIntegrator kernel steps this context\n", why.c_str());
    openmmInteg = std::make_unique<LangevinMiddleIntegrator>(temperature, friction, getStepSize());
    openmmInteg->setConstraintTolerance(getConstraintTolerance()); openmmInteg->setRandomNumberSeed(seed);
    openmmInteg->setIntegrationForceGroups(getIntegrationForceGroups());
    kernel = c.getPlatform().createKernel(IntegrateLangevinMiddleStepKernel::Name(), c);
    kernel.getAs<IntegrateLangevinMiddleStepKernel>().initialize(c.getSystem(), *openmmInteg);
}
void OmmLangevinMiddleIntegrator::cleanup() { kernel = Kernel(); openmmInteg.reset(); }
// (OpenMM's step kernel's name: every platform has it, so a context on any platform is made - CUDA's then gets omm's
// own, initialize)
std::vector<std::string> OmmLangevinMiddleIntegrator::getKernelNames() { return {IntegrateLangevinMiddleStepKernel::Name()}; }
void OmmLangevinMiddleIntegrator::step(int steps) {
    if (context == nullptr) throw OpenMMException("OmmLangevinMiddleIntegrator: not bound to a context");
    if (openmmInteg) {   // (OpenMM's LangevinMiddleIntegrator::step; its settings followed should they change)
        openmmInteg->setTemperature(temperature); openmmInteg->setFriction(friction); openmmInteg->setStepSize(getStepSize());
        openmmInteg->setConstraintTolerance(getConstraintTolerance()); openmmInteg->setIntegrationForceGroups(getIntegrationForceGroups());
        for (int i = 0; i < steps; i++) {
            context->updateContextState();
            context->calcForcesAndEnergy(true, false, getIntegrationForceGroups());
            kernel.getAs<IntegrateLangevinMiddleStepKernel>().execute(*context, *openmmInteg);
        }
        return;
    }
    kernel.getAs<IntegrateOmmLangevinMiddleKernel>().execute(*context, *this, steps);
}
bool OmmLangevinMiddleIntegrator::listTuned() {
    if (context == nullptr) throw OpenMMException("OmmLangevinMiddleIntegrator: not bound to a context");
    return openmmInteg || !kernel.getAs<IntegrateOmmLangevinMiddleKernel>().tunePending();
}
void OmmLangevinMiddleIntegrator::retuneList() {
    if (context == nullptr) throw OpenMMException("OmmLangevinMiddleIntegrator: not bound to a context");
    if (!openmmInteg) kernel.getAs<IntegrateOmmLangevinMiddleKernel>().retune();
}
bool OmmLangevinMiddleIntegrator::nativeState(std::string& why) {
    if (context == nullptr) { why = "not bound to a context"; return false; }
    if (openmmInteg) { why = "OpenMM's LangevinMiddleIntegrator kernel steps this context"; return false; }
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().nativeInfo(why);
}
bool OmmLangevinMiddleIntegrator::barostatState(double* out) {
    if (openmmInteg || context == nullptr) return false;
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().baroState(out);
}
double OmmLangevinMiddleIntegrator::computeKineticEnergy() {
    if (openmmInteg) return kernel.getAs<IntegrateLangevinMiddleStepKernel>().computeKineticEnergy(*context, *openmmInteg);
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().kineticEnergy();
}

class OmmLangevinMiddleIntegratorProxy : public SerializationProxy {
public:
    OmmLangevinMiddleIntegratorProxy() : SerializationProxy("OmmLangevinMiddleIntegrator") {}
    void serialize(const void* object, SerializationNode& node) const override {
        const OmmLangevinMiddleIntegrator& i = *static_cast<const OmmLangevinMiddleIntegrator*>(object);
        node.setIntProperty("version", 1).setDoubleProperty("stepSize", i.getStepSize()).setDoubleProperty("constraintTolerance", i.getConstraintTolerance())
            .setDoubleProperty("temperature", i.temperature).setDoubleProperty("friction", i.friction).setIntProperty("randomSeed", i.seed)
            .setIntProperty("graphSteps", i.graphSteps).setIntProperty("tuneList", i.tuneList).setIntProperty("constraintKernel", i.constraintKernel).setIntProperty("deviceBarostat", i.deviceBarostat).setIntProperty("nativeLoop", i.nativeLoop).setIntProperty("nhChain", i.nhChain).setIntProperty("nhMTS", i.nhMTS).setIntProperty("nhYS", i.nhYS).setDoubleProperty("nhFrequency", i.nhFrequency).setIntProperty("integrationForceGroups", i.getIntegrationForceGroups());
    }
    void* deserialize(const SerializationNode& node) const override {
        auto* i = new OmmLangevinMiddleIntegrator(node.getDoubleProperty("temperature"), node.getDoubleProperty("friction"),
                                                  node.getDoubleProperty("stepSize"), node.getIntProperty("graphSteps", 50), node.getIntProperty("tuneList", 1) != 0);
        i->setConstraintTolerance(node.getDoubleProperty("constraintTolerance", 1e-5)); i->seed = node.getIntProperty("randomSeed", 0);
        i->constraintKernel = node.getIntProperty("constraintKernel", 0); i->deviceBarostat = node.getIntProperty("deviceBarostat", 1) != 0; i->nativeLoop = node.getIntProperty("nativeLoop", 1) != 0; i->nhChain = node.getIntProperty("nhChain", 0); i->nhMTS = node.getIntProperty("nhMTS", 3); i->nhYS = node.getIntProperty("nhYS", 7); i->nhFrequency = node.getDoubleProperty("nhFrequency", 1.0);
        i->setIntegrationForceGroups(node.getIntProperty("integrationForceGroups", -1));
        return i;
    }
};

KernelImpl* createIntegrator(std::string name, const Platform& platform, CudaContext& cu) { return new IntegrateOmmLangevinMiddleKernel(name, platform, cu); }

}  // namespace OmmPlugin
