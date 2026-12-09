// omm as an OpenMM force: OmmNonbondedForce stands in for a NonbondedForce (PME, rectangular box) on the CUDA platform,
// computing the same physics with omm's ESP electrostatics and pair list (omm/src). Made from a NonbondedForce - in Python
// with omm_openmm.NonbondedForce(force), which goes through OpenMM's XmlSerializer and needs no wrapper build.
#pragma once
#include "openmm/Force.h"
#include "openmm/NonbondedForce.h"
#include <vector>

namespace OmmPlugin {

class OmmNonbondedForce : public OpenMM::Force {
public:
    OmmNonbondedForce() {}
    explicit OmmNonbondedForce(const OpenMM::NonbondedForce& src);
    OpenMM::NonbondedForce toNonbondedForce() const;     // the same parameters as a NonbondedForce (serialization)
    bool usesPeriodicBoundaryConditions() const override { return method != OpenMM::NonbondedForce::NoCutoff && method != OpenMM::NonbondedForce::CutoffNonPeriodic; }
    bool ewaldLike() const { return method == OpenMM::NonbondedForce::PME || method == OpenMM::NonbondedForce::Ewald || method == OpenMM::NonbondedForce::LJPME; }
    // the list's skins (nm; heavy atoms, hydrogens) and the overflow cap (atoms a step past their half skin computed
    // directly before the list is rebuilt); negative: chosen from the system's size
    double skin = -1, skinH = -1; int overflowCap = -1;
    int meshP = -1; double splitC = -1, windowC1 = -1;   // (omm's mesh by hand: window points, split shape, window shape; negative: chosen)
    // the parameters (as NonbondedForce holds them)
    double cutoff = 1.0, ewaldTolerance = 5e-4; bool dispersionCorrection = true; int method = OpenMM::NonbondedForce::PME;
    bool useSwitching = false; double switchingDistance = -1;   // (OpenMM's LJ switching function)
    // OpenMM's reciprocal-space force group (negative: the force's own) and setIncludeDirectSpace. omm's direct and mesh
    // parts are its own split (the ESP's), not OpenMM's erfc one: each group's share differs from OpenMM's, their sum
    // does not. The self and background energies go with the mesh, the dispersion correction with the direct space, as
    // OpenMM puts them
    int reciprocalGroup = -1; bool includeDirectSpace = true;
    double rfDielectric = 78.3; bool exceptionsPBC = false;   // (OpenMM's reaction field dielectric; setExceptionsUsePeriodicBoundaryConditions)
    double ljAlpha = 0; int ljGrid[3] = {0, 0, 0};             // (setLJPMEParameters: 0, chosen - omm takes the alpha, its own mesh)
    double pmeAlpha = 0; int pmeGrid[3] = {0, 0, 0};           // (setPMEParameters: 0, chosen - omm takes the accuracy they imply)
    // OpenMM's global parameters and parameter offsets (a particle's or exception's parameters plus value times scale)
    struct Offset { int param, index; double q, sig, eps; };
    std::vector<std::string> globalNames; std::vector<double> globalDefaults;
    std::vector<Offset> particleOffsets, exceptionOffsets;
    // the parameters changed in this force (q, sig, eps, the exceptions' - the same atoms and exception pairs) into a
    // context it is in, as NonbondedForce::updateParametersInContext
    void updateParametersInContext(OpenMM::Context& context);
    // the same from the NonbondedForce this one stands in for, changed (Python: omm_openmm.updateParametersInContext)
    static void updateFromNonbondedForce(const OpenMM::NonbondedForce& changed, OpenMM::Context& context, int source = 0);
    int source = 0;   // (omm_openmm's number for that NonbondedForce - not its address, which a later force may be given; 0: none)
private:
    void updateContextsForce(OpenMM::Context& context) const;   // (this force's values into the context's omm force)
public:
    std::vector<double> q, sig, eps;
    std::vector<int> ei, ej; std::vector<double> eqq, esig, eeps;
protected:
    OpenMM::ForceImpl* createImpl() const override;
};

}  // namespace OmmPlugin
