// omm's LangevinMiddle integrator for OpenMM: the same scheme as OpenMM's LangevinMiddleIntegrator (BAOAB-like, the
// thermostat in the middle, half-step velocities), its update fused into one kernel a constraint cluster (waters by
// SETTLE, X-H stars by SHAKE: the shapes HBonds gives), and whole runs of steps - OpenMM's force evaluation with them -
// replayed as one CUDA graph when every force in the system can be captured (a MonteCarloBarostat's moves made on the
// device inside the graphs, OmmBarostat.cuh, or - OpenMM's own - each on a step taken directly between graphs).
// Where the System is what omm-md runs, the graphs are omm-md's own loop (nativeLoop): its state, its bonded terms, its
// step kernel - OpenMM's arrays read at a call's start and written at its end.
#pragma once
#include "openmm/Integrator.h"
#include "openmm/Kernel.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/OpenMMException.h"
#include <iostream>
#include <memory>
#include <string>

namespace OmmPlugin {
// what omm's own step kernel does not take - single precision, a context over several GPUs, a platform other than CUDA: such a system is stepped by OpenMM's own
// LangevinMiddleIntegrator kernel, the same scheme, and the reason said once (initialize)
struct OmmNotNative : OpenMM::OpenMMException { using OpenMM::OpenMMException::OpenMMException; };

class OmmLangevinMiddleIntegrator : public OpenMM::Integrator {
public:
    OmmLangevinMiddleIntegrator(double temperature, double friction, double stepSize, int graphSteps = 50, bool tuneList = true);
    double getTemperature() const { return temperature; }
    double getFriction() const { return friction; }
    int getRandomNumberSeed() const { return seed; }
    void setRandomNumberSeed(int s) { seed = s; }
    int getGraphSteps() const { return graphSteps; }
    void step(int steps) override;
    bool barostatState(double* out);   // (the device barostat's counts, largest change and last move: OmmIntegrator.cuh's baroState; false: no moves on the device)
    double getVelocityTimeOffset() const override { return getStepSize() / 2; }
    double temperature, friction; int seed = 0, graphSteps = 50;
    bool tuneList = true;   // the force's list settings chosen by timing the run's first graphs (when they were left out)
    // omm-md's own loop inside the graphs - its state (positions and velocities in double, system order), its bonded
    // terms beside the exceptions, its step kernel; OpenMM's arrays read at a call's start and written at its end - where
    // the System is what omm-md runs: one omm force, HarmonicBond/HarmonicAngle/PeriodicTorsion/RBTorsion/CMAPTorsion
    // forces, a CMMotionRemover of frequency 1 or none, waters and X-H stars, no barostat or one whose moves are on the
    // device, mixed precision. false: the step on OpenMM's arrays
    bool nativeLoop = true;
    bool nativeState(std::string& why);
    bool listTuned();    // (false while the list's settings are still being timed)
    void retuneList();   // (the list's settings timed again in the next graphs: tuneList, after an equilibration)   // (true: the graphs run that loop; false: why not)
    bool deviceBarostat = true;   // a MonteCarloBarostat's moves made on the device inside the graphs (OmmBarostat.cuh) where they can be; false: OpenMM's barostat's own, on steps taken directly
    int constraintKernel = 0;   // constraint components past a water or a star: 0 a block each where it fits one's shared memory and kernels over the grid where not, 1 blocks, 2 the grid
    // nhChain > 0: OpenMM's NoseHooverIntegrator's scheme in place of the Langevin thermostat - the same leapfrog-middle
    // step with the chain's velocity scaling where the friction and noise are (temperature: the bath's; friction unused)
    int nhChain = 0, nhMTS = 3, nhYS = 7; double nhFrequency = 1.0;
    mutable long long noiseUsed = 0;   // (how far the noise's counter has run: only a checkpoint or a new context takes it back)
    // what changed in the context since the last step() (set by OpenMM through stateChanged, read by the kernel)
    mutable bool positionsChanged = false, parametersChanged = false, systemChanged = false;   // (systemChanged: a force's updateParametersInContext)
    void stateChanged(OpenMM::State::DataType changed) override {
        if (changed == OpenMM::State::Positions) positionsChanged = true;
        if (changed == OpenMM::State::Parameters || changed == OpenMM::State::ParameterDerivatives) parametersChanged = true;
        if (changed == OpenMM::State::Energy) systemChanged = true;
    }
protected:
    void initialize(OpenMM::ContextImpl& context) override;
    void cleanup() override;
    std::vector<std::string> getKernelNames() override;
    double computeKineticEnergy() override;
    bool kineticEnergyRequiresForce() const override { return false; }
    void createCheckpoint(std::ostream& s) const override { s.write((const char*)&noiseUsed, sizeof noiseUsed); }
    void loadCheckpoint(std::istream& s) override { noiseUsed = 0; s.read((char*)&noiseUsed, sizeof noiseUsed); }
private:
    OpenMM::Kernel kernel;
    std::unique_ptr<OpenMM::LangevinMiddleIntegrator> openmmInteg;   // (set: OpenMM's kernel steps this context)
};

}  // namespace OmmPlugin
