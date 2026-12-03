#include "physics.hh"

MyPhysicsList::MyPhysicsList()
{
    // EM physics; option4 is the most precise at low energy
    RegisterPhysics(new G4EmStandardPhysics_option4());
    RegisterPhysics(new G4DecayPhysics());

    // Radioactive decay for ion mode (needs the G4RADIOACTIVEDATA, G4LEVELGAMMADATA and G4ENSDFSTATEDATA datasets)
    RegisterPhysics(new G4RadioactiveDecayPhysics());
}

MyPhysicsList::~MyPhysicsList()
{}
