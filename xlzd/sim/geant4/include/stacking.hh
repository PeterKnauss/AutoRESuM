#ifndef STACKING_HH
#define STACKING_HH

#include "G4UserStackingAction.hh"
#include "G4ClassificationOfNewTrack.hh"

// Ion mode only: counts the decay gammas and kills every other decay product except excited daughter nuclei.
class MyStackingAction : public G4UserStackingAction
{
public:
    MyStackingAction();
    ~MyStackingAction();
    virtual G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track*);
};

#endif
