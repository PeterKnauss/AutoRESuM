#ifndef EVENT_HH
#define EVENT_HH

#include "G4UserEventAction.hh"
#include "G4AnalysisManager.hh"
#include "G4Event.hh"

// Writes one row per event (even with no LXe deposit) and, in ion mode, the decay gammas.
class MyEventAction : public G4UserEventAction
{
public:
    MyEventAction();
    ~MyEventAction();
    virtual void EndOfEventAction(const G4Event*);
};

#endif
