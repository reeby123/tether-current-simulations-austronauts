# tether-current-simulations-austronauts
Derives the tether current predicted to be generated across an electrodynamic tether in LEO using OML theories for the AUStronauts mission Must be integrated into an environment with WMM and PyIRI models available in Linux.

## Key Files
TetherSimMain.py --> Main run file input tether properties and satellite properties, determines orbital deflection, current profiles of tether etc. 

Physics/tether_current_determination.py --> current models for EDT, to be iterated on as progress appears

Simulated_Current_Telemetry --> Used to develop predicted current profiles along tethers length. Input to plot_tether_current_profiles.m

Other telemetry data




