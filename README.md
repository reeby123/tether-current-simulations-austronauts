# tether-current-simulations-austronauts
An Electrodynamic Tether is the primary payload featured on the UNSW AUStronauts EORA-1 Satellite. It is aimed to be deployed from the satellite to feature as a capability to measure local space weather parameters, where it is also to feature a capability to operate as a  typical passive deorbiting/active station keeping device [1]. 



aimed to be deployed from the satellite to feature as a capability to measure local space weather para 


Derives the tether current predicted to be generated across an electrodynamic tether in LEO using OML theories for the AUStronauts mission Must be integrated into an environment with WMM and PyIRI models available in Linux.

## Key Files
TetherSimMain.py --> Main run file input tether properties and satellite properties, determines orbital deflection, current profiles of tether etc. 

Physics/tether_current_determination.py --> current models for EDT, to be iterated on as progress appears

Simulated_Current_Telemetry --> Used to develop predicted current profiles along tethers length. Input to plot_tether_current_profiles.m

Other telemetry data




# References
[1] R. N. DeWitt, D. Duston, and A. K. Hyder, Eds., The Behavior of Systems in the Space Environment. Dordrecht, Netherlands: Kluwer Academic Publishers, 1993. doi: 10.1007/978-94-011-2048-7.
