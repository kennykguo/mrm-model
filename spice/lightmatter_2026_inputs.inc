* lightmatter_2026_inputs.inc - nominal drive of the bank, at the Python model's warm-start lock point
* written by spice/generate.py
* every input is its nominal value plus an offset node d_<name>.
* an offset node rests at zero - connect a source to it in a testbench to move that input.
*   d_code0..7 (codes)   d_vbias (V, all rings)   d_swing (V)   d_rho   d_traffic
*   d_lam_pm (pm, all lines)   d_pin_db (dB, all lines)   d_t_base (K)   d_p_aggr* (W)

* heater codes that hold every ring at its lock point
Bcode0 code0 0 V=34796+V(d_code0) tripdv=1e9 tripdt=1p
Bcode1 code1 0 V=34403+V(d_code1) tripdv=1e9 tripdt=1p
Bcode2 code2 0 V=34398+V(d_code2) tripdv=1e9 tripdt=1p
Bcode3 code3 0 V=34401+V(d_code3) tripdv=1e9 tripdt=1p
Bcode4 code4 0 V=34404+V(d_code4) tripdv=1e9 tripdt=1p
Bcode5 code5 0 V=34407+V(d_code5) tripdv=1e9 tripdt=1p
Bcode6 code6 0 V=34416+V(d_code6) tripdv=1e9 tripdt=1p
Bcode7 code7 0 V=34815+V(d_code7) tripdv=1e9 tripdt=1p
* junction bias and data
Bvbias0 vbias0 0 V=1.04969474969475+V(d_vbias)
Bvbias1 vbias1 0 V=1.04969474969475+V(d_vbias)
Bvbias2 vbias2 0 V=1.04969474969475+V(d_vbias)
Bvbias3 vbias3 0 V=1.04969474969475+V(d_vbias)
Bvbias4 vbias4 0 V=1.04969474969475+V(d_vbias)
Bvbias5 vbias5 0 V=1.04969474969475+V(d_vbias)
Bvbias6 vbias6 0 V=1.04969474969475+V(d_vbias)
Bvbias7 vbias7 0 V=1.04969474969475+V(d_vbias)
Bswing swing 0 V=1.3+V(d_swing)
Brho rho 0 V=0.5+V(d_rho)
Btraffic traffic 0 V=1+V(d_traffic)
* laser lines
Blam0 lam0 0 V=1.31864427818024e-06+1e-12*V(d_lam_pm)
Blam1 lam1 0 V=1.31632831757768e-06+1e-12*V(d_lam_pm)
Blam2 lam2 0 V=1.31402047784562e-06+1e-12*V(d_lam_pm)
Blam3 lam3 0 V=1.31172071634529e-06+1e-12*V(d_lam_pm)
Blam4 lam4 0 V=1.30942899073593e-06+1e-12*V(d_lam_pm)
Blam5 lam5 0 V=1.30714525897213e-06+1e-12*V(d_lam_pm)
Blam6 lam6 0 V=1.30486947930132e-06+1e-12*V(d_lam_pm)
Blam7 lam7 0 V=1.30260161026118e-06+1e-12*V(d_lam_pm)
Bpin0 pin0 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin1 pin1 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin2 pin2 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin3 pin3 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin4 pin4 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin5 pin5 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin6 pin6 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
Bpin7 pin7 0 V=0.00251188643150958*pow(10,V(d_pin_db)/10)
* thermal environment
Bt_base t_base 0 V=298.15+V(d_t_base)
Bp_aggr p_aggr 0 V=0+V(d_p_aggr)
Bp_aggr_pd_adjacent p_aggr_pd_adjacent 0 V=0+V(d_p_aggr_pd_adjacent)
* offset nodes rest at zero
Rd_code0 d_code0 0 1k
Rd_code1 d_code1 0 1k
Rd_code2 d_code2 0 1k
Rd_code3 d_code3 0 1k
Rd_code4 d_code4 0 1k
Rd_code5 d_code5 0 1k
Rd_code6 d_code6 0 1k
Rd_code7 d_code7 0 1k
Rd_vbias d_vbias 0 1k
Rd_swing d_swing 0 1k
Rd_rho d_rho 0 1k
Rd_traffic d_traffic 0 1k
Rd_lam_pm d_lam_pm 0 1k
Rd_pin_db d_pin_db 0 1k
Rd_t_base d_t_base 0 1k
Rd_p_aggr d_p_aggr 0 1k
Rd_p_aggr_pd_adjacent d_p_aggr_pd_adjacent 0 1k

* thermal bistability - at these codes a ring can also rest cold and blue of its line.
* the hints start the solver on the locked branch, as the Python warm start does.
.nodeset V(t_ring0)=408.366
+ V(t_ring1)=408.350
+ V(t_ring2)=408.335
+ V(t_ring3)=408.282
+ V(t_ring4)=408.120
+ V(t_ring5)=408.098
+ V(t_ring6)=408.083
+ V(t_ring7)=408.057
