"""Declared ideal-frame, current-limited GFL model for native coupled references."""
GFL_MODEL='''  model WindCurrent
    parameter Real rated;
    parameter Real voltageBase;
    parameter Real currentLimitPu=1.2;
    parameter Real floorPu=0.1;
    parameter Real powerTau=0.1;
    parameter Real startP;
    input Real v[3]; input Real pref; input Real available; input Real q;
    input Boolean online;
    output Real current[3]; output Real power; output Real reactive;
    output Real pstate(start=startP,fixed=true);
    Real va; Real vb; Real magnitude; Real requestedP; Real requestedS;
    Real capacityScale; Real denominator; Real ia; Real ib; Real requestedI; Real currentScale;
  equation
    der(pstate)=(min(rated,min(max(pref,0),max(available,0)))-pstate)/powerTau;
    va=(2*v[1]-v[2]-v[3])/3; vb=(v[2]-v[3])/sqrt(3.0);
    magnitude=sqrt(va^2+vb^2); requestedP=min(max(pstate,0),max(available,0));
    requestedS=sqrt(requestedP^2+q^2);
    capacityScale=if requestedS>rated then rated/requestedS else 1;
    denominator=max(magnitude^2,(sqrt(2.0/3.0)*voltageBase*floorPu)^2);
    ia=(2.0/3.0)*capacityScale*(requestedP*va+q*vb)/denominator;
    ib=(2.0/3.0)*capacityScale*(requestedP*vb-q*va)/denominator;
    requestedI=sqrt(ia^2+ib^2);
    currentScale=if not online then 0 else if requestedI>sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase then
      sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase/requestedI else 1;
    current[1]=currentScale*ia;
    current[2]=currentScale*(-ia/2+sqrt(3.0)*ib/2);
    current[3]=currentScale*(-ia/2-sqrt(3.0)*ib/2);
    power=sum(v[i]*current[i] for i in 1:3);
    reactive=1.5*currentScale*(vb*ia-va*ib);
  end WindCurrent;
'''

GFL_PLL_MODEL='''  model WindCurrent
    parameter Real rated; parameter Real voltageBase; parameter Real startP;
    parameter Real startAngle; parameter Real startVoltage; parameter Real startQ;
    parameter Real currentLimitPu=1.2; parameter Real floorPu=0.1; parameter Real powerTau=0.1;
    parameter Real pllBandwidthHz=10; parameter Real pllDamping=0.707;
    parameter Real voltageTau=0.005; parameter Real currentTau=0.002;
    parameter Real frequencyBaseHz=60; parameter Real maximumFrequencyDeviationHz=10;
    input Real v[3]; input Real pref; input Real available; input Real q; input Boolean online;
    output Real current[3]; output Real power; output Real reactive;
    output Real pstate(start=startP,fixed=true);
    Real angle(start=startAngle,fixed=true); Real integrator(start=0,fixed=true);
    Real vd(start=startVoltage,fixed=true); Real vq(start=0,fixed=true);
    Real id(start=(2.0/3.0)*startP/startVoltage,fixed=true);
    Real iq(start=-(2.0/3.0)*startQ/startVoltage,fixed=true);
    Real va; Real vb; Real magnitude; Real error; Real deviation;
    Real requestedP; Real requestedS; Real capacityScale; Real denominator;
    Real requestedD; Real requestedQ; Real requestedI; Real commandScale; Real ia; Real ib;
    Real outputScale; Real omegaN; Real maximumDeviation;
  equation
    der(pstate)=(min(rated,min(max(pref,0),max(available,0)))-pstate)/powerTau;
    va=(2*v[1]-v[2]-v[3])/3; vb=(v[2]-v[3])/sqrt(3.0);
    der(vd)=(va*cos(angle)+vb*sin(angle)-vd)/voltageTau;
    der(vq)=(-va*sin(angle)+vb*cos(angle)-vq)/voltageTau;
    magnitude=sqrt(vd^2+vq^2);
    error=min(1,max(-1,vq/max(magnitude,sqrt(2.0/3.0)*voltageBase*floorPu)));
    omegaN=2*Modelica.Constants.pi*pllBandwidthHz;
    maximumDeviation=2*Modelica.Constants.pi*maximumFrequencyDeviationHz;
    deviation=min(maximumDeviation,max(-maximumDeviation,integrator+2*pllDamping*omegaN*error));
    der(angle)=2*Modelica.Constants.pi*frequencyBaseHz+deviation;
    der(integrator)=if (integrator>=maximumDeviation and error>0) or
      (integrator<=-maximumDeviation and error<0) then 0 else omegaN^2*error;
    requestedP=min(max(pstate,0),max(available,0)); requestedS=sqrt(requestedP^2+q^2);
    capacityScale=if requestedS>rated then rated/requestedS else 1;
    denominator=max(magnitude^2,(sqrt(2.0/3.0)*voltageBase*floorPu)^2);
    requestedD=(2.0/3.0)*capacityScale*requestedP*magnitude/denominator;
    requestedQ=-(2.0/3.0)*capacityScale*q*magnitude/denominator;
    requestedI=sqrt(requestedD^2+requestedQ^2);
    commandScale=if requestedI>sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase then
      sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase/requestedI else 1;
    der(id)=(commandScale*requestedD-id)/currentTau;
    der(iq)=(commandScale*requestedQ-iq)/currentTau;
    ia=id*cos(angle)-iq*sin(angle); ib=id*sin(angle)+iq*cos(angle);
    outputScale=if not online then 0 else if sqrt(id^2+iq^2)>sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase then
      sqrt(2.0/3.0)*currentLimitPu*rated/voltageBase/sqrt(id^2+iq^2) else 1;
    current[1]=outputScale*ia;
    current[2]=outputScale*(-ia/2+sqrt(3.0)*ib/2);
    current[3]=outputScale*(-ia/2-sqrt(3.0)*ib/2);
    power=sum(v[i]*current[i] for i in 1:3);
    reactive=1.5*outputScale*(vb*ia-va*ib);
  end WindCurrent;
'''
