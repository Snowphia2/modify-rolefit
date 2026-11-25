"""Independent Modelica component with sampled per-phase current-zero opening.

Times are command times. The component records each physical opening separately;
sampling remains100us even when the numerical solver uses a smaller max step.
"""

GROUND_FAULT_DEFINITION='''  model GroundFault
    parameter Real tOn;
    parameter Real tOff;
    parameter Real rPhase;
    parameter Real rGround;
    parameter Real rOpen;
    input Real v[3];
    output Real i[3];
    Boolean closed[3];
    discrete Real actualOpenTime[3](each start=-1,each fixed=true);
    discrete Boolean opened[3](each start=false,each fixed=true);
    discrete Integer signAtCommand[3](each start=0,each fixed=true);
    discrete Real nextCheckTime[3](each start=tOff,each fixed=true);
    Real g[3]; Real neutral; Real breakerCurrent[3];
  equation
    neutral=rGround*sum(g[p]*v[p] for p in 1:3)/(1+rGround*sum(g));
    for p in 1:3 loop
      closed[p]=time>=tOn and not opened[p];
      g[p]=1/rOpen+(if closed[p] then 1/rPhase else 0);
      breakerCurrent[p]=if closed[p] then (v[p]-neutral)/rPhase else 0;
      i[p]=g[p]*(v[p]-neutral);
      when time>=pre(nextCheckTime[p]) then
        signAtCommand[p]=if time>=tOff and pre(signAtCommand[p])==0 then (if pre(breakerCurrent[p])>=0 then 1 else -1) else pre(signAtCommand[p]);
        opened[p]=pre(opened[p]) or (time>=tOff and ((pre(signAtCommand[p])==0 and pre(breakerCurrent[p])==0) or (pre(signAtCommand[p])<>0 and pre(signAtCommand[p])*pre(breakerCurrent[p])<=0)));
        actualOpenTime[p]=if not pre(opened[p]) and opened[p] then time else pre(actualOpenTime[p]);
        nextCheckTime[p]=if opened[p] then Modelica.Constants.inf else time+0.0001;
      end when;
    end for;
  end GroundFault;'''
