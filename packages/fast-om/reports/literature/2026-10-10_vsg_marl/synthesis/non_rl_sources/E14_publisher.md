# Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation
URL: https://www.mdpi.com/1996-1073/11/10/2788

Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation

Next Article in Journal

GIS-Based Methodology for Evaluating the Wind-Energy Potential of Territories: A Case Study from Andalusia (Spain)

Next Article in Special Issue

A Grid-Supporting Photovoltaic System Implemented by a VSG with Energy Storage

Previous Article in Journal

Consumer Attitudes towards Industrial CO2 Capture and Storage Products and Technologies

Previous Article in Special Issue

Ultra-Short-Term Wind Power Prediction Based on Multivariate Phase Space Reconstruction and Multivariate Linear Regression

Submit to this Journal Review for this Journal Propose a Special Issue

► ▼ Article Menu

## Article Menu

Related Info Link

- Google Scholar

More by Authors Links

- on DOAJ
- Hu, P.
- Chen, H.
- Cao, K.
- Hu, Y.
- Kai, D.
- Chen, L.
- Wang, Y.

- on Google Scholar
- Hu, P.
- Chen, H.
- Cao, K.
- Hu, Y.
- Kai, D.
- Chen, L.
- Wang, Y.

- on PubMed
- Hu, P.
- Chen, H.
- Cao, K.
- Hu, Y.
- Kai, D.
- Chen, L.
- Wang, Y.

Article Views

Citations -

Table of Contents

 

 

Altmetric share Share announcement Help format_quote Cite question_answer Discuss in SciProfiles

first_page

Download PDF

settings

Order Article Reprints

Font Type:

Arial Georgia Verdana

Font Size:

Aa Aa Aa

Line Spacing:

  

Column Width:

  

Background:

Open AccessArticle

# Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation

by

Pan Hu

1,*,

Hongkun Chen

2,

Kan Cao

1,

Yuchuan Hu

1,

Ding Kai

1,

Lei Chen

2 and

Yi Wang

1

1

State Grid Hubei Electric Power Research Institute, Wuhan 430072, China

2

School of Electrical Engineering, Wuhan University, Wuhan 430072, China

*

Author to whom correspondence should be addressed.

Energies 2018, 11(10), 2788; https://doi.org/10.3390/en11102788

Submission received: 10 September 2018 / Revised: 1 October 2018 / Accepted: 11 October 2018 / Published: 17 October 2018

(This article belongs to the Special Issue Power Electronics in Renewable Energy Systems)

Download keyboard_arrow_down

Browse Figures

Figure 1 Virtual synchronous generator (VSG) control block and two-machine infinite-bus system: ( a) the control block of VSG; ( b) the two-machine infinite-bus system. "> Figure 2 Small-signal stability analysis results of two VSGs operating in parallel. ( a) The network of two VSG system, ( b) The eigenvalues of system as the inertia varies, ( c) The eigenvalues of system as the damping varies. "> Figure 3 D-stable area. "> Figure 4 The power-angle curve of a synchronous machine (SM) and the proposed VSG: ( a) the SM response during transient disturbances; ( b) the proposed VSG response during transient disturbances. "> Figure 5 Test cases system: ( a) four-machine two-area system containing VSG; ( b) a typical microgrid containing three VSGs. "> Figure 6 The semi-physical platform of the microgrid based on the RTDS system. "> Figure 7 The eigenvalues of the system before/after optimization. "> Figure 8 Dynamic response of inter-area power before/after optimization. "> Figure 9 Dynamic response of power angle before/after optimization. ( a) After optimization, ( b) before optimization. "> Figure 10 The root locus of this test system with the J from −0.1 to 1.0. "> Figure 11 Current responses among different controllers: ( a) VSG1; ( b) VSG2; ( c) VSG3. "> Figure 12 Frequency response among different controllers: ( a) VSG1; ( b) VSG2; ( c) VSG3. "> Figure 13 Active power response among different controllers: ( a) VSG1; ( b) VSG2; ( c) VSG3. "> Figure 14 The variation of virtual inertia and damping coefficient: ( a) virtual inertia; ( b) damping coefficient. ">

Versions Notes

## Abstract

Virtual synchronous generators (VSGs) present attractive technical advantages and contribute to enhanced system operation and reduced oscillation damping in dynamic systems. Traditional VSGs often lack an interworking during power oscillation. In this paper, a coordinated control strategy for multiple VSGs is proposed for mitigating power oscillation. Based on a theoretical analysis of the parameter impact of VSGs, a coordinated approach considering uncertainty is presented by utilizing polytopic linear differential inclusion (PLDI) and a D-stable model to enhance the small-signal stability of system. Subsequently, the inertia and damping of multiple VSGs are jointly exploited to reduce oscillation periods and overshoots during transient response. Simulation, utilizing a two-area four-machine system and a typical microgrid test system, demonstrates the benefits of the proposed strategy in enhancing operation stability and the anti-disturbing ability of multiple VSGs. The results conclusively confirm the validity and applicability of the method.

Keywords:

multiple VSGs; oscillation mitigation; coordinated control; small-signal and transient stability

## 1. Introduction

The high penetration of renewable energy sources (RESs) reduces rotational inertia significantly and hence lowers the frequency support and damping to a power system [1,2,3]. To address the challenges, many scholars introduce a virtual synchronous generator (VSG) control strategy to resemble the operation of the SG with its inertia behavior [4,5,6]. By introducing rotor motion equations, a VSG-based converter integrates the inertia and damping functions in one single term [7]. Different from traditional voltage control, this “synchronverter concept” controller enjoys a better frequency response during a disturbance and provides voltage and frequency support in the weak grid. However, the unsuitable parameters of controllers may deteriorate oscillation suppressing ability and reduce the stability margin of a system when multiple VSGs operate in parallel [8].

Since the time-scale of converter controllers is inconsistent with the mechanical adjustment of synchronous machines (SMs), the authors of [9,10,11] proved that the integration of converter-based generators exerts little impact on the original electromagnetic oscillation mode (EOM) of a power system. Though the collateral impact of RESs replacing SMs reduces the overall inertia, the small-signal stability of the system improves, especially displacing SMs, thereby affecting the modes. However, the VSG-based converters will be involved in the original electromagnetic oscillation mode due to the implementation of rotor motion behavior [12]. Consequently, the small-signal stability of a power system may be deteriorated if the parameters of the VSG are not coordinated with other SMs and VSGs.

On the other hand, as the VSG unit is not a real synchronous machine, the parameters can be adaptively updated to operate faster and more stably during disturbances [13]. This characteristic provides outstanding flexible and convenient performances of VSGs in oscillation mitigation. Some studies [14,15] have addressed this idea and designed a bang-bang control strategy according to four intervals of the oscillation cycle. The inertial is set to be a big or small value when the product of | d ω / d t | and Δ ω is positive or negative, respectively [14]. However, this work lacks the detailed design of the inertial parameters during each cycle and does not consider the damping factor. To overcome this drawback, the authors of [15] introduce a parameter design method of rotor inertia combined with damping factors. The thresholds of J and D are set, and | d ω / d t | and Δ ω are multiplied by two experiential coefficients to add as a correction term. However, this parameter design can still be enriched to better suppress power oscillation.

Dealing with the power oscillation issue, this paper aims to contribute a coordinated control for multiple VSGs. The novelty of this paper mainly focuses on the following:

(a) The mechanism of low-frequency oscillations caused by the interaction between VSGs and SMs is quantitatively investigated. A coordinated method is then put forward to keep robustness and damping under disturbances and uncertainty.

(b) The possibility of reducing intervals in one oscillation cycle is expounded. Subsequently, an optimized issue is built to fulfill the coordinate-adaptive update of inertial and damping parameters during transient disturbances.

The article is organized in the manner as follows. Section 2 theoretically presents the impact of VSG parameters on the small-signal stability. Subsequently, the coordinated design method is demonstrated for parameter optimization. Section 3 presents an advanced control strategy for multiple VSGs in reducing oscillation periods. Section 4 is devoted to simulation analysis. Conclusions and future works are summarized in Section 5.

## 2. Coordinated Parameters Optimization of Multiple VSGs for Small-Signal Stability Improvement

### 2.1. The Mechanism of Low-Frequency Oscillations Caused by VSGs and SMs

The impact of the VSG-based converters participating in the EOM of a system is investigated quantitatively below using traditional small-signal analysis method. The derivation is given by utilizing a simple two-machine system. Figure 1a is the control block of VSGs and Figure 1b is the system network. In Figure 1b, VSG control is introduced to DG. Assume the phase angle of the load is zero, the classical small-signal model of SG is expressed as:

J G ω 0 d Δ ω d t = − Δ P e − D G Δ ω − Δ P D G

(1)

P L = U 1 U 2 Z L cos δ .

(2)

The linearized model of power balance equation with an initial state δ 0 at Bus 1 meets:

Δ P L = U 1 U 2 Z L cos δ 0 Δ δ = Δ P e + Δ P D G .

(3)

As traditional inverters lack inertia, the VSG control algorithm shown in Figure 1a is introduced to provide frequency and voltage support during power fluctuations. Combined with a ω − P droop strategy, the model for a VSG under yields:

{ d δ d t = ω − ω 0 J d g ω 0 d ω d t = P r e f − P D G − ( K ω + D d g ) ( ω − ω 0 ) .

(4)

Since traditional control of the DG is often working on a maximum power point tracking (MPPT) state, the active power output does not vary with a small disturbance on the grid side, indicating Δ P D G = 0 in Equation (1). When VSG control strategy is introduced, the output of the active power responses as grid frequency varies. Combined with Equations (1), (3) and (4), the linearized model with/without VSG control is expressed:

{ J G ω 0 d Δ ω d t + D G Δ ω + I Δ δ = 0 ( J G + J d g ) ω 0 d Δ ω d t + ( D G + K ω + D d g ) Δ ω + I Δ δ = 0

(5)

where I = [ ( U 1 U 2 ) / Z L ] cos δ 0 . For the original system, the eigenvalues and damping ratio are calculated as:

p 1 , 2 = − D G ' ± D G ' 2 − 4 J G ' ω 0 2 I 2 J G ' ω 0

(6)

ξ = − D G ' 2 1 I J G ' ω 0 .

(7)

For VSG, D G ' = D G + K ω + D d g , J G ' = J G + J d g . The inertia and droop coefficient of the system increase when VSG control is introduced. According to Equations (6) and (7), the damping ratio may decrease, and the eigenvalues may move from left to right when the parameters of multiple VSGs and SGs do not complement each other well. The unsuitable parameters of the system deteriorate stability margin and increase angle instability risk, which is unfavorable to the grid power oscillation.

Figure 2 gives a simple example of two VSG controllers operating in parallel. The eigenvalues of this simple system are calculated as the inertia and damping varies from their rated values to their limitations. The results show that the coordinated design needs to be introduced for multiple VSGs to obtain a better operational performance.

### 2.2. Parameter Design Method for Multiple VSG in Improving Small-Signal Stability of System

Quite often, we want the system to operate with well-damped oscillations and keep robustness under disturbances [16]. For this motivation, the D-stable region [17] is presented here to let the eigenvalues of typical operating points lie in an area of secure operation. To enhance the damping ratio and stability margin of the system, this region is used to define a criterion for the controller design. Modes with higher damping behaviors stand on a complex plane shown in Figure 3. The performance robustness constraints for the design methodology is presented as follows:

A Q + Q A T + 2 α Q < 0

(8)

[ sin θ ( A T Q + Q A ) cos θ ( A T Q − Q A ) cos θ ( Q A − Q A T ) sin θ ( A T Q − Q A ) ] < 0 .

(9)

The proof of this theorem can be found in [17]. As the output of renewable generation is stochastic, the system under different operation states indicates the weak adaptability of the traditional certainty model. To guarantee the robustness of the converter and enhance dynamic response, a polytopic linear differential inclusion model is presented here for better expressing uncertainty in RES. Instead of precisely predicting system state in a period, the LDI only requires a motion-changed region of the uncontrolled resource in time [18]. This advantage provides a possibility to apply a stochastic forecast model to deal with the stability analysis with systematical prediction errors. According to its mathematical definition, the system based on PLDI is expressed as:

x ( t ) • ∈ c o ( A i x + B i u ) .

(10)

For a typical PLDI, the system has globally uniform stability when it satisfies an exponentially stable theorem [19]. This characteristic provides a possibility to apply PDLI theory to qualitatively judge the stability of the stochastic time-variant system and simplifies the analysis process of uncertainty disturbances. According to [19,20], the stability criterion for PLDI is given as follows:

Theorem 1.

Consider a composite positive function V c ( x ) in Equation (11). A PDLI system is exponentially stable if and only if positive–definite matrices Q k ( x ) ∈ ℝ n × n , F k ( x ) ∈ ℝ m × n , and Q ( γ * ) = ∑ k = 1 N γ k * Q k , F ( γ * ) = ∑ k = 1 N γ k * F k exist, such that

V c ( x ) = min γ ∈ Γ x T P ( γ ) x = min γ ∈ Γ x T ( ∑ i = 1 N γ i Q i ) − 1 x

(11)

A i Q k + Q k A i T + B i F k + B i T F k T < − β Q k .

(12)

According to the Schur complement rule, Equation (12) is equal to:

V c x = min ϑ subject to [ ϑ x T x Q ( γ ) ] ≥ 0 , γ ∈ Γ , ∑ i = 1 N γ i = 1

(13)

The detail proving process of Equations (12) and (13) is found in [19]. In a practical circuit, K ω is determined by the system operation requirement. The parameters D d g and J d g , according to [21], should satisfy:

0 ≤ J ≤ ( D d g + K ω ) 2 π f c p min cot P M r e q , ( D d g + K ω / ω 0 ) ≤ D max .

(14)

Combined with the small-signal model of the VSG-based converter, the optimized issue considered stochastic excitation yields

min ϑ subject to ( 6 ) , ( 8 ) , ( 9 ) , ( 10 ) , ( 12 ) , ( 13 ) , ( 14 )

(15)

In the practical project, we always want a ξ 0 larger than 0.05, which is called a strong damping mode. Then, let ξ 0 = 0.05 , and α = ξ 0 ω n . The polytopic linear differential matrices Ai is:

A i ∈ [ A s y s i 0 0 A v s g ] A s y s i and A v s g satisfies ( 1 ) and ( 5 ) .

(16)

When a polytopic model is considered, Equations (8) and (9) should be rewritten for each vertex system, and the resulting set of inequalities should be solved simultaneously to ensure all eigenvalues that lie in a designed region. The optimized issue expressed by Equation (15) consists of a family of bilinear matrix inequities (BMIs) that contain bilinear terms as the product of a full matrix and a scalar. To effectively solve the BMI problem and improve the applicability for large-scale systems, the path-following method [22] is adopted here to update all parameters.

## 3. Improved Coordinate-Adaptive J/D Control Strategy of Multiple VSGs in Mitigating OSC

### 3.1. The Mechanism of Improved Bang-Bang Control Strategy in Improving the Transient Stability of a System

Generally, the system needs to go through three intervals during transient disturbances before converging into a steady state [16]. This transition (i.e., a–b–c–b) shown in Figure 4a often inevitably causes power oscillation and deteriorates frequency damping. In contrast, as the rotor does not exist, the controller parameters of the VSG can be more flexible during the OSC cycle, hence accelerating the response of the VSG in tracking the steady state. For example, during the acceleration modes (i.e., a–b and c–b), high inertial parameters are adapted to resist disturbances, while small inertial parameters need to be chosen during the deceleration period (i.e., b–c and b–a) to accelerate convergence. This strategy was first introduced by [14,15] and represents one step further on how to detail the coordinate design of adaptive parameters (i.e., J and D) during each stage.

In fact, the intervals during the OSC cycle can be reduced into one interval (i.e., a–b) if the appropriate control strategy is utilized. For example, on the right side of Figure 4b, we usually want the frequency converges into a rated value at the same time t1 that the output of VSG increases to its final required power. This process requires the angular velocity to grow first and then decrease. If this scene happens, the other stages in the OSC cycle no longer exist, and the other transient adjustments of the system are eliminated. Specifically, when a large disturbance occurs, the angular frequency quickly increases and obtains its upper limit at time tu. According to Equation (4), during this period, the inertial term at the left side of the equation is larger than the damping term. The ω then remains with the fastest velocity and waits for the decreasing order. When the decline time td comes, the ω begins to decrease and the inertial term at the left side of the equation is smaller than the damping term. Finally, the ω will converge into its rated value at time t1, and the system operates steadily without any further adjustment. During this whole cycle, the output of the VSG remains increasing and reaches P2 at the same time t1. It needs to be emphasized that the output of the VSG rises linearly during periods between tu and td, and the ω is continuous but nondifferentiable during the whole time. Compared to SM, only the VSG is flexible enough to operate in this idea.

### 3.2. Parameter Design Method for Multiple VSG Corresponding to Oscillation Cycle

To begin with, we should set a trigger threshold that enables transient self-adaptive control. The threshold is determined by the endurance capacity and of the VSG-based converter. When the disturbance Δ P > L happens, the controller starts. Then, to fulfil the expectation in Figure 4b, the parameter-optimization issue, for one VSG, yields

min ω T o s c subject to Δ P ≈ U v s g U g r i d X s ∫ 0 T o s c [ ω ( t ) − ω 0 ] d t , ω ( t ) | t = 0 = ω ( t ) | t = T o s c = ω n | ω ( t ) − ω 0 | ≤ 2 π Δ f max , | d ω / d t | ≤ 2 π k max

(17)

The first equality constraint Δ P represents the required power deviation that is calculated by the terminal voltage U v s g and U g r i d at the converter and grid side and the impedance X s between these two sides. The second equality term represents the steady-state constraint. The third and fourth constraints consider the limitation of the frequency change-rate threshold k max , e.g., the charge–discharge rate of the battery in the VSG-based converter and the maximum frequency deviation Δ f max . According to the model in Equation (17) at a particular time t ∈ ( 0 , T o s c ) , the constrains ω ( t ) at the time-span T o s c in Figure 4b satisfies:

ω ( t ) − ω 0 = { 2 π k max t 0 ≤ t ≤ T 1 2 π Δ f max T 1 ≤ t ≤ T 2 2 π k max ( T o s c − t ) T 2 ≤ t ≤ T o s c .

(18)

It is obvious that T 1 = Δ f max / k max , and T 2 = T o s c − Δ f max / k max . Assume the same decline rate of frequency. Based on Equations (17) and (18), we have

Δ P ≈ U v s g U g r i d X s ∫ 0 T o s c [ ω ( t ) − ω 0 ] d t ≤ 2 U v s g U g r i d π X s Δ f max ( T o s c − Δ f max k max ) .

(19)

If we know the final state of the system (i.e., Δ P is obtained), then T o s c is identified by Equation (19). Then, according to Equation (18), the term d ω / d t should meet the following condition:

d ω / d t = { 2 π k max 0 ≤ t ≤ T 1 0 T 1 ≤ t ≤ T 2 − 2 π k max T 2 ≤ t ≤ T o s c .

(20)

Combined with Equations (4) and (20), parameters J and D during three periods should meet the following conditions:

(a) In a period 0 < t < T 1 , the frequency linearly increases as a rate of k max . Then at this stage, the parameters J should meet the following condition:

J 1 = ( P r e f + k ω ( ω − ω 0 ) − P e ) / 2 π k max ω .

(21)

To accelerate this transient process, D d g = 0 at this period.

(b) When the system meets d ω / d t = 0 , the system transits to Stage 2, and parameters D d g should have

D d g = [ P r e f + k ω ( ω − ω 0 ) − P e ] 2 π Δ f max ( 2 π Δ f max + ω 0 ) .

(22)

During this period, J is set as the original value.

(c) Then, in T 1 < t < T 2 , the frequency linearly decreases as a rate of k max , and D d g = 0 while J meets the following condition:

J 3 = − ( P r e f + k ω ( ω − ω 0 ) − P e ) / 2 π k max ω .

(23)

This control strategy can be applied to a single VSG-based system owing to the power fluctuation, and the adjustment is mainly provided by this converter. From Equations (17)–(19), to obtain the adjust time T 2 , the adjusting power Δ P = P 2 − P 1 should be identified. This situation indicates that the coordinated controller needs to obtain the next system steady state. However, for a multiple VSG-based system, the steady-state output of each VSG is not easy to achieve. For this concern, a system state estimation algorithm is needed.

Considering a typical AC network, the oscillation happens due to the power matching process between each SMs when a disturbance happens. When detecting the imbalance frequency between each bus, the SMs adjust their output for system synchronization. Subsequently, the frequency recovers to its rated value. This characteristic indicates that each VSG at the same bus should synchronize at any moment to eliminate OSC. Therefore, if each VSG introduces the proposed parameter-optimization issue, according to Equation (18), the deviation of the power angle is the same. Hence, the state estimation algorithm can utilize this characteristic to simplify the calculation procedure. Since the controller needs to obtain the final system state variable (i.e., voltage and active power), this estimation is somehow similar to static security analysis [23] after a disturbance.

For a typical network contained n bus, the system at each bus meets the following power balance constraints [23]:

P i = U i ∑ j ∈ i U j ( G i j cos δ i j + B i j sin δ i j ) , Q i = U i ∑ j ∈ i U j ( G i j sin δ i j − B i j cos δ i j ) .

(24)

In traditional power flow analysis, SM is set as a PV node, and a V δ node is needed for power balancing. However, a VSG-based converter is not appropriate to be considered as a PV node, especially V / f control is introduced. When system operates in an island model, the power balance between load and energy resource is maintained by adjusting converter output. Therefore, according to Equation (24), the VSG-based converter meets the following conditions:

U v s g U i X L ' sin δ i v = U i ∑ j ∈ i U j ( G i j cos δ i j + B i j sin δ i j ) U v s g U i X L ' U v s g cos δ i v − U i U v s g = U i ∑ j ∈ i U j ( G i j sin δ i j − B i j cos δ i j )

(25)

The left side of Equation (25) represents the output of the VSG when line impedance meets X ≫ R . This requirement can be fulfilled by adding virtual impedance [24]. Hence, in Equation (25), X L ' = X L + X v i r , U v s g is set as the nominal integrated voltage. The equation contains two unknown variables (i.e., U i and δ i j ), which are consistent with traditional PQ node constraint. Then, based on Newton-Raphson, the Jacobian matrix yields

[ Δ P Δ Q ] = [ H N J L ] [ Δ δ Δ V / V ] .

(26)

When Δ P > L , the next operation state is obtained by Equations (25) and (26) and the equality constraint of power angle on the same bus.

Equation (26) can be solved by the Newton-Raphan method in this case. The calculation speed can be faster if the system satisfies the constraints of the PQ decoupled method. Moreover, if the grid structure is fixed, the iterative matrix in Equation (26) is determined and only needs to generate once according to the PQ algorithm.

Noted that this calculation will cause a time-delay issue. From Equation (18), the controller satisfies T 1 = Δ f max / k max , which is constant and identified by controller response ability. Therefore, the time-span at Stage 1 ( T 1 ) is determined. This characteristic indicates that the time-delay issue can be eliminated if the measurement and calculation process can be done before time T 2 . From a practical perspective, the speed requirement can be fulfilled, especially for a large-scale power system containing Wide Area Measurement System (WAMS) equipment, e.g., Power Management Unit (PMU) [25].

The maximal power margin of each VSG is different, so the proposed method is limited by the minimum of the maximal adjust-margin of VSG-based converters. Let Δ δ = ∫ 0 T o s c [ ω ( t ) − ω 0 ] d t . Then, for a given system,

Δ δ max = min { Δ δ 1 max , Δ δ 2 max , ...... Δ δ n max } .

(27)

Equation (27) represents the maximal self-adjustment ability of a system, which is limited by each Δ δ i max . If the strength of the disturbances exceeds the limitation of the system, the strategy in [15] is utilized in this paper.

In all, the steps for coordinate-adaptive J/D control of multiple VSGs is summarized as follows:

(a)

Measure the bus disturbances. If Δ P > L , go to Step (b);

(b)

Set the J/D value to satisfy the first-period requirement in Equation (21), while estimating the final state of the system by utilizing Equations (25) and (26) and equality constraint;

(c)

Transit J/D to the values in Equation (22) at time T 1 ; meanwhile, calculate T o s c and T 2 ;

(d)

At time T 2 , let the J/D value satisfy Equation (23) and return to their rate values.

## 4. Case Study

To validate the proposed approach, two test cases are utilized. The first case is a four-machine two-area test system shown in Figure 5a. In this case, each generator model has six generator states, and the additional control is not considered. The SMs in Areas 1 and 2 are replaced by two VSG-based converters with the equivalent MVA rating of the original SM. The specification and setting of VSGs are shown in Table 1, and the typical system operation data is supplied by [16]. To be mentioned, the VSG parameters J and D before optimization are consistent with the original SM in the same bus. The purpose of this setting is to prove that the VSG-based converter participates in the original electromechanical oscillation modes.

The second case is a typical Microgrid system shown in Figure 5b. The operation parameters, which were optimized by the PLDI and the D-stable model, are given in Table 2. The validation was carried out on a real-time digital simulator (RTDS) to validate the controller presented in Section 2. The model of the VSG and the proposed controller were built on RSCAD, which is accompanying software of RTDS. The signal connection of the RTDS simulation is shown in Figure 6. The digital output card (GTDO) and the digital input card (GTDI) was provided to generate a D/A signal for communication between the RTDS and controller platform. The Field Programmable Gate Array (FPGA, XC3S200-AN) and Digital Signal Processing (DSP, TMS-320F28335) constitute the main hardware architectures of a platform. The PWM pulse signal was provided by this platform.

### 4.1. Case 1 Study

Small-signal stability is of great importance for a system to perform well. To mitigate the power oscillation caused by VSGs, the Case 1 test system was mainly introduced to validate the coordinated parameter design method in Section 3. Compared with the traditional VSG controller [4], the stable margin and the dynamic response of the multiple-VSG system before and after optimization are presented here to show the advantages.

The dominant eigenvalues of the original two-area system, before and after optimization, are shown in Figure 7. The oscillation decays in all cases when a disturbance happens. However, the level of damping ratio of the original interarea model, i.e., ξ = 0.0341), is too small to be accepted. After replacing the SMs with a VSG-based converter station, the dominant eigenvalues shown in Figure 7 are changed and improved but still quite close to the original oscillation model. Since the VSG parameters J and D are consistent with the SM, the similarity of oscillation indicates that both VSGs and SMs are coupled, and parameter optimization of multiple VSGs needs to be considered. To satisfy operation requirement, the minimum ξ of the system is 0.05, and the physical constraints of the VSG converter are shown in Table 1. Based on the proposed designed method in Section 2.1, the dominant eigenvalues after optimization is also shown in Figure 7. The dynamic response to step changes of 2% with/without optimization are shown in Figure 8 and Figure 9.

In Figure 7, the eigenvalues are located in a specified complex plane that satisfies the design requirement, and the damping ratios of the system are all larger than 0.05. According to Figure 8 and Figure 9, the generator speed responses to changes in the mechanical torque decays fast when J/D parameters are designed. In contrast, the oscillation of the original system with insufficient ξ decays for more than 30 s. In addition, the simulation result shows the high tracking speed and small overshoot of the proposed algorithm.

### 4.2. Case 2 Study

To fully utilize the outstanding flexible and convenient performances of VSGs during oscillation, Case 2 was performed to validate the coordinate-adaptive method in Section 2. Compared with the constant J/D controller [4] and the traditional adaptive control [6], the effectiveness and advantage of the improved coordinate-adaptive J/D control strategy are verified.

Figure 10 gives the root locus of this test system as the inertia varies. The disturbance fluctuation margin is set as 10 kW, and related analyses are performed to assess the dynamic transient performance behaviors of the VSGs with the proposed coordinated strategy. The description of this case is as follows: At 0.5 s, there is a step change from 8 to 18 kW in the active power of AC Load1 in Figure 5b. Then, 2 s later, the load decreases to its rated value. The transient response of VSG-based converters is shown in Figure 11, Figure 12, Figure 13 and Figure 14 as follows.

Figure 11, Figure 12 and Figure 13 shows the comparison of current, frequency, and active power among different control strategies at each VSG. Figure 14 is the changing process of adaptive virtual inertia and damping coefficients during transient response. According to Figure 11, Figure 12 and Figure 13, the coordinated controller is well able to control the system response during the sharp rise of power. During simulation, the overshoot under coordinated control is restricted to a small area and the settling time of the system is less than 0.01 s. The total transient period is less than 0.05 s. In contrast, the constant J and D control and traditional adaptive control [6] took longer to converge into the rated frequency. Meanwhile, the overshoot of the system under these controllers is higher than the proposed method. Moreover, the oscillating amplitude of frequency under constant J/D is larger than 1 Hz. The dynamic response of current and active power shown in Figure 11 and Figure 13 also demonstrates the advantages of the proposed method over the other controllers. The overshoot and total transient period under the proposed method are constricted to a small region, and the active power experiences a smooth transition to the final state.

In Figure 14, the adaptive dynamic process of parameters J and D are fitted to Equations (21)–(23). During the first period, according to Equation (21), parameter J satisfies a linearly decreasing function, while the ω linearly increases. The parameter D at Stage 2 is obviously linearly increasing. At Stage 3, parameter J shows a contrary tendency with a change in ω . It should be noted that the inertial parameter J is negative during this period to fast convergence.

Note that, since the structure of the microgrid is fixed and the network impedance satisfies x ≫ R , the PQ decoupled method can be utilized and the Δ δ and Δ V can be directly and quickly identified using Equation (26). The proposed estimation algorithm is fast enough to calculate the threshold time T2 (in this case, it is 6 ms, according to Figure 14) before the controller requires. From the viewpoints of increasing the adaptability of the proposed controller and reducing the requirement of the measurement of the device’s ability, some follow-up work can be done, such as the improvement of the estimation algorithm with deep learning as well as reduced-order models of real-sized power systems.

## 5. Conclusions

This paper introduces a coordinated control for multiple virtual synchronous generators to improve small-signal stability. Simulation, utilizing a two-area four-machine system and a typical microgrid test system, validates the proposed strategy. Based on theoretical analysis and simulation study, the major conclusions include the following:

(1) The theoretical analysis and related simulation prove that the VSG-based converters are involved in the original electromagnetic oscillation mode. Hence, the damping ratio may decrease and the eigenvalues will move from left to right. The simulation result in Case 1 shows the high tracking speed and small overshoot and thus shows the effectiveness of the proposed algorithm.

(2) To further reduce dynamic periods during transient disturbances, an optimization algorithm for the coordinated controlling of multiple VSG-based converters is presented. Compared to the constant J and D control and traditional adaptive control, the advanced controller can well reduce overshoot and oscillating amplitude in Case 2.

The results effectively confirm the applicability of the method and indicates the benefits of the proposed strategy in enhancing operation stability and the anti-disturbing ability of multiple VSGs. Concerning the proposed coordinated control, a few aspects should be enriched, and these include reducing and optimizing the investment of a detection system. Moreover, a coping strategy responding to asymmetric faults is necessary. These tasks will be carried out in the future.

## Author Contributions

P.H. helped design the study, analyze the data, and write the manuscript. H.C. helped conduct the study. K.C. helped analyze the data. Y.H. helped draw the figure. D.K. helped draft the manuscript. L.C. helped conduct the simulation analysis. Y.W. helped edit the manuscript.

## Funding

This research was funded by the National Science Foundation of China, grant number 510507117

## Conflicts of Interest

The authors declare no conflicts of interest.

## Nomenclature

| Subscript i , j , k | integer index = {1, 2, 3, ……}. |
| --- | --- |
| Subscript G | presents the synchronous machine (SM). |
| Subscript d g , DG | presents the distribution generation (DG). |
| U 1 , U 2 | the voltage at bus 1 and bus 2 respectively. |
| Z L | impedance between bus 1 and bus 2. |
| P e , P L | the electromagnetic power and supply power of SM. |
| ω , ω 0 | operational and rated rotor angular velocity. |
| J d g , D d g , K ω | virtual inertia, damping coefficient, and droop coefficient of VSG. |
| Q ∈ ℝ n × n | symmetric matrix of linear matrix inequality (LMI) variables. |
| γ * ( x ) = arg min γ ∈ Γ N x T ( ∑ j = 1 N γ j Q j ) − 1 x | a typical convex hull function which meets 0 ≤ γ i ≤ 1 , ∑ i = 1 N γ i = 1 . |
| α , θ | designer specified scalar values shown in Figure 3. |
| x ∈ R n , u ∈ R n , A i ∈ R n × n , B i ∈ R n × m | the state, input variable and constant matrices of the system. |
| P M r e q , f c p min , D max | the required phase margin, cut-off frequency and max droop of VSG. |
| ξ 0 , T o s c , θ | the damping ratio threshold and response time-span of the system, θ = arccos ξ 0 . |
| G i j , B i j | the real and imaginary parts of an element in nodal admittance matrix. |
| P i , Q i | the net active and reactive power at node i. |

## References

1. Kozlova, M. Real option valuation in renewable energy literature: Research focus, trends and design. Renew. Sustain. Energy Rev. 2017, 80, 180–196. [Google Scholar] [CrossRef]
2. Miller, N.; Loutan, C.; Shao, M.; Clark, K. Emergency response: US system frequency with high wind penetration. IEEE Power Energy Mag. 2013, 6, 63–71. [Google Scholar] [CrossRef]
3. Collins, S.; Deane, J.P.; Poncelet, K.; Panos, E.; Pietzcker, R.C. Integrating short term variations of the power system into integrated energy system models: A methodological review. Renew. Sustain. Energy Rev. 2017, 76, 839–856. [Google Scholar] [CrossRef]
4. Zhong, Q.C.; Hornik, T. Synchronverters: Grid-friendly inverters that mimic synchronous generators. IEEE Trans. Ind. Electron. 2011, 58, 1259–1267. [Google Scholar] [CrossRef]
5. Karimi-Ghartemani, M.; Khajehoddin, S.A.; Piya, P.; Ebrahimi, M. Universal controller for three-phase inverters in a microgrid. IEEE J. Emerg. Sel. Top. Power Electron. 2016, 4, 1342–1353. [Google Scholar] [CrossRef]
6. Shintai, T.; Miura, Y.; Ise, T. Oscillation damping of a distributed generator using a virtual synchronous generator. IEEE Trans. Power Deliv. 2014, 29, 668–676. [Google Scholar] [CrossRef]
7. Guan, M.; Pan, W.; Zhang, J.; Hao, Q.; Cheng, J. Synchronous generator emulation control strategy for voltage source converter (vsc) stations. IEEE Trans. Power Syst. 2015, 30, 3093–3101. [Google Scholar] [CrossRef]
8. Xi, X.; Geng, H.; Yang, G. Small signal stability of weak power system integrated with inertia tuned large scale wind farm. In Proceedings of the IEEE PES Innovative Smart Grid Technologies (ISGT), Washington, DC, USA, 19–22 February 2014; pp. 514–518. [Google Scholar]
9. Eftekharnejad, S.; Vittal, V.; Heydt, G.T.; Keel, B.; Loehr, J. Impact of increased penetration of photovoltaic generation on power systems. IEEE Trans. Power Syst. 2013, 28, 893–901. [Google Scholar] [CrossRef]
10. Gautam, D.; Vittal, V.; Harbour, T. Impact of increased penetration of DFIG-based wind turbine generators on transient and small signal stability of power systems. IEEE Trans. Power Syst. 2009, 24, 1426–1434. [Google Scholar] [CrossRef]
11. Quintero, J.; Vittal, V.; Heydt, G.T.; Zhang, H. The impact of increased penetration of converter control-based generators on power system modes of oscillation. IEEE Trans. Power Syst. 2015, 29, 2248–2256. [Google Scholar] [CrossRef]
12. Ma, J.; Qiu, Y.; Li, Y.; Zhang, W.; Song, Z. Research on the impact of dfig virtual inertia control on power system small-signal stability considering the phase-locked loop. IEEE Trans. Power Syst. 2017, 32, 2094–2105. [Google Scholar] [CrossRef]
13. Torres L., M.A.; Lopes, L.A.C.; Morán T., L.A.; Espinoza C., J.R. Self-tuning virtual synchronous machine: A control strategy for energy storage systems to support dynamic frequency control. IEEE Trans. Energy Convers. 2014, 29, 833–840. [Google Scholar] [CrossRef]
14. Alipoor, J.; Miura, Y.; Ise, T. Power system stabilization using virtual synchronous generator with alternating moment of inertia. IEEE J. Emerg. Sel. Top. Power Electron. 2015, 3, 451–458. [Google Scholar] [CrossRef]
15. Li, D.; Zhu, Q.; Lin, S.; Bian, X.Y. A self-adaptive inertia and damping combination control of vsg to support frequency stability. IEEE Trans. Energy Convers. 2017, 32, 397–398. [Google Scholar] [CrossRef]
16. Rogers, G. Power System Oscillations; Kluwer Academic Publishers: Norwell, MA, USA, 2000. [Google Scholar]
17. Chilali, M.; Gahinet, P. H∞ design with pole placement constraints: A LMI approach. IEEE Trans. Autom. Control 1996, 4, 358–367. [Google Scholar] [CrossRef]
18. Smirnov, G.V. Introduction to the theory of differential inclusions. Am. Math. Soc. 2002, 255, 114–139. [Google Scholar]
19. Hu, T.; Lin, Z. Properties of the composite quadratic Lyapunov functions. IEEE Trans. Autom. Control 2004, 49, 1162–1167. [Google Scholar] [CrossRef]
20. Pham, H.; Jung, H.; Hu, T. State-space approach to modeling and ripple reduction in ac–dc converters. IEEE Trans. Control Syst. Technol. 2013, 21, 1949–1955. [Google Scholar] [CrossRef]
21. Wu, H.; Ruan, X.; Yang, D.; Chen, X.; Zhao, W. Small-signal modeling and parameters design for virtual synchronous generators. IEEE Trans. Ind. Electron. 2016, 63, 4292–4303. [Google Scholar] [CrossRef]
22. Hassibi, A.; How, J.; Boyd, S. A path-following method for solving BMI problems in control. In Proceedings of the American Control Conference, Anchorage, AK, USA, 8–10 May 2002; Volume 2, pp. 1385–1389. [Google Scholar]
23. Sauer, P.W.; Pai, M.A. Power System Dynamics and Stability; Prentice-Hall: Englewood Cliffs, NJ, USA, 1998. [Google Scholar]
24. Pogaku, N.; Prodanovic, M.; Green, T.C. Modeling, analysis and testing of autonomous operation of an inverter-based microgrid. IEEE Trans. Power Electron. 2007, 22, 613–625. [Google Scholar] [CrossRef]
25. Bevrani, H.; Watanabe, M.; Mitani, Y. Power System Monitoring and Control; John Wiley & Sons: Hoboken, NJ, USA, 2014. [Google Scholar]

Figure 1. Virtual synchronous generator (VSG) control block and two-machine infinite-bus system: (a) the control block of VSG; (b) the two-machine infinite-bus system. 

Figure 1. Virtual synchronous generator (VSG) control block and two-machine infinite-bus system: (a) the control block of VSG; (b) the two-machine infinite-bus system.

Figure 2. Small-signal stability analysis results of two VSGs operating in parallel. (a) The network of two VSG system, (b) The eigenvalues of system as the inertia varies, (c) The eigenvalues of system as the damping varies. 

Figure 2. Small-signal stability analysis results of two VSGs operating in parallel. (a) The network of two VSG system, (b) The eigenvalues of system as the inertia varies, (c) The eigenvalues of system as the damping varies.

Figure 3. D-stable area. 

Figure 3. D-stable area.

Figure 4. The power-angle curve of a synchronous machine (SM) and the proposed VSG: (a) the SM response during transient disturbances; (b) the proposed VSG response during transient disturbances. 

Figure 4. The power-angle curve of a synchronous machine (SM) and the proposed VSG: (a) the SM response during transient disturbances; (b) the proposed VSG response during transient disturbances.

Figure 5. Test cases system: (a) four-machine two-area system containing VSG; (b) a typical microgrid containing three VSGs. 

Figure 5. Test cases system: (a) four-machine two-area system containing VSG; (b) a typical microgrid containing three VSGs.

Figure 6. The semi-physical platform of the microgrid based on the RTDS system. 

Figure 6. The semi-physical platform of the microgrid based on the RTDS system.

Figure 7. The eigenvalues of the system before/after optimization. 

Figure 7. The eigenvalues of the system before/after optimization.

Figure 8. Dynamic response of inter-area power before/after optimization. 

Figure 8. Dynamic response of inter-area power before/after optimization.

Figure 9. Dynamic response of power angle before/after optimization. (a) After optimization, (b) before optimization. 

Figure 9. Dynamic response of power angle before/after optimization. (a) After optimization, (b) before optimization.

Figure 10. The root locus of this test system with the J from −0.1 to 1.0. 

Figure 10. The root locus of this test system with the J from −0.1 to 1.0.

Figure 11. Current responses among different controllers: (a) VSG1; (b) VSG2; (c) VSG3. 

Figure 11. Current responses among different controllers: (a) VSG1; (b) VSG2; (c) VSG3.

Figure 12. Frequency response among different controllers: (a) VSG1; (b) VSG2; (c) VSG3. 

Figure 12. Frequency response among different controllers: (a) VSG1; (b) VSG2; (c) VSG3.

Figure 13. Active power response among different controllers: (a) VSG1; (b) VSG2; (c) VSG3. 

Figure 13. Active power response among different controllers: (a) VSG1; (b) VSG2; (c) VSG3.

Figure 14. The variation of virtual inertia and damping coefficient: (a) virtual inertia; (b) damping coefficient. 

Figure 14. The variation of virtual inertia and damping coefficient: (a) virtual inertia; (b) damping coefficient.

Table 1. Case 1: Main simulation parameters of the VSG model.

Table 1. Case 1: Main simulation parameters of the VSG model.

| Controller Constraints of VSG |
| --- |
| Minimum P M r e q , f c p min / f c p min , D max | 45°, 8.5/12.3 Hz, 30 N·m/rad |
| J max , DC Voltage, DC Capacitor | 20 kg/m2, 1150 V, 10,000 μF |
| Control parameters of VSG at bus 2 and 4 |
| VSG at Bus 2: virtual, inertia/damping | 11.571 kg/m2, 11.773 N·m/rad |
| VSG at Bus 4: virtual, inertia/damping | 12.418 kg/m2, 10.89 N·m/rad |

Table 2. Case 2: Main simulation parameters of the microgrid system.

Table 2. Case 2: Main simulation parameters of the microgrid system.

| Main Network System |
| --- |
| Inertia/damping/DC voltage/Droop coefficient/Virtual impedance of VSG | 0.2 kg/m2, 2·N m/rad, 700 V, 100 kW/Hz, j2Ω |
| Equivalent power source | 10.5 kV, 50 Hz |
| AC Load 1/AC Load 3, DC Load1/DC Load2 | (8 + j2) kVA, (11 + j2) kVA, 6 kW/5 kW |
| Transmission Line | j0.347 Ω/km, L1 = 15 km, L2 = 10 km, L3 = 20 km |
| Virtual Synchronous Generator Parameters |
| VSG1: PV generation/Storage | 12 kW, 10 kW |
| VSG2: PV generation/Storage, PV generation/Storage | 8 kW/4 kW, 6 kW/4 kW |
| VSG 3: Wind power/Storage | 14 kW/8 kW |

© 2018 by the authors. Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license (http://creativecommons.org/licenses/by/4.0/).

## Share and Cite

MDPI and ACS Style

Hu, P.; Chen, H.; Cao, K.; Hu, Y.; Kai, D.; Chen, L.; Wang, Y. Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation. Energies 2018, 11, 2788. https://doi.org/10.3390/en11102788

AMA Style

Hu P, Chen H, Cao K, Hu Y, Kai D, Chen L, Wang Y. Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation. Energies. 2018; 11(10):2788. https://doi.org/10.3390/en11102788

Chicago/Turabian Style

Hu, Pan, Hongkun Chen, Kan Cao, Yuchuan Hu, Ding Kai, Lei Chen, and Yi Wang. 2018. "Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation" Energies 11, no. 10: 2788. https://doi.org/10.3390/en11102788

APA Style

Hu, P., Chen, H., Cao, K., Hu, Y., Kai, D., Chen, L., & Wang, Y. (2018). Coordinated Control of Multiple Virtual Synchronous Generators in Mitigating Power Oscillation. Energies, 11(10), 2788. https://doi.org/10.3390/en11102788

Note that from the first issue of 2016, this journal uses article numbers instead of page numbers. See further details here.

## Article Metrics

No

No

### Article Access Statistics

For more information on the journal statistics, click here.

Multiple requests from the same IP address are counted as one view.

Zoom | Orient | As Lines | As Sticks | As Cartoon | As Surface | Previous Scene | Next Scene

Energies, EISSN 1996-1073, Published by MDPI

RSS Content Alert

### Further Information

Article Processing Charges Pay an Invoice Open Access Policy Contact MDPI Jobs at MDPI

### Guidelines

For Authors For Reviewers For Editors For Librarians For Publishers For Societies For Conference Organizers

### MDPI Initiatives

Sciforum MDPI Books Preprints.org Scilit SciProfiles Encyclopedia JAMS Proceedings Series

### Follow MDPI

LinkedIn Facebook X

Subscribe to receive issue release notifications and newsletters from MDPI journals

Accounting and Auditing Acoustics Acta Microbiologica Hellenica Actuators Adhesives Administrative Sciences Adolescents Advances in Respiratory Medicine Aerobiology Aerospace Agriculture AgriEngineering Agrochemicals Agronomy AI AI Chemistry AI for Engineering AI in Education AI in Medicine AI Materials AI Sensors Air Algorithms Allergies Alloys Analog Analytica Analytics Anatomia Anesthesia Research Animals Antibiotics Antibodies Antioxidants Applied Biosciences Applied Mechanics Applied Microbiology Applied Nano Applied Sciences Applied System Innovation AppliedChem AppliedMath AppliedPhys Aquaculture Journal Architecture Arthropoda Arts Astronautics Astronomy Atmosphere Atoms Audiology Research Automation Axioms Bacteria Batteries Behavioral Sciences Beverages Big Data and Cognitive Computing BioChem Bioengineering Biologics Biology Biology and Life Sciences Forum Biomass Biomechanics BioMed Biomedicines BioMedInformatics Biomimetics Biomolecules Biophysica Bioresources and Bioproducts Biosensors Biosphere BioTech Birds Blockchains Brain Sciences Buildings Businesses C Cancers Cardiogenetics Cardiovascular Medicine Catalysts Cells Ceramics Challenges ChemEngineering Chemistry Chemistry Proceedings Chemosensors Children Chips CivilEng Clean Technologies Climate Clinical and Translational Neuroscience Clinical Bioenergetics Clinics and Practice Clocks & Sleep Coasts Coatings Colloids and Interfaces Colorants Commodities Complexities Complications Compounds Computation Computer Sciences & Mathematics Forum Computers Condensed Matter Conservation Construction Materials Corrosion and Materials Degradation Cosmetics COVID Craniomaxillofacial Trauma & Reconstruction Crops Cryo Cryptography Crystals Culture Current Issues in Molecular Biology Current Oncology Dairy Data Dentistry Journal Dermato Dermatopathology Designs Diabetology Diagnostics Dietetics Digital Disabilities Diseases Diversity DNA Drones Drugs and Drug Candidates Dynamics Earth Ecologies Econometrics Economies Education Sciences Electricity Electrochem Electronic Materials Electronics Emergency Care and Medicine Encyclopedia Endocrines Energies Energy Storage and Applications Eng Engineering Proceedings Entropic and Disordered Matter Entropy Environmental and Earth Sciences Proceedings Environmental Remediation Environments Epidemiologia Epigenomes European Burn Journal European Journal of Investigation in Health, Psychology and Education Family Sciences Fermentation Fibers FinTech Fire Fishes Fluids Foods Forecasting Forensic Sciences Forests Fossil Studies Foundations Fractal and Fractional Fuels Future Future Internet Future Pharmacology Future Transportation Galaxies Games Gases Gastroenterology Insights Gastrointestinal Disorders Gastronomy Gels Genealogy Genes Geographies GeoHazards Geomatics Geometry Geosciences Geotechnics Geriatrics Germs Glacies Gout, Urate, and Crystal Deposition Disease Grasses Green Green Health Hardware Healthcare Hearts Hemato Hematology Reports Heritage Histories Horticulturae Hospitals Humanities Humans Hydrobiology Hydrogen Hydrology Hydropower Hygiene Immuno Industries Infectious Disease Reports Informatics Information Infrastructures Inorganics Insects Instruments Intelligent Infrastructure and Construction International Journal of Cognitive Sciences International Journal of Environmental Medicine International Journal of Environmental Research and Public Health International Journal of Financial Studies International Journal of Molecular Sciences International Journal of Neonatal Screening International Journal of Orofacial Myology and Myofunctional Therapy International Journal of Plant Biology International Journal of Topology International Journal of Translational Medicine International Journal of Turbomachinery, Propulsion and Power International Medical Education Inventions IoT ISPRS International Journal of Geo-Information J Journal of Aesthetic Medicine Journal of Ageing and Longevity Journal of CardioRenal Medicine Journal of Cardiovascular Development and Disease Journal of Clinical & Translational Ophthalmology Journal of Clinical Medicine Journal of Composites Science Journal of Cybersecurity and Privacy Journal of Dementia and Alzheimer's Disease Journal of Developmental Biology Journal of Experimental and Theoretical Analyses Journal of Eye Movement Research Journal of Functional Biomaterials Journal of Functional Morphology and Kinesiology Journal of Fungi Journal of Genome Biotechnology and Genetics Journal of Gerontology and Geriatrics Journal of Imaging Journal of Innovation Journal of Intelligence Journal of Interdisciplinary Research Applied to Medicine Journal of Low Power Electronics and Applications Journal of Manufacturing and Materials Processing Journal of Marine Science and Engineering Journal of Market Access & Health Policy Journal of Mind and Medical Sciences Journal of Molecular Pathology Journal of Nanotheranostics Journal of Nuclear Engineering Journal of Otorhinolaryngology, Hearing and Balance Medicine Journal of Parks Journal of Personalized Medicine Journal of Pharmaceutical and BioTech Industry Journal of Phytomedicine Journal of Respiration Journal of Risk and Financial Management Journal of Sensor and Actuator Networks Journal of Superintelligence Journal of the American Podiatric Medical Association Journal of the Oman Medical Association Journal of Theoretical and Applied Electronic Commerce Research Journal of Vascular Diseases Journal of Xenobiotics Journal of Zoological and Botanical Gardens Journalism and Media Kidney and Dialysis Kinases and Phosphatases Knowledge LabMed Laboratories Land Languages Laws Life Lights Limnological Review Lipidology Liquids Literature Livers Logics Logistics Low-Altitude Economy Lubricants Lymphatics Machine Learning and Knowledge Extraction Machines Macromol Magnetism Magnetochemistry Marine Drugs Materials Materials Proceedings Mathematical and Computational Applications Mathematics Medical Sciences Medical Sciences Forum Medicina Medicines Membranes Merits Metabolites Metals Meteorology Methane Methods and Protocols Metrics Metrology Micro Microbiology Research Microelectronics Micromachines Microorganisms Microplastics Microwave Minerals Mining Modelling Modern Mathematical Physics Molbank Molecules Multimedia Multimodal Technologies and Interaction Muscles Nanoenergy Advances Nanomanufacturing Nanomaterials NDT Network Neuroglia Neuroimaging Neurology International NeuroSci Nitrogen Non-Coding RNA Nursing Reports Nutraceuticals Nutrients Obesities Occupational Health Oceans Onco Optics Oral Organics Organoids Osteology Oxygen Pandemics Parasitologia Particles Pathogens Pathophysiology Peace Studies Pediatric Reports Pets Pharmaceuticals Pharmaceutics Pharmacoepidemiology Pharmacy Philosophies Photochem Photonics Phycology Physchem Physical Sciences Forum Physics Physiologia Plants Plasma Platforms Pollutants Polymers Polysaccharides Populations Poultry Powders Precision Oncology Primary and Hospital Care Proceedings Processes Prosthesis Proteomes Psychiatry International Psychoactives Psychology International Publications Purification Quantum Beam Science Quantum Reports Quaternary Radiation Reactions Real Estate Receptors Recycling Regional Science and Environmental Economics Religions Remote Sensing Reports Reproductive Medicine Resources Rheumato Risks Robotics Romanian Journal of Preventive Medicine Ruminants Safety Sci Scientia Pharmaceutica Sclerosis Seeds Semiconductors and Heterogeneous Integration Sensors Separations Sexes Signals Sinusitis Smart Cities Social Sciences Société Internationale d’Urologie Journal Societies Software Soil Systems Solar Solids Spectroscopy Journal Sports Standards Stats Stratigraphy and Sedimentology Stresses Surfaces Surgeries Surgical Techniques Development Sustainability Sustainable Chemistry Swiss Archives of Neurology, Psychiatry and Psychotherapy Symmetry SynBio Systems Targets Taxonomy Technologies Telecom Textiles Thalassemia Reports Theoretical and Applied Ergonomics Therapeutics Thermo Time and Space Tomography Tourism and Hospitality Toxics Toxins Transplantology Trauma Care Trends in Higher Education Trends in Public Health Tropical Medicine and Infectious Disease Universe Urban Science Uro Vaccines Vehicles Venereology Veterinary Sciences Vibration Virtual Worlds Viruses Vision Waste Water Wild Wind Women World World Electric Vehicle Journal Youth Zoonotic Diseases Subscribe

© 1996-2026 MDPI (Basel, Switzerland) unless otherwise stated

Disclaimer

Terms and Conditions Privacy Policy

We use cookies on our website to ensure you get the best experience. Read more about our cookies here.

Accept

