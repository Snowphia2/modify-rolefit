# Adaptive Control of VSG Inertia Damping Based on MADDPG
URL: https://www.mdpi.com/1996-1073/17/24/6421
Published: 2024-12-20

Adaptive Control of VSG Inertia Damping Based on MADDPG

Next Article in Journal

Continuity Quality of Power Supply in Detectors Powered by Renewable Energy Sources

Next Article in Special Issue

Bi-Level Game Strategy for Virtual Power Plants Based on an Improved Reinforcement Learning Algorithm

Previous Article in Journal

Hydrocarbon Potential Assessment Methods in Complex Fault Zones: A Case Study of the Southern Pinghu Structural Belt, East China Sea

Previous Article in Special Issue

Multi-Objective Coordinated Optimization Method of Active and Reactive Power Considering Power Characteristics of Renewable Energy Converters

Submit to this Journal Review for this Journal Propose a Special Issue

► ▼ Article Menu

## Article Menu

Academic Editor

Related Info Link

More by Authors Links

Article Views

Citations -

Table of Contents

first_page

settings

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

# Adaptive Control of VSG Inertia Damping Based on MADDPG

by

Demu Zhang

1,

Jing Zhang

1,

Yu He

1,*,

Tao Shen

1 and

Xingyan Liu

2

1

College of Electrical Engineering, Guizhou University, Guiyang 550025, China

2

Power Grid Planning and Research Center of Guizhou Power Grid Co., Ltd., Guiyang 550002, China

*

Author to whom correspondence should be addressed.

Energies 2024, 17(24), 6421; https://doi.org/10.3390/en17246421

Submission received: 4 November 2024 / Revised: 18 December 2024 / Accepted: 18 December 2024 / Published: 20 December 2024

(This article belongs to the Special Issue Planning, Operation, and Control of New Power Systems)

Download keyboard_arrow_down

Browse Figures

Figure 1 Topology diagram of the VSG principle. "> Figure 2 Equivalent circuit model. "> Figure 3 Active power response curve ( J varies). "> Figure 4 Active power response curve ( D varies). "> Figure 5 Active and reactive power control loop. "> Figure 6 MADDPG parameters are self-adapting. "> Figure 7 Pre-training active power fluctuation chart. "> Figure 8 Training results chart. "> Figure 9 Case 1 frequency response curve chart. "> Figure 10 Case 1 power response curve chart. "> Figure 11 Case 2 frequency response curve chart. "> Figure 12 J and D variation chart. ">

## Abstract

As renewable energy sources become more integrated into the power grid, traditional virtual synchronous generator (VSG) control strategies have become inadequate for the current low-damping, low-inertia power systems. Therefore, this paper proposes a VSG inertia and damping adaptive control method based on multi-agent deep deterministic policy gradient (MADDPG). The paper first introduces the working principles of virtual synchronous generators and establishes a corresponding VSG model. Based on this model, the influence of variations in virtual inertia (J) and damping (D) coefficients on fluctuations in active power output is examined, defining the action space for J and D. The proposed method is mainly divided into two phases: “centralized training and decentralized execution”. In the centralized training phase, each agent’s critic network shares global observation and action information to guide the actor network in policy optimization. In the decentralized execution phase, agents observe frequency deviations and the rate at which angular frequency changes, using reinforcement learning algorithms to adjust the virtual inertia J and damping coefficient D in real time. Finally, the effectiveness of the proposed MADDPG control strategy is validated through comparison with adaptive control and DDPG control methods.

Keywords:

VSG; multi-agent; deep deterministic policy gradient; frequency control

## 1. Introduction

As the transition to green energy continues to deepen, the proportion of renewable energy sources and power electronic devices in the power system is increasing. Consequently, the disadvantages of low inertia and low damping in the system have become more pronounced [1,2]. The VSG technology, since its inception, has been widely employed to address the issues of low inertia and low damping in renewable energy power systems [3,4]. However, due to the strong intermittency and uncertainty of new energy generation, coupled with its increasing proportion, the parameters of traditional VSG control strategies, which are fixed, may not be suitable for all operational scenarios of renewable energy systems with a high proportion of renewables. Therefore, researching effective adaptive control methods for VSG is crucial for the development of systems with a high proportion of renewable energy [5,6].

Scholars have achieved remarkable results in the research on VSG parameter adaptation. Ref. [7] constructs a VSG control strategy with adaptive droop coefficients that enhance transient stability and frequency support. Additionally, some scholars have divided the oscillation period into four regions based on the active power–frequency curve and have constructed different adaptive control functions to accommodate the distinct power and angle change characteristics of each region [8]. Refs. [9,10] propose an improved virtual inertia-damping adaptive control method that does not rely on phase-locked loops for measurement. This approach helps avoid stability issues in weak grids and enhances the method’s adaptability within the power grid. In Ref. [11], by analyzing the response characteristics of power and angular frequency, and based on the principles of parameter design, scholars have determined the range of parameter action and proposed a dual-adaptive inertia control strategy. Traditional adaptive control strategies are constructed based on the analysis of the variation rules of J and D and are function-based for adaptive adjustment; although this adaptive control design rule is flexible and variable, capable of appropriately adjusting parameters for different operational scenarios, the complexity arises from the multitude of control parameters and their intricate interrelationships. Additionally, the setting of certain parameters necessitates regulatory experience, which leads to difficulties in the design of adaptive control methods. To address this issue, some scholars have explored the use of intelligent algorithms to dynamically improve VSG parameter control, such as the whale optimization algorithm [12], particle swarm optimization [13], and radial basis function neural network algorithms [14]. The methods design adaptive control rules that are flexible and variable, capable of adjusting parameters in real time for VSG control based on target function design. Experience in parameter setting and selection is not required; however, the high degree of uncertainty and intermittency inherent in renewable energy sources makes precise modeling of renewable energy power systems challenging. Yet, the effectiveness of VSG control methods based on intelligent algorithms heavily relies on the accurate modeling of the power system, a dependency that does not align well with the inherent uncertainty of renewable energy systems. Reinforcement learning, on the other hand, does not depend on an exact system model and learns the optimal strategy through interaction with the environment [15,16]. Refs. [17,18] have investigated a novel twin delayed deep deterministic policy gradient (TD3)-based adaptive control strategy for VSG. This strategy is capable of stabilizing and rapidly compensating for uncertainties in the system, effectively enhancing the robustness and interference resistance of the system. Ref. [19] utilizes a DDPG agent to output active power compensation actions. This method is capable of enhancing the control performance of VSG, even under the traditional fixed-parameter control of VSG. In Ref. [20], by employing TD3, the study manages to optimize the reactive power reference for each VSG, minimizing the reactive-power-sharing error and ensuring voltage stability, which is crucial for the reliable operation of power systems. Refs. [21,22] apply reinforcement learning to VSG control strategies, where the former optimizes the maximum frequency deviation and the rate of frequency change using the proposed approach, and the latter applies the proposed method to multi-VSG systems, enhancing the transient stability of the power system and suppressing fault currents. In Ref. [23], an agent-based DDPG algorithm is designed to enable VSG to cooperatively adjust the moment of J and D of the system. In Ref. [24], a novel deep reinforcement learning control strategy is proposed for simultaneously regulating the frequency of parallel VSGs in an isolated microgrid while minimizing their active power sharing errors. The aforementioned references introduce reinforcement learning, where the agent decides the next action based on the current state and updates the strategy based on the reward after executing the action. Through the two stages of offline training and online application, they solve the problems of model dependence and the complexity of design rules. However, when a single agent in reinforcement learning outputs both J and D simultaneously, the computational complexity is high, and the coordination between control parameters is weak. In Ref. [25], the feasibility of integrating multi-agents into virtual power plants was studied. The paper indicates that in a multi-agent environment, the control and operation of virtual synchronous generators still need to be refined. Moreover, the existing research on multi-agents concerning VSGs is mostly reflected in distributed control of multiple VSGs [26,27], and there is still a lack of research on the application of multi-agents in the adaptive output control of a single VSG with multiple parameters.

Building upon this, the present paper proposes a VSG inertia and damping adaptive control method based on MADDPG. This method, through a multi-agent cooperative mechanism, achieves adaptive parameter adjustment of VSG in a multi-agent system, significantly enhancing the dynamic response capability and stability of the power grid. The online learning characteristic of the MADDPG algorithm enables it to effectively train agents and optimize control strategies in the absence of an exact power grid model through experience replay and gradient backpropagation mechanisms. This approach is suitable for addressing the continuous variation issues of frequency and power in VSG control, thereby enhancing the grid’s robustness to active power fluctuations. Through simulation verification in MATLAB/Simulink, the VSG control algorithm based on MADDPG demonstrates its effectiveness in improving the grid’s frequency and active power output, making a significant contribution to the enhancement of power system stability and reliability.

The following Table 1 shows a performance comparison of the various VSG control methods mentioned in this paper. Table 2 below illustrates and explains the variables used in this paper.

## 2. Introduction to the Principles

### 2.1. VSG Overall Topology

VSG technology mimics the active power frequency and reactive power voltage regulation traits of synchronous generators. This compensates for the lack of rotational inertia and damping in power electronic devices, thereby providing crucial support to the system. A VSG system is primarily composed of a main circuit and a control circuit. The main circuit includes distributed power sources, a three-phase inverter, and a filter circuit. For simplified analysis, the distributed power source is represented by an ideal voltage source. The control circuit mainly consists of several components, such as a virtual governor, an excitation controller, and measurement and computation units. The system diagram of the VSG is shown in Figure 1.

The circuit topology and control of the virtual synchronous machine are illustrated in Figure 1. In this setup, Udc represents the DC input power source, where Ls and Rs simulate the stator armature resistance and synchronous inductance of the synchronous generator, respectively. uoa,uob,uoc represent the induced electromotive force of the VSG. ea,eb,ec denote the three-phase output terminal voltage, and ia,ib,ic represent the grid-connected current. This figure illustrates the topology diagram of the VSG principle.

### 2.2. Control Strategies for VSG

VSG control mainly includes active power–frequency controllers and reactive power–voltage controllers. The active power–frequency controller is primarily based on the generator rotor equation, and its formula is as follows:

J d ω d t = 1 ω ( P T − P e ) − D ω − ω 0 .

(1)

where J represents the virtual moment of inertia; D represents the damping coefficient; PT and Pe are the input mechanical power and VSG output power, respectively; ω and ω 0 are the output angular frequency and the rated angular frequency, respectively.

The reactive power–voltage controller is primarily based on the generator rotor equation, and its formula is as follows:

E = ( U s e t − U ) K u + ( Q s e t − Q ) K q + E 0 .

(2)

where Kq and Ku are the reactive power voltage droop coefficient and the voltage regulation coefficient, respectively.

According to Figure 1, the output power of the VSG is calculated as

P e = E U cos ( φ − σ ) Z − U 2 cos φ Z Q = E U sin ( φ − σ ) Z − U 2 sin φ Z .

(3)

where Z represents the impedance of the filter circuit.

The equivalent circuit model of the VSG grid-connected system is shown in Figure 2.

In the equivalent circuit, the resistance and reactance are represented by Rv and Xv, respectively. Since the simulation environment is a high-voltage power grid, the resistance in the circuit is considered negligible, represented by U ≈ E and sin σ = σ . The formula for the active power output of the VSG can be expressed as follows:

P = E U X V sin σ ≈ E U X V σ ,

(4)

By combining Equations (1) and (2), the closed-loop second-order transfer function expression for the VSG active power output loop can be obtained.

G ( s ) = P ( s ) P r e f ( s ) = E U J X V ω 0 s 2 + ( k p + D ω 0 ) X V s + E U

(5)

Based on the previous equation, the natural angular frequency and the damping ratio are determined as follows:

ω n = E U J ω 0 X V ξ = D 2 ω 0 X V J E U + k p 2 X V J ω 0 E U ,

(6)

### 2.3. The Impact of Rotational Inertia and Damping Coefficient on the Dynamic Characteristics of the VSG

According to Equation (1), it can be derived that

Δ ω = P T − P e ω − J d ω d t D = T m − T e − J d ω d t D

(7)

T D = D ω − ω 0

(8)

where Tm, Te, and TD represent the mechanical torque, electromagnetic torque, and damping torque of the synchronous generator, respectively. In the formula, if the value of T m − T e − J d ω d t remains constant, the larger the value of J, the smaller the rate of change in the angular frequency. Based on this principle, the VSG can adjust J and D to change the angular frequency deviation and the rate of change in the angular frequency, thereby achieving control effects.

In the control theory, it is known that the settling time ts and the overshoot percentage σ % are important indicators for measuring the dynamic performance of a system. When the system is underdamped ( 0 < ξ < 1 ), and an error band Δ = 2 % is chosen, then

σ % = e − π ξ 1 − ξ 2 × 100 % t s = 4 ξ ω n ,

(9)

Based on Equations (5), (6), and (9), this paper will further analyze the impact of J and D on the system and construct an appropriate reward function accordingly. The simulations in this paper tested the dynamic response characteristics of the active power output of the VSG under an output power of 6 kW, with different J and D. The simulation results are shown in Figure 3 and Figure 4, and the analysis will help evaluate the impact of these parameters on the system’s dynamic performance.

Based on the simulation results, it can be observed that as the virtual inertia increases and the damping coefficient decreases, the system’s damping ratio declines. This leads to an increase in the frequency peak and a longer settling time, which is detrimental to the stable operation of the power system. As the damping coefficient gradually increases, the system’s damping ratio correspondingly improves, which reduces overshoot and shortens the control time. The overshoot of active power diminishes gradually, whereas the rise time lengthens. This leads to the conclusion that J has a significant impact on the frequency of system oscillations, while D mainly affects the decay rate of these oscillations. Adjusting either J or D individually cannot fully optimize active power, frequency, and the overall system response speed. Therefore, VSG adaptive control needs to manage both J and D simultaneously. A single agent may struggle to manage this complexity, as it must independently handle all parameters and make decisions, potentially leading to inefficiencies. As a result, this paper utilizes the MADDPG algorithm to improve VSG control and seek an optimal control strategy.

To analyze the impact of J and D on system stability, the linearization of Equations (1), (2), and (4) yields the small-signal model of the VSG power controller as follows:

ω ^ = ( P ^ s e t − P ^ e ) / [ ω 0 ( J s + D ) ] σ ^ = ω ^ / s E ^ = ( Q ^ s e t − Q ^ ) K q / [ 2 ( 1 + K u ) ] P ^ e = ( E U σ ^ + U σ σ ^ ) / X V Q ^ = ( U E ^ − E U σ σ ^ ) / X V ,

(10)

Based on Equation (10), the small-signal model of the power controller in the s-domain can be depicted. The active and reactive power control loops of the VSG are shown in Figure 5 as follows:

In the active power control loop, the system calculates the frequency deviation by comparing the set active power with the actual output. It then converts this frequency deviation into angular velocity deviation using inertia and damping elements, along with integrators. The reactive power control loop adjusts the reactive power through a proportional gain. After processing using a low-pass filter, the loop also controls the reactive power output via voltage regulation. Together, these two control loops work in concert to achieve precise control over both the active and reactive power in the power grid.

By approximately decoupling the active power loop from the reactive power loop in the aforementioned figure, the closed-loop characteristic equation for the active power response can be obtained as follows:

1 + G ( s ) H ( s ) = s 2 + D J s + E U J ω 0 X V ,

(11)

## 3. Optimization of VSG Parameters Based on MADDPG

### 3.1. Principles of MADDPG

To eliminate the dependency of controllers on the accuracy of power grid models and past regulatory experience, this paper adopts a VSG parameter of adaptive control strategy based on multi-agent reinforcement learning. Agents learn through interaction with a dynamic environment and by engaging in a process of trial and error. During each training episode, the agent observes the current state of the environment and chooses a suitable action, which then leads to a transition to a new state. The agent receives feedback and evaluates the impact of its actions on state changes, thereby gradually optimizing its policy.

The DDPG algorithm combines policy gradient methods with Q-learning, effectively addressing challenges in high-dimensional continuous action spaces and expanding the application domain of reinforcement learning [28]. In the DDPG algorithm, the policy function is represented by the actor network, while the Q-function is realized by the critic network. These networks update their parameters through continuous interaction with the environment. To enhance training stability, the DDPG algorithm introduces the concept of main and target networks. The main network computes the actions or Q-values at the current time step, while the target network computes the actions and Q-values for the next time step. The parameters of the target network gradually approach those of the main network through a mechanism known as soft updating, with the parameter update formula calculated by Equation (11).

θ ′ = τ θ + ( 1 − τ ) θ ′ ϕ ′ = τ ϕ + ( 1 − τ ) ϕ ′

(12)

where θ ′ , ϕ ′ represent the parameters of the target critic network and the target actor network, respectively. θ and ϕ denote the parameters of the main critic network and the main actor network, respectively.

The output of the primary critic network is the state-action Q-value, and its parameter update objective is to minimize the loss function, with parameters updated using the gradient descent method. The loss function of the primary critic network is calculated using Equation (12), and its gradient can be computed using Equation (13):

L ( θ ) = 1 N ∑ i ( Q θ ( s i , a i ) − y i ) 2

(13)

∇ θ L ( θ ) = 1 N ∑ i 2 ( Q θ ( s i , a i ) − y i ) ∇ θ Q θ s i , a i .

(14)

where N represents the sampled mini-batch size; si, and ai denote the state and action at the current time step; and ∇ θ represents the gradient for the parameters θ . Q θ s i , a i is the Q-value from the primary network at the current time step, and yi is the Q-value estimated via the Bellman equation, which can be calculated using Equation (13):

y i = r ( s i , a i ) + γ Q θ ′ ( s i + 1 , μ ϕ ′ ( s i + 1 ) )

(15)

where r(si,ai) represents the reward at the current time step, and γ is the discount factor. Additionally, Q θ ′ ( s i + 1 , μ ϕ ′ ( s i + 1 ) ) , s i + 1 , and μ ϕ ′ ( s i + 1 ) denote the target network Q-value, state, and action at the next time step, respectively.

The primary actor network functions as the policy network for the agent, generating action commands based on environmental observations. The goal of optimizing the neural network parameters is to maximize the Q-value, which is achieved by updating the parameters through the gradient ascent method. The objective function of the primary actor network can be computed as specified in Equation (15).

J ( ϕ ) = 1 N ∑ i Q ( s i , a i ) | a i = μ ϕ ( s i )

(16)

Its gradient is computed using Equation (16):

∇ ϕ J ( ϕ ) = 1 N ∑ i ∇ a i Q ( s i , a i ) | a i = μ ϕ s i ∇ ϕ μ ϕ s i .

(17)

where μ ϕ ( s i ) represents the action value produced by the primary actor network based on the current state, and ∇ ϕ denotes the gradient for the parameters ϕ .

MADDPG extends the actor–critic framework of DDPG to multi-agent environments. In these environments, the behavior of each agent is influenced not only by the state of the environment but also by the policies of other agents [29]. This interdependence and interaction render the learning and optimization of multi-agent systems complex and challenging. To effectively handle this complexity, MADDPG introduces a “centralized training and decentralized execution” framework. During the training phase, MADDPG utilizes a centralized training approach. Each agent’s critic network relies not only on its own state and actions but also takes into account the joint states and actions of all other agents. Through this centralized critic network, agents are better equipped to capture the complex interactions within the multi-agent system, thereby providing more accurate value estimations.

MADDPG achieves decentralized decision making by implementing an independent actor–critic architecture for each agent. Each agent possesses its own actor and critic networks, enabling it to make decisions based on local observations. This decentralized execution ensures that each agent relies exclusively on its own observational information during operation, thereby enhancing the system’s flexibility and efficiency in practical applications.

The parameter update formulae for each agent’s neural network in MADDPG are essentially identical to those in DDPG. However, due to the incorporation of a centralized critic network that considers not only the agent’s own state and actions but also those of other agents, the equation for computing the Q-value is modified as follows:

Q i j = Q θ j ( x i , a i 1 , … , a i j , … , a i m ) .

(18)

where a i 1 , … , a i j , … , a i S represents the actions of all agents at time i; m denotes the number of agents; and xi is the set of observations from all agents.

x i = s i 1 , … , s i j , … , s i m

(19)

Therefore, with the modification of the Q-value calculation formula, the target functions and gradient calculation formulae for updating the parameters of the critic and actor networks in MADDPG also change accordingly. Under the modified formulae

L ( θ j ) = 1 N ∑ i ( Q θ j ( x i , a i 1 , … , a i j , … , a i m ) − y i ) 2 ∇ θ j L ( θ j ) = 1 N ∑ i 2 ( Q θ j ( x i , a i 1 , … , a i j , … , a i m ) − y i ) ∇ θ j Q θ j ( x i , a i 1 , … , a i j , … , a i m ) J ( ϕ j ) = 1 N ∑ i Q θ j ( x i , a i 1 , … , a i j , … , a i m ) | a i j = μ ϕ j ( s i j ) ∇ ϕ j J ( ϕ j ) = 1 N ∑ i ∇ a j Q θ j ( x i , a i 1 , … , a i j , … , a i m ) | a j = μ ϕ j s i j ∇ ϕ j μ ϕ j s i j i

(20)

where θ j and ϕ j represent the parameters of the critic and actor networks of the agent j, respectively. s i j denotes the observation of the agent j at time step i.

### 3.2. Adaptive Control Strategy Based on MADDPG-VSG

MADDPG is categorized into completely cooperative, mixed-task, and completely competitive categories based on the relationships among agents. In the completely cooperative category, the core idea is that all agents share the same maximization reward as their goal, which is particularly applicable in VSG parameter tuning.

In the VSG parameter optimization based on the DDPG algorithm, the core objective is to train the intelligent agent’s neural network to learn how to adaptively adjust the J and D to achieve frequency control. This process primarily consists of four components: state space, action space, reward function, and neural network architecture.

(1) State Space: The state space encompasses the state information of the power system, including voltage, current, frequency, and other relevant metrics at sampling points. This state information determines the subsequent action. To achieve adaptive tuning of VSG parameters, it is essential to gather information closely related to frequency, frequency variations, and other pertinent factors.

(2) Action Space Design: The DDPG algorithm has been widely applied to solve continuous action problems. In VSG parameter optimization, the J and D are selected as action variables. However, improper settings of VSG parameters may result in issues such as decreased system stability and fluctuations in power output. Therefore, it is necessary to impose restrictions on the action space.

Without considering the output limitation of energy storage, inverters can only operate continuously within a frequency variation range of ±0.5 Hz. At this time, the active power required for frequency regulation by the inverter should be 40–100% of its rated capacity.

0 . 4 Δ P max ω 0 ⋅ Δ ω max ≤ D ≤ Δ T max Δ ω max = Δ P max ω 0 ⋅ Δ ω max

(21)

where Δ P max and Δ ω max represent the maximum active power deviation and the maximum angular frequency deviation of the inverter output, respectively. In this paper, the selected rated capacity is 30 kV·A; therefore, the range of D values is [12.16, 30.4]. Considering the overshoot and adjustment time comprehensively, the damping ratio range is set to [0.7, 1].

D 2 ω 0 2 2 S E ≤ J ≤ D 2 ω 0 1.4 2 S E

(22)

The range of J values can be obtained as [0.03, 0.58].

(3) Reward Function Design: The fundamental concept of reinforcement learning is to identify the optimal policy by maximizing the reward; thus, the quality of the reward function directly impacts the training outcomes. In this paper, the reward function primarily consists of two components.

1. Frequency Deviation

To ensure control effectiveness and minimize the maximum frequency deviation during VSG control, the reward function is defined as follows:

r f = 0 0 < Δ f ≤ 0.005 − λ 1 Δ f 0.005 < Δ f ≤ 0.02 − λ 2 Δ f 0.02 < Δ f ≤ 0.05 − λ 3 Δ f 0.05 < Δ f ≤ 0.08 − λ 4 Δ f 0.08 < Δ f ≤ 0.1 − λ 5 Δ f Δ f > 0.1

(23)

where λ 1 ~ λ 5 is the frequency reward coefficient, and in this paper, it is selected to be 10, 20, 30, 40, and 50.

2. Steady-State Time

To achieve a rapid response time and stable control performance of the VSG, the steady-state time and response time are incorporated as indicators in the VSG reward function.

r k = − 5 ∫ t 0 t f Δ f d t

(24)

By combining the rewards of both indicators, the reward function presented in this paper is defined as follows:

R = r f + r k

(25)

(4) Neural Network Structure

In the design of the VSG controller based on MADDPG, the neural network architecture plays a critical role in deep reinforcement learning. Neural networks can capture complex environmental features and behavioral patterns through hierarchical nonlinear transformations, thereby enhancing the decision-making capabilities of the agent. The neural network architecture proposed in this paper utilizes fully connected layers and the ReLU activation function. The advantage of fully connected layers lies in their generality and strong representational power, as they can effectively learn the high-dimensional mapping relationships between input data and output results. Additionally, the introduction of the ReLU activation function helps mitigate the vanishing gradient problem, improves training efficiency, and increases the likelihood of the network converging to the global optimum. This combination ensures network complexity while enhancing both training stability and performance.

When employing MADDPG to configure the parameters for the VSG, two agents output the J and D to the VSG controller. Each agent observes the environmental state and provides feedback to the other agent through the reward function. This paper introduces a multi-agent reinforcement learning method, based on traditional VSG control, to adaptively adjust the J and D to deal with the complexities and variability of the power system. The improved VSG control block diagram is shown below.

In Figure 6, it is clear that the VSG environment is composed of electromagnetic equations, virtual excitation control, virtual governor control, power calculation, proportional-resonant control, and a pulse-width modulation waveform generator. The VSG environment adjusts its J and D based on the actions selected by the agent through the actor network. These adjustments affect the output of the VSG, which in turn influences the frequency and voltage of the power grid.

The agent observes the rate of change and the angular frequency within the VSG environment. It receives reward signals and assesses the value of these responses through the critic network. Using this information, the agent updates its policy to optimize control actions. The control actions of the agent influence the VSG environment, which then provides feedback to the agent. This feedback allows the agent to adjust its strategy, thus forming a closed-loop control system.

### 3.3. Pre-Training Stage

In deep reinforcement learning, the agent must undergo a pre-training phase characterized by random fluctuations before it can be used effectively. By continuously accumulating experience, the optimal value function Q-network can be developed. Based on this, this paper generates 40 s of random active power fluctuations using white noise and utilizes this dataset for training. The pre-training active power fluctuations are illustrated in Figure 7.

The results of the control performance after iterative training are presented in Figure 8.

Based on the training results, it can be observed that when the agent encounters intermittent active power fluctuations over 80 s, the baseline active power is 10 kW, with an upper and lower fluctuation range of 5 kW, and the maximum frequency deviation is 0.147 Hz.

## 4. Case Study

To verify the theoretical analysis presented earlier, as well as the correctness and superiority of the proposed control method, a VSG grid-connection model was constructed on the MATLAB/Simulink simulation platform for experimental validation [30]. Table 3 presents the parameters of the system settings.

To demonstrate the superiority of the control strategy presented in this paper, the same initial environment is established for the subsequent three control strategies. The maximum deviation from the reference power and the maximum deviation from the set frequency output are utilized as indicators for analyzing oscillation amplitude. Smaller values of these indicators indicate a stronger ability of the strategy to suppress oscillations.

Operating Condition One: The system is configured with an active power of 10 kW, which suddenly drops to 6 kW at 0.5 s, increases to 13 kW at 1 s, and then decreases to 8 kW at 1.6 s. The reactive power remains constant, and the simulation time is set to 2.4 s. The simulation results are presented in Figure 9 and Figure 10 below.

To display the control effect more clearly and intuitively, the control performance in-dicators under different control modes are shown in Table 4.

The results presented in the table indicate that when the active power input increases from 6 kW to 13 kW and then decreases from 13 kW to 8 kW, the MADDPG control strategy yields a smaller maximum frequency deviation compared to the other three control methods. This suggests that this control method has the potential to reduce frequency deviations, thereby minimizing the impact on power equipment and systems and enhancing overall system robustness. When confronted with an increase in active power fluctuations, the MADDPG method demonstrates smaller active power overshoot and shorter settling times compared to the other three control methods, thereby helping to reduce operational risks in the system.

The experimental results demonstrate that the proposed MADDPG control method significantly outperforms other control methods in reducing maximum frequency deviation when resolving active power fluctuations in VSGs. The frequency settling time is comparable to that of the adaptive control and DDPG control methods, indicating that the MADDPG-based VSG parameter optimization method effectively optimizes both the frequency and active response curves, thereby enhancing system robustness.

Operating Condition Two: The simulation grid-connection model is configured to experience a 0.1 Hz frequency fluctuation in the main power grid starting at 1 s and ending at 1.4 s. The total experimental simulation time is set to 2 s. The frequency fluctuation response results of the simulation experiment are presented in Figure 11 and Table 5.

By comparing the frequency response curves in the graph, it is evident that the control method proposed in this study outperforms the DDPG control, adaptive control, and constant J and D control methods in terms of frequency overshoot and settling time when addressing large grid frequency fluctuations.

Taking Case Study 1 as an example, the variation in J and D under the MADDPG control strategy is shown in Figure 12.

As can be seen in Figure 12, by simulating the static stability regulation principle of a SG and using the MADDPG method for adaptive control of J and D, the VSG can significantly adjust in response to changes in observed quantities. This enables the VSG to truly achieve the effect of virtual governor control.

## 5. Conclusions

This paper presents an adaptive control method for VSG parameters based on MADDPG. The proposed method reduces the reliance on past control experience and eliminates the need for repetitive parameter settings in adaptive control. In contrast to intelligent algorithm-based control methods that require precise modeling of the power system, this approach offers the advantage of not needing an accurate system model. The utilization of VSG in lower level control endows the equipment with inertia response and frequency regulation capabilities. The controller employs intelligent agents to monitor frequency deviation and the rate of frequency change and, based on the MADDPG algorithm, outputs J and D values in real time. The simulation experiments yield the following results:

(1)

The analysis examined the impact of J and D on active power. As the damping ratio increases, the system exhibits reduced active power overshoot, faster response speed, and longer control time.

(2)

Compared to traditional constant J and D control, as well as adaptive control methods and DDPG control, the MADDPG control method proposed in this study exhibits smaller frequency amplitudes and shorter settling times when tackling active power fluctuations. This effectively enhances the response curves of active power and frequency compared to traditional methods.

(3)

When confronted with large power grid fluctuations, the frequency deviation produced by the MADDPG control method proposed in this paper is smaller than that of traditional methods, and the return-to-steady time is also shorter.

## Author Contributions

Methodology, D.Z. and Y.H.; Software, D.Z.; Resources, J.Z. and Y.H.; Writing—Original draft, D.Z.; Writing—Review and editing, D.Z., J.Z., Y.H., T.S. and X.L.; Supervision, J.Z. and Y.H.; Project administration, J.Z. and Y.H.; Funding acquisition, J.Z. and Y.H. All authors have read and agreed to the published version of the manuscript.

## Funding

This research was funded by the Science and Technology Foundation of Guizhou Province, grant numbers ([2022] general013, [2022] general014).

## Data Availability Statement

The data are not available to the public.

## Conflicts of Interest

Author Xingyan Liu was employed by the company Power Grid Planning and Research Center of Guizhou Power Grid Co., Ltd. The remaining authors declare that the research was conducted in the absence of any commercial or financial relationships that could be construed as a potential conflict of interest.

## References

1. Liu, J.; Miura, Y.; Bevrani, H.; Ise, T. A Unified Modeling Method of Virtual Synchronous Generator for Multi-Operation-Mode Analyses. IEEE J. Emerg. Sel. Top. Power Electron. 2021, 9, 2394–2409. [Google Scholar] [CrossRef]
2. Wu, Q.H.; Zhang, C.J.; Zhao, X.J.; Lin, H.W.; Zhang, X.Y.; Wang, F.X. Comparative Analysis and Improvement of Generalized Droop Control and Virtual Synchronous Generator for Rate of Change of Frequency Constraint and Transient Power Suppression. Int. J. Circuit Theory Appl. 2024. [Google Scholar] [CrossRef]
3. Chen, Y.; Wang, K.; Tang, H.L.; Qi, Z.Y.; Tang, H.Y. Energy storage quasi-Z source photovoltaic grid-connected virtual impedance VSG control strategy considering secondary frequency regulation. J. Power Electron. 2024. [Google Scholar] [CrossRef]
4. Zhang, Y.; Li, S.C.; Liu, Y.H.; Tang, Z.J.; Luo, B. Unconstrained optimization MPC method for qZSI-VSG grid-connected wind power system. Int. J. Electr. Power Energy Syst. 2024, 162, 110276. [Google Scholar] [CrossRef]
5. Li, K.X.; Wei, Y.Q.; Zhang, J.R. Adaptive Virtual Synchronous Generator Control Strategy Based on Frequency Integral Compensation. Electronics 2024, 13, 4318. [Google Scholar] [CrossRef]
6. Xing, D.F.; Tian, M.X. Analysis and Fuzzy Neural Networks-Based Inertia Coefficient Adjustment Strategy of Power Converters. Concurr. Comput. Pract. Exp. 2024, 37, e8311. [Google Scholar]
7. Liu, J.; Liu, X.Y.; Liu, J.J.; Li, X.J.; Wang, J.S. Adaptive-Droop-Coefficient VSG Control for Cost-Efficient Grid Frequency Support. IEEE Trans. Power Syst. 2024, 39, 6768–6771. [Google Scholar] [CrossRef]
8. Wang, M.J.; Cen, H.L.; Lu, M.; Li, J.B.; Zhao, M.; Li, J.Y. An Adaptive Control Strategy for VSG Parameters With Perturbation Segmentation. Int. J. Circuit Theory Appl. 2024, 52. [Google Scholar] [CrossRef]
9. Gurski, E.; Kuiava, R.; Perez, F.; Benedito, R.; Damm, G. A Novel VSG with Adaptive Virtual Inertia and Adaptive Damping Coefficient to Improve Transient Frequency Response of Microgrids. Energies 2024, 17, 4370. [Google Scholar] [CrossRef]
10. Behera, S.K.; Panda, A.K.; Naik, N. An Adaptive Control Approach for Improved Power Quality and Power Ripple Mitigation in a Self-Synchronized Grid-Tied VSG. IEEE Trans. Ind. Electron. 2024, 1–12. [Google Scholar] [CrossRef]
11. Li, M.Y.; Huang, W.T.; Tai, N.L.; Yang, L.Q.; Duan, D.L.; Ma, Z.J. A Dual-Adaptivity Inertia Control Strategy for Virtual Synchronous Generator. IEEE Trans. Power Syst. 2020, 35, 594–604. [Google Scholar] [CrossRef]
12. Li, L.L.; Li, H.Y.; Tseng, M.L.; Feng, H.; Chiu, A. Renewable Energy System on Frequency Stability Control Strategy Using Virtual Synchronous Generator. Symmetry 2020, 12, 1697. [Google Scholar] [CrossRef]
13. Sun, X.S.; Cai, J.M.; Wang, D.S.; Lin, J.W.; Li, K. Small-disturbance stability analysis and control-parameter optimization of grid-connected virtual synchronous generator. Front. Energy Res. 2024, 12, 1428748. [Google Scholar] [CrossRef]
14. Yao, F.J.; Zhao, J.B.; Li, X.J.; Mao, L.; Qu, K.Q. RBF Neural Network Based Virtual Synchronous Generator Control With Improved Frequency Stability. IEEE Trans. Ind. Inform. 2021, 17, 4014–4024. [Google Scholar] [CrossRef]
15. Chen, P.; Zhao, J.F.; Liu, K.L.; Zhou, J.Y.; Dong, K.; Li, Y.F.; Guo, X.R.; Pan, X. A Review on the Applications of Reinforcement Learning Control for Power Electronic Converters. IEEE Trans. Ind. Appl. 2024, 60, 8430–8450. [Google Scholar] [CrossRef]
16. Egbomwan, O.E.; Liu, S.C.; Chaoui, H. Twin Delayed Deep Deterministic Policy Gradient (TD3) Based Virtual Inertia Control for Inverter-Interfacing DGs in Microgrids. IEEE Syst. J. 2023, 17, 2122–2132. [Google Scholar] [CrossRef]
17. Yang, M.; Wu, X.; Loveth, M.C. A Deep Reinforcement Learning Design for Virtual Synchronous Generators Accommodating Modular Multilevel Converters. Appl. Sci. 2023, 13, 5879. [Google Scholar] [CrossRef]
18. Oboreh-Snapps, O.; She, B.; Fahad, S.; Chen, H.; Kimball, J.; Li, F.; Cui, H.; Bo, R. Virtual Synchronous Generator Control Using Twin Delayed Deep Deterministic Policy Gradient Method. IEEE Trans. Energy Convers. 2024, 39, 214–228. [Google Scholar] [CrossRef]
19. Li, C. Applications of Reinforcement Learning in Three-phase Grid-connected Inverter. In Proceedings of the 2023 IEEE 13th International Conference on CYBER Technology in Automation, Control, and Intelligent Systems (CYBER), Qinhuangdao, China, 11–14 July 2023; pp. 580–585. [Google Scholar]
20. Oboreh-Snapps, O.; A Strathman, S.; Saelens, J.; Fernandes, A.; W Kimball, J. Addressing Reactive Power Sharing in Parallel Inverter Islanded Microgrid Through Deep Reinforcement Learning. In Proceedings of the 2024 IEEE Applied Power Electronics Conference and Exposition (APEC), Long Beach, CA, USA, 25–29 February 2024; pp. 2946–2953. [Google Scholar]
21. Benhmidouch, Z.; Moufid, S.; Ait-Omar, A.; Abbou, A.; Laabassi, H.; Kang, M.; Chatri, C.; Hammou Ou Ali, I.; Bouzekri, H.; Baek, J. A novel reinforcement learning policy optimization based adaptive VSG control technique for improved frequency stabilization in AC microgrids. Electr. Power Syst. Res. 2024, 230, 110269. [Google Scholar] [CrossRef]
22. Chen, L.; Tang, J.G.; Qiao, X.F.; Chen, H.K.; Zhu, J.H.; Jiang, Y.Q.; Zhao, Z.K.; Hu, R.Z.; Deng, X.Y. Investigation on Transient Stability Enhancement of Multi-VSG System Incorporating Resistive SFCLs Based on Deep Reinforcement Learning. IEEE Trans. Ind. Appl. 2024, 60, 1780–1793. [Google Scholar] [CrossRef]
23. Xiong, K.; Hu, W.H.; Zhang, G.Z.; Zhang, Z.Y.; Chen, Z. Deep reinforcement learning based parameter self-tuning control strategy for VSG. Energy Rep. 2022, 8, 219–226. [Google Scholar] [CrossRef]
24. Oboreh-Snapps, O.; Strathman, S.A.; Saelens, J.; Fernandes, A.; Morris, L.; Uddarraju, P.; Kimball, J.W. Simultaneous Frequency Regulation and Active Power Sharing in Islanded Microgrid Using Deep Reinforcement Learning. In Proceedings of the 2024 IEEE Kansas Power and Energy Conference (KPEC), Manhattan, KS, USA, 25–26 April 2024. [Google Scholar]
25. Xie, Y.J.; Zhang, Y.C.; Lee, W.J.; Lin, Z.L.; Shamash, Y.A. Virtual Power Plants for Grid Resilience: A Concise Overview of Research and Applications. IEEE CAA J. Autom. Sin. 2024, 11, 329–343. [Google Scholar] [CrossRef]
26. Yang, Q.F.; Yan, L.F.; Chen, X.; Chen, Y.; Wen, J.Y. A Distributed Dynamic Inertia-Droop Control Strategy Based on Multi-Agent Deep Reinforcement Learning for Multiple Paralleled VSGs. IEEE Trans. Power Syst. 2023, 38, 5598–5612. [Google Scholar] [CrossRef]
27. Hammad, E.; Farraj, A.; Kundur, D. On Effective Virtual Inertia of Storage-Based Distributed Control for Transient Stability. IEEE Trans. Smart Grid 2019, 10, 327–336. [Google Scholar] [CrossRef]
28. Fan, L.; Zhang, J.; He, Y.; Liu, Y.; Hu, T.; Zhang, H. Optimal Scheduling of Microgrid Based on Deep Deterministic Policy Gradient and Transfer Learning. Energies 2021, 14, 584. [Google Scholar] [CrossRef]
29. Wilk, P.; Wang, N.; Li, J. Multi-Agent Reinforcement Learning for Smart Community Energy Management. Energies 2024, 17, 5211. [Google Scholar] [CrossRef]
30. Gong, Z.; Su, Y.F.; Cai, R.B.; Rao, B.; Zhou, J. An adaptive control strategy for vsg based on energy storage capacity optimization of MMC-BESS. Electr. Eng. 2024. [Google Scholar] [CrossRef]

Figure 1. Topology diagram of the VSG principle.

Figure 1. Topology diagram of the VSG principle.

Figure 2. Equivalent circuit model.

Figure 2. Equivalent circuit model.

Figure 3. Active power response curve (J varies).

Figure 3. Active power response curve (J varies).

Figure 4. Active power response curve (D varies).

Figure 4. Active power response curve (D varies).

Figure 5. Active and reactive power control loop.

Figure 5. Active and reactive power control loop.

Figure 6. MADDPG parameters are self-adapting.

Figure 6. MADDPG parameters are self-adapting.

Figure 7. Pre-training active power fluctuation chart.

Figure 7. Pre-training active power fluctuation chart.

Figure 8. Training results chart.

Figure 8. Training results chart.

Figure 9. Case 1 frequency response curve chart.

Figure 9. Case 1 frequency response curve chart.

Figure 10. Case 1 power response curve chart.

Figure 10. Case 1 power response curve chart.

Figure 11. Case 2 frequency response curve chart.

Figure 11. Case 2 frequency response curve chart.

Figure 12. J and D variation chart.

Figure 12. J and D variation chart.

Table 1. Control method difference table.

Table 1. Control method difference table.

| Control Method | Frequency Nadir | Settling Time | Scenario Applicability | Model Dependency | Design Complexity | Synergy | References |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MADDPG | √ | √ | √ | √ | √ | √ | [26,27] |
| DDPG | √ | √ | √ | √ | √ | [21,23] |
| Intelligent algorithm optimization | √ | √ | √ | √ | [12,13] |
| Function-based adaptive control | √ | √ | √ | [6,7,8] |
| Fixed-parameter control | √ | √ | [3] |

Table 2. Symbol description.

Table 2. Symbol description.

| Nomenclature | Nomenclature |
| --- | --- |
| Udc | DC input power source | LS, RS | stator armature resistance |
| RS | synchronous inductance of the synchronous generator | uoa,uob,uoc | induced electromotive force of the VSG |
| ea,eb,ec | three-phase output terminal voltage | ia,ib,ic | grid-connected current |
| J | virtual moment of inertia | D | damping coefficient |
| D | damping coefficient | Pe | VSG output power |
| ω | output angular frequency | ω 0 | rated angular frequency |
| Kq | reactive power voltage droop coefficient | Ku | voltage regulation coefficient |
| Z | impedance of the filter circuit | Tm | mechanical torque |
| Te | electromagnetic torque | TD | damping torque |
| ts | settling time | σ % | overshoot percentage |
| θ ′ | parameters of the target critic network | ϕ ′ | target actor network |
| ∇ θ | gradient for the parameters θ | si | state at the current time step |
| ai | action at the current time step | yi | Q-value estimated via the Bellman equation |
| γ | discount factor | ∇ ϕ | gradient for the parameters ϕ |
| Δ P max | maximum active power deviation | Δ ω max | maximum angular frequency deviation |

Table 3. System parameters.

Table 3. System parameters.

| Parameter | Value | Parameter | Value |
| --- | --- | --- | --- |
| DC voltage | 800 V | Filter capacitor | 30 |
| Line voltage | 310 V | Filter inductor | 3 |
| Rated frequency | 50 | Resistance | 0.1 |

Table 4. Case1 control performance comparison.

Table 4. Case1 control performance comparison.

| t/s | Control Strategy | Frequency Nadir | Settling Time | Overshoot |
| --- | --- | --- | --- | --- |
| 0.5 | MADDPG | 49.938 | 0.406 | 12.40% |
| DDPG | 49.921 | 0.383 | 15.80% |
| adaptive control | 49.913 | 0.260 | 17.40% |
| Constant J and D control | 49.909 | 0.464 | 18.20% |
| 1 | MADDPG | 50.112 | 0.364 | −22.40% |
| DDPG | 50.135 | 0.398 | −27.00% |
| adaptive control | 50.117 | 0.375 | −23.40% |
| Constant J and D control | 50.151 | 0.446 | −30.20% |
| 1.5 | MADDPG | 49.907 | 0.364 | 18.60% |
| DDPG | 49.903 | 0.390 | 19.40% |
| adaptive control | 49.898 | 0.358 | 20.40% |
| Constant J and D control | 49.891 | 0.407 | 21.80% |

Table 5. Case 2 control performance comparison.

Table 5. Case 2 control performance comparison.

| t/s | Control Strategy | Frequency Nadir | Settling Time | Overshoot |
| --- | --- | --- | --- | --- |
| 1 | MADDPG | 50.101 | 0.140 | 0.2% |
| DDPG | 50.110 | 0.295 | 2% |
| adaptive control | 50.102 | 0.197 | 0.4% |
| Constant J and D control | 50.107 | 0.367 | 2.14% |
| 1.4 | MADDPG | 49.998 | 0.172 | −0.4% |
| DDPG | 49.989 | 0.187 | −2.2% |
| adaptive control | 49.993 | 0.272 | −1.4% |
| Constant J and D control | 49.987 | 0.384 | −2.6% |

Disclaimer/Publisher’s Note: The statements, opinions and data contained in all publications are solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting from any ideas, methods, instructions or products referred to in the content.

© 2024 by the authors. Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license (https://creativecommons.org/licenses/by/4.0/).

## Share and Cite

MDPI and ACS Style

Zhang, D.; Zhang, J.; He, Y.; Shen, T.; Liu, X. Adaptive Control of VSG Inertia Damping Based on MADDPG. Energies 2024, 17, 6421. https://doi.org/10.3390/en17246421

AMA Style

Zhang D, Zhang J, He Y, Shen T, Liu X. Adaptive Control of VSG Inertia Damping Based on MADDPG. Energies. 2024; 17(24):6421. https://doi.org/10.3390/en17246421

Chicago/Turabian Style

Zhang, Demu, Jing Zhang, Yu He, Tao Shen, and Xingyan Liu. 2024. "Adaptive Control of VSG Inertia Damping Based on MADDPG" Energies 17, no. 24: 6421. https://doi.org/10.3390/en17246421

APA Style

Zhang, D., Zhang, J., He, Y., Shen, T., & Liu, X. (2024). Adaptive Control of VSG Inertia Damping Based on MADDPG. Energies, 17(24), 6421. https://doi.org/10.3390/en17246421

Note that from the first issue of 2016, this journal uses article numbers instead of page numbers. See further details here.

## Article Metrics

No

No

### Article Access Statistics

For more information on the journal statistics, click here.

Multiple requests from the same IP address are counted as one view.

Zoom | Orient | As Lines | As Sticks | As Cartoon | As Surface | Previous Scene | Next Scene

Energies, EISSN 1996-1073, Published by MDPI

### Further Information

### Guidelines

### MDPI Initiatives

### Follow MDPI

Subscribe to receive issue release notifications and newsletters from MDPI journals

Accounting and Auditing Acoustics Acta Microbiologica Hellenica Actuators Adhesives Administrative Sciences Adolescents Advances in Respiratory Medicine Aerobiology Aerospace Agriculture AgriEngineering Agrochemicals Agronomy AI AI Chemistry AI for Engineering AI in Education AI in Medicine AI Materials AI Sensors Air Algorithms Allergies Alloys Analog Analytica Analytics Anatomia Anesthesia Research Animals Antibiotics Antibodies Antioxidants Applied Biosciences Applied Mechanics Applied Microbiology Applied Nano Applied Sciences Applied System Innovation AppliedChem AppliedMath AppliedPhys Aquaculture Journal Architecture Arthropoda Arts Astronautics Astronomy Atmosphere Atoms Audiology Research Automation Axioms Bacteria Batteries Behavioral Sciences Beverages Big Data and Cognitive Computing BioChem Bioengineering Biologics Biology Biology and Life Sciences Forum Biomass Biomechanics BioMed Biomedicines BioMedInformatics Biomimetics Biomolecules Biophysica Bioresources and Bioproducts Biosensors Biosphere BioTech Birds Blockchains Brain Sciences Buildings Businesses C Cancers Cardiogenetics Cardiovascular Medicine Catalysts Cells Ceramics Challenges ChemEngineering Chemistry Chemistry Proceedings Chemosensors Children Chips CivilEng Clean Technologies Climate Clinical and Translational Neuroscience Clinical Bioenergetics Clinics and Practice Clocks & Sleep Coasts Coatings Colloids and Interfaces Colorants Commodities Complexities Complications Compounds Computation Computer Sciences & Mathematics Forum Computers Condensed Matter Conservation Construction Materials Corrosion and Materials Degradation Cosmetics COVID Craniomaxillofacial Trauma & Reconstruction Crops Cryo Cryptography Crystals Culture Current Issues in Molecular Biology Current Oncology Dairy Data Dentistry Journal Dermato Dermatopathology Designs Diabetology Diagnostics Dietetics Digital Digital Health and Innovation Disabilities Diseases Diversity DNA Drones Drugs and Drug Candidates Dynamics Earth Ecologies Econometrics Economies Education Sciences Electricity Electrochem Electronic Materials Electronics Emergency Care and Medicine Encyclopedia Endocrines Energies Energy Storage and Applications Eng Engineering Proceedings Entropic and Disordered Matter Entropy Environmental and Earth Sciences Proceedings Environmental Remediation Environments Epidemiologia Epigenomes European Burn Journal European Journal of Investigation in Health, Psychology and Education Family Sciences Fermentation Fibers FinTech Fire Fishes Fluids Foods Forecasting Forensic Sciences Forests Fossil Studies Foundations Fractal and Fractional Fuels Future Future Internet Future Pharmacology Future Transportation Galaxies Games Gases Gastroenterology Insights Gastrointestinal Disorders Gastronomy Gels Genealogy Genes Geographies GeoHazards Geomatics Geometry Geosciences Geotechnics Geriatrics Germs Glacies Gout, Urate, and Crystal Deposition Disease Grasses Green Green Health Hardware Healthcare Hearts Hemato Hematology Reports Heritage Histories Horticulturae Hospitals Humanities Humans Hydrobiology Hydrogen Hydrology Hydropower Hygiene Immuno Industries Infectious Disease Reports Inflammation Journal Informatics Information Infrastructures Inorganics Insects Instruments Intelligent Infrastructure and Construction International Journal of Cognitive Sciences International Journal of Environmental Medicine International Journal of Environmental Research and Public Health International Journal of Financial Studies International Journal of Medical Devices International Journal of Molecular Sciences International Journal of Neonatal Screening International Journal of Orofacial Myology and Myofunctional Therapy International Journal of Plant Biology International Journal of Topology International Journal of Translational Medicine International Journal of Turbomachinery, Propulsion and Power International Medical Education Inventions IoT ISPRS International Journal of Geo-Information J Journal of Aesthetic Medicine Journal of Ageing and Longevity Journal of CardioRenal Medicine Journal of Cardiovascular Development and Disease Journal of Clinical & Translational Ophthalmology Journal of Clinical Medicine Journal of Composites Science Journal of Cybersecurity and Privacy Journal of Dementia and Alzheimer's Disease Journal of Developmental Biology Journal of Experimental and Theoretical Analyses Journal of Eye Movement Research Journal of Functional Biomaterials Journal of Functional Morphology and Kinesiology Journal of Fungi Journal of Genome Biotechnology and Genetics Journal of Gerontology and Geriatrics Journal of Imaging Journal of Innovation Journal of Intelligence Journal of Interdisciplinary Research Applied to Medicine Journal of Low Power Electronics and Applications Journal of Manufacturing and Materials Processing Journal of Marine Science and Engineering Journal of Market Access & Health Policy Journal of Mind and Medical Sciences Journal of Molecular Pathology Journal of Nanotheranostics Journal of Nuclear Engineering Journal of Otorhinolaryngology, Hearing and Balance Medicine Journal of Parks Journal of Personalized Medicine Journal of Pharmaceutical and BioTech Industry Journal of Phytomedicine Journal of Respiration Journal of Risk and Financial Management Journal of Sensor and Actuator Networks Journal of Superintelligence Journal of the American Podiatric Medical Association Journal of the Oman Medical Association Journal of Theoretical and Applied Electronic Commerce Research Journal of Vascular Diseases Journal of Xenobiotics Journal of Zoological and Botanical Gardens Journalism and Media Kidney and Dialysis Kinases and Phosphatases Knowledge LabMed Laboratories Land Languages Laws Life Lights Limnological Review Lipidology Liquids Literature Livers Logics Logistics Low-Altitude Economy Lubricants Lymphatics Machine Learning and Knowledge Extraction Machines Macromol Magnetism Magnetochemistry Marine Drugs Materials Materials Proceedings Mathematical and Computational Applications Mathematics Medical Sciences Medical Sciences Forum Medicina Medicines Membranes Merits Metabolites Metals Meteorology Methane Methods and Protocols Metrics Metrology Micro Microbiology Research Microelectronics Micromachines Microorganisms Microplastics Microwave Minerals Mining Modelling Modern Mathematical Physics Molbank Molecules Multimedia Multimodal Technologies and Interaction Muscles Nanoenergy Advances Nanomanufacturing Nanomaterials NDT Network Neuroglia Neuroimaging Neurology International NeuroSci Nitrogen Non-Coding RNA Nursing Reports Nutraceuticals Nutrients Obesities Occupational Health Oceans Onco Optics Oral Organics Organoids Osteology Oxygen Pandemics Parasitologia Particles Pathogens Pathophysiology Peace Studies Pediatric Reports Pets Pharmaceuticals Pharmaceutics Pharmacoepidemiology Pharmacy Philosophies Photochem Photonics Phycology Physchem Physical Sciences Forum Physics Physiologia Plants Plasma Platforms Pollutants Polymers Polysaccharides Populations Poultry Powders Precision Oncology Primary and Hospital Care Proceedings Processes Prosthesis Proteomes Psychiatry International Psychoactives Psychology International Publications Purification Quantum Beam Science Quantum Reports Quaternary Radiation Reactions Real Estate Receptors Recycling Regional Science and Environmental Economics Religions Remote Sensing Reports Reproductive Medicine Resources Rheumato Risks Robotics Romanian Journal of Preventive Medicine Ruminants Safety Sci Scientia Pharmaceutica Sclerosis Seeds Semiconductors and Heterogeneous Integration Sensors Separations Sexes Signals Sinusitis Smart Cities Social Sciences Société Internationale d’Urologie Journal Societies Software Soil Systems Solar Solids Spectroscopy Journal Sports Standards Stats Stratigraphy and Sedimentology Stresses Surfaces Surgeries Surgical Techniques Development Sustainability Sustainable Chemistry Swiss Archives of Neurology, Psychiatry and Psychotherapy Symmetry SynBio Systems Targets Taxonomy Technologies Telecom Textiles Thalassemia Reports Theoretical and Applied Ergonomics Therapeutics Thermo Time and Space Tomography Tourism and Hospitality Toxics Toxins Transplantology Trauma Care Trends in Higher Education Trends in Public Health Tropical Medicine and Infectious Disease Universe Urban Science Uro Vaccines Vehicles Venereology Veterinary Sciences Vibrati

# Transient Stability Preventive Control via Tuning the Parameters of Virtual Synchronous Generators (Conference) | OSTI.GOV
URL: https://www.osti.gov/biblio/1971355
Published: 2023-07-20
Author: Huang, Xiaoge

Transient Stability Preventive Control via Tuning the Parameters of Virtual Synchronous Generators (Conference) | OSTI.GOV

Skip to main content

# Transient Stability Preventive Control via Tuning the Parameters of Virtual Synchronous Generators

Conference · 20 July 2023

DOI: https://doi.org/10.1109/PESGM52003.2023.10253193· OSTI ID:1971355

Huang, Xiaoge [1];

Gwak, Joon-Young [2];

Yu, Lei [2];

Zhang, Ziang [2];

---

1. Binghamton Univ., NY (United States); Binghamton University
2. Binghamton Univ., NY (United States)
3. Oklahoma State Univ., Stillwater, OK (United States)

+ Show Author Affiliations

This paper presents an optimal preventive control (OPC) method to improve the power system transient stability via tuning the transient parameter of virtual synchronous generators. The novelty of this work is that we formulate the preventive control as an optimization problem so that inverter parameters can be adjusted at the pre-contingency stage. A reinforcement learning (RL)-driven method is proposed to solve the OPC problem with the fault energy-based reward function. An ANDES-based RL environment is also developed. Versatile functions included in the proposed environment have been presented in this paper. The proposed OPC formulation, the RL-driven method, and the fault energy-based reward function are verified on several standard test systems.

🛈

OSTI does not have a digital full text copy available. For more information, please see document availability, search WorldCat, or search Google Scholar.

Cite

---

## Similar Records

Transient Stability Preventive Control via Tuning the Parameters of Virtual Synchronous Generators

Conference · 2023 · OSTI ID:1983623

---

Transient Stability Enhancement via a Scalable RL Method with VSG Parameter Tuning

Conference · 2024 · OSTI ID:2369455

---

Safe Reinforcement Learning-Based Transient Stability Control for Islanded Microgrids With Topology Reconfiguration

Journal Article · 2025 · IEEE Transactions on Smart Grid · OSTI ID:2574769

## Related Subjects
