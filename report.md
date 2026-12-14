# Falsification of Lunar Lander

**Authors:** Gabriele Pasqualele, Anna Guccione

**Last edit:** December 14, 2026

## Introduction

Reinforcement learning (RL) involves training an agent to take actions in a dynamic environment in order to maximize a reward signal. The tricky part in building this type of system is the design of a proper reward function, that is supposed to favor "good behaviour".

![rl_cycle.png](images/diagrams/rl_cycle.png)

One of the most famous toy environments for playing with RL is Lunar Lander, available on [Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/), where a little rocket has to learn how to land properly on the moon, with 2 flags delimiting a sort of goal area, called the landing pad. The "good behaviour" that is rewarded can be summarized as "landing on the pad". The agent will obtain a higher score for landing even near the flags and a punishment for "bad behaviors", such as crashing or drifting away. 

However, the reward score that the agent sees is just a number, which ultimately hides any reason behind it. The designer of an RL system therefore has limited control over what is actually learned and what is avoided. Many wrong behaviours can appear as good scores. That's where **falsification** comes in handy.

Falsification is a technique where the designer of an AI system can define, using formal methods, what these "good behaviours" or "bad behaviors" are, explicitly as specifications. The verification tools can then simulate the agent on many different adversary environments and check statistically when these specifications are violated. The tool chosen for this project was the Python library [PSY-TaLiRo](https://psy-taliro.readthedocs.io/latest/).

PSY-TaLiRo allows agent testing by searching with an optimizer for a counterexample that falsifies the properties given at configuration. Since the Lunar Lander is a continuous problem and the agent is an RL system, the logic chosen for writing the specifications is STL (Signal Temporal Logic), which allows for more complex definition of conditions using real time intervals.

The verifier then, for each specification, modifies the environmental parameters (which and how much depends on the optimizer chosen) and checks the trace (the sequence of states) of the agent. The output of this verification is the robustness: a measure of "how much" the specification was violated or respected. A negative value means a counterexample was found.

The aim of this project was, therefore, to falsify a Lunar Lander agent in order to see which types of "bad behaviours" were learned in the training process. The work was structured into multiple phases:

* configuration of the Lunar Lander environment;
* training of two Lunar Lander agents, using different seeds;
* formulation of the STL specifications;
* falsification of the agent;
* fine-tuning based on the counterexamples found;
* analysis of the results.

## Lunar Lander

### The environment

The Lunar Lander environment is a bi-dimensional space, where the terrain is formed of randomly generated hills and it presents a landing pad in the center surrounded by two flags. The pad is always at coordinates (0, 0) with 0.4 width. The agent spawns in the coordinate (0, 1.5), which is on the top center.

The environment is characterised by different properties, such as gravity, wind power, turbulence and initial force.

<u>Forse da aggiungere i valori di default di queste proprietà</u>

### The agent

#### Action space

The environment can be configured either in discrete or continuous mode, which determines the action space. In this project the continuous mode was selected, which allows the agent to regulate the power of the engine. 

The **action** is modeled as a vector of 2 values in $[-1, 1]$.

* **main engine**: if $\leq 0$ it's turned off, otherwise it turns it on.
* **lateral motors**: if $\leq -0.5$ turns on the left one, if $\geq 0.5$ turns on the right one, otherwise it's off.

Once the agent has selected the action, the environment takes it as input and returns an observation. 

#### Observation space

To decide which action to take, the agent gets as input the **observation**, which is composed of 8 quantities:

* `x`, `y`, `vx`, `vy`, `angle`, `angular_velocity`: the coordinates, velocity and angle properties of the lunar lander module;
* `left leg`, `right leg`: boolean values that indicate the contact of each leg with the terrain.

#### States

As a modelling decision for the design of the specifications, in this project the **state** of the agent is not only composed of the observations, but also of two additional quantities:

*  `ax`, `ay`: the acceleration in both directions, computed using `vx`, `vy` and the time step.

#### Trace

The **trace** was defined as a python class and is characterised by the **sequence of timestamps and states**. It also memorises the actions taken, the reward and the final outcome of the agent.

#### Final outcomes

It was decided to classify the final outcome of the trace to better understand the ending of the simulations. There are 5 options.

* `LANDED_IN`: the lander landed between the flags, so `abs(x)` $< 0.2$
* `LANDED_OUT`: the lander landed out of the flags.
* `CRASH`: the lander's body touched the ground, which is checked by `reward` $\leq -100$
* `DRIFT_AWAY`: the lander flew out of the screen, if `x` $< 1.0$
* `HOVERING`: the lander was still floating, after the time limit.

## Training

The algorithm chosen for the agent is a Neural Network trained with the PPO algorithm, using `stable_baseline3`.

Two agents were trained, using two different training seeds (`1` and `2`). This choice was made to understand how much the falsification of the specifications was related to random chance in training, and how much instead it was caused by actual difficult environments.

### Reward function

The **reward function** used was the standard from `LunarLander-v3`, which is calculated directly from the environment considering these characteristics of the lander:

* Shaping → reward for being close to the pad, being slow and straight; penality otherwise.
* Legs → reward for each leg touching the ground.
* Fuel → higher penality for main engine usage.
* Ending → large penality for crashing or drifting away; large reward for landing.

### Configuration

For the training, it was decided to fix the environmental parameters to 0, and gravity as −10. 

In the first experiments, the initial push was kept as the default, that is a random push in a random direction. This showed a better performing agent that was more difficult to falsify.

However, it was then chosen to fix the initial force to 0. Even if this determined less performing agents during falsification, it seemed to be a more consistent choice with the assignement. In fact, this way, the agent is trained in a perfect and simple environment, without perturbation and needs to prove its value in the perturbed environment.

## Specifications

It was decided to define 9 properties to be satisfied by the lander.

* **Landing Time:** The lander needs to land within a certain time limit on the terrain and remain landed. The velocity constraint was added to discard the cases where the agent is crashing.
* **Landing Place:** The lander can only land between the flags.
* **Landing Flat:** If the lander is close to the terrain, it must not exceed a maximum inclination. 
* **Landing Soft:** If the lander is close to the terrain, it must not exceed a maximum vertical acceleration.
* **Landing Slow:** If the lander is close to the terrain, it must not exceed a maximum vertical velocity.
* **Stable tilt:** While flying, if a certain inclination is reached, it must recover within a certain time limit.
* **Max tilt:** The lander must never exceed a certain inclination.
* **Max acceleration:** Eventually, regardless of the initial push, it must not exceed a certain acceleration.
* **Stay in area:** The lander must never drift away.

More formally, the specifications were defined in STL as follows.

| ID   | Name          | STL formula                                                  |
| ---- | ------------- | ------------------------------------------------------------ |
| 0    | LANDING_TIME  | $F_{[0,9.7]}\, G\, (c_L \wedge c_R \wedge \lvert v_y \rvert < 0.1)$ |
| 1    | LANDING_PLACE | $G\, ((c_L \wedge c_R) \rightarrow \lvert x \rvert < 0.2)$   |
| 2    | LANDING_FLAT  | $G\, (y < 0.2 \rightarrow \lvert \theta \rvert < 0.39)$      |
| 3    | LANDING_SOFT  | $G\, (y < 0.2 \rightarrow a_y < 6.7)$                        |
| 4    | LANDING_SLOW  | $G\, (y < 0.2 \rightarrow \lvert v_y \rvert < 0.42)$         |
| 5    | STABLE_TILT   | $G\, ((y > 0.2 \wedge \lvert \theta \rvert > 0.15) \rightarrow F_{[0,1.5]}\, \lvert \theta \rvert < 0.15)$ |
| 6    | MAX_TILT      | $G\, (\lvert \theta \rvert < 0.39)$                          |
| 7    | MAX_ACC       | $F_{[0,1]}\, G\, (y > 0.1 \rightarrow (\lvert a_x \rvert < 1.12 \wedge \lvert a_y \rvert < 1.70))$ |
| 8    | STAY_IN_AREA  | $G\, (\lvert x \rvert < 0.9)$                                |

$c_L, c_R$: leg contact (true when `left_leg`/`right_leg` > 0.5); $\theta$: angle; time in seconds; $G$ without interval = over the whole episode.

##### Calibration

The threshold quantities for the specification were calibrated by observing the behaviour of the agent in standard conditions. Computationally this was accomplished by looking at the worst case, the 90-th percentile over 500 different simulation, and multiplying it by a margin of 1.5.

##### Nominal conditions

Furthermore, to check if the specifications were too strict or too loose, the agents were tested on nominal conditions to verify the specifications. The results demonstrated a complete pass by agent 1, with very few examples for agent 2.

| Specification   | Agent 1 | Agent 2 |
| --------------- | ------: | ------: |
| 0 LANDING TIME  |   0/500 |   3/500 |
| 1 LANDING PLACE |   0/500 |  11/500 |
| 2 LANDING FLAT  |   0/500 |   3/500 |
| 3 LANDING SOFT  |   0/500 |   4/500 |
| 4 LANDING SLOW  |   0/500 |   0/500 |
| 5 STABLE TILT   |   0/500 |   0/500 |
| 6 MAX TILT      |   0/500 |   3/500 |
| 7 MAX ACC       |   0/500 |   0/500 |
| 8 STAY IN AREA  |   0/500 |   0/500 |

## Falsification

The specifications were fed into PSY-TaLiRo, in order to obtain counterexamples that falsified them. 

##### Setup

Firstly, an episode was wrapped as a blackbox: the function takes as input the agent and the perturbed environmental paramenters, and outputs the trace of simulated agent on the environment.

The search space for the environmental parameters was defined as:

* gravity $[-11.9, -5]$, 
* wind power $[0, 10]$, 
* turbulence power $[0, 2]$
* initial push $(f_x, f_y) \in [-300, 300]^2$.

The environment seed was always fixed, so that every simulation was deterministic. The time limit for the simulation was 20 seconds, corresponding to 1000 steps of 1/50 s each.

The robustness of the specification is then computed by PSY-TaLiRo using RTAMT. A negative value represented a falsified specification. The module depends on the difference of the actual states values with respect to the threshold quantities.

As optimizers for the minimisation of the robustness over the search space, Dual Annealing and Random Sampling were tested and compared. Both used a budget of 100 iterations over 2 runs and 6 optimizer random seeds.

Each evaluation is then saved as a `.csv` file.

##### Leg contact bug

During the simulations, many false positives were found for the Landing Time. In fact, by replaying the simulations the lander was landing on the pad within the time limit, but the property was still being considered falsified. Upon further research, it was discovered that a bug in the update of the `right_leg` and `left_leg` boolean values happened when sliding upon the terrain tiles, causing the global property to not be satisfied.

To solve this, these values were overwritten in the trace before feeding them to the blackbox episode, and are read directly from Box2D, such that they represented an actual contact with the terrain.

## Fine-tuning

After the falsification, the counterexamples found by random sampling were collected and used to fine-tune both agents. 

A statistical distribution was computed for them, then during the re-training process, with 50% probability the agent was trained over a simple and standard environment, otherwise an adversarial environment was extracted from the counterexample distribution. A specification is chosen with probability proportional to its number of counterexamples, and the parameters are sampled from its distribution and clipped to the search ranges. 

The process to compute the distributions changed depending on how many counterexamples were found for each specification.

* 30 or more: a multivariate Gaussian, fitted on the counterexamples, to take into account the correlations between parameters.
* Fewer than 30: a counterexample is drawn at random and Gaussian noise (5% of each parameter range) is added.

## Analysis

### Dual annealing VS Random Sampling

Firstly the two optimisers were compared.

In the first graph, for each specification, the number of falsifications over all runs was considered. This showed that the only properties candidates to be robust were Landing Slow and Stay In Area.

This also showed immediately a lower performance of the agent 2 over most specifications, indicating that the training phase is a strong bias for the falsification. The only specification falsified more by agent 1 was Stable Tilt. This could suggest that agent 1 tilts during flying, more than agent 2, and this could be the reason of its success.

Furthermore, there is not much evidence that Dual Annealing finds more falsifications with respect to random sampling. This is also confirmed by the convergence graph, that computes the mean of robustness for all agents and all runs, where the 2 lines almost always overlap. The only exception is Landing Time: this could be because counterexamples were more difficult to find in a smaller region of the search space.


![2_optimizer_comparison_base.png](images/analysis/2_optimizer_comparison_base.png)

![4_convergence.png](images/analysis/4_convergence.png)

### Effect of finetuning

The effect of fine-tuning, as can be seen from the first graph, appears to improve the agent performance only if the agent found a larger number of counter examples. This could be motivated by the fact that, by having less counter examples to be trained on, agent 1 was exposed less to adversary environments or very specific and not telling counterexamples. However, this remains an open question.

![0_counterexamples_per_version.png](images/analysis/0_counterexamples_per_version.png)

This is confirmed by the pie chart, where more bad behaviours were found after fine-tuning for the first agent. On the other hand, agent 2 improved.

![3_final_states.png](images/analysis/3_final_states.png)

The best improvement specifically was found for Max Tilt and Landing Flat specifications.

![1_counterexamples_change.png](images/analysis/1_counterexamples_change.png)

