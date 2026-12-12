# The brain

Every grazer, predator and human has its own small network. The code is the same for all. Humans have
64 hidden neurons, animals 32. Code: `tinyearth/brain/`. Nothing here has been run or calibrated yet.

## Thinking (`network.py`)

A neuron mixes what it was with what comes in now:

```
input  = born_senses · senses + (born_recurrent + learned_recurrent) · h_old + bias
h_new  = (1 - a) · h_old + a · tanh(input)          a = sigmoid(memory), one per neuron
out    = (born_actions + learned_actions) · h_new + action_bias
```

A small `a` makes a slow neuron that remembers, a large one makes a fast neuron. The 22 outputs are 6 moves,
10 hand actions, 5 sounds and the **expected future**: one number for how good the creature expects things to get.

Each of the three groups becomes probabilities by softmax, and one choice is drawn from each:

```
p(i) = exp(out_i / T) / sum exp(out_j / T)           T = the inherited "boldness"
```

High `T` means more random tries. `mind.outputs` keeps the 21 probabilities and the expected future for the viewer.

## Feeling and surprise (`learning.py`)

```
feeling r  = sum over needs of  "feels: need" · relief of that need
surprise d = r + patience · expected_now - expected_before
```

The weights are inherited, so evolution decides what feels good. A positive surprise means the last act led to
something better than expected.

## Learning

Each connection keeps a fading **trace** of its part in recent choices. When the surprise arrives, all connections
change together:

```
trace   = patience · trace_length · trace + part in this choice
learned = (1 - forgetting) · learned + rate · clip(surprise, -2, 2) · trace
learned is kept between -3 and 3
```

| Connection | Its part in this choice |
|---|---|
| neuron `h_j` -> action `i` | `(chosen_i - p_i) / T · h_j` |
| neuron `h_j` -> expected future | `h_j` |
| neuron `h_j` -> neuron `i` | `a_i · (1 - y_i²) · y_i · h_old_j`, with `y = tanh(input)` |

The first two are the usual actor-critic rule with eligibility traces. The third is a **three-factor rule**: the
activity on both sides, times one global surprise. It repeats activity that came before good surprises. It is not
the gradient of anything, because no error is sent back through the network. It can fail to help, and evolution can set its
rate near zero. Action and value connections share "learn rate, actions"; neuron connections use "learn rate, neurons".

Born weights never change in life, and learned weights start at zero and are never inherited. With
`Config.learning = False` the learned weights are set to exactly zero at every step.

## Order inside one step (`mind.tick`)

1. **Think.** Gives the new `h`, the new choice and `expected_now`.
2. **Learn.** Uses the feeling caused by the *previous* choice, the traces up to the previous choice, and `expected_now`.
3. **Remember.** Only now the new choice enters the traces.
4. **Copy.** Changes count from the next step on.

Learning before remembering matters: otherwise an act would get credit for a feeling that came before it. The
new choice is made with the weights from before this learning, so learning shows one step later.

In the first step of a life all traces are zero. That marks "no previous choice": surprise is set to 0 and nothing is learned.

Sleeping creatures learn by the same rule. There is no special sleep learning.

## Copying

A creature that is awake sees the nearest awake member of its own species within 6 cells, and what it did in the last step.

```
learned_actions_ij += copying · (seen_i - p_i) · h_j
```

This makes the seen act more likely in the state the *watcher* is in now. It copies the act, not its result, so a
bad habit spreads as easily as a good one. Ties between equally near neighbours are broken at random. Copying is off when
`Config.copying` or `Config.learning` is False.

## Known limits

- Step sizes are not divided by the number of neurons. With many active neurons, rates near the top of the range may
  overshoot; the limits on surprise and on learned weights stop a runaway, not a bad habit.
- Death teaches nothing: there is no step after it.
