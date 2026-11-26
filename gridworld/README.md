# Grid World Example

We need a few things to represent a general grid world:

- States $S$
- Actions $A$
- Rewards $R$
- Dynamics $p(s', r|s, a)$.

The dynamics can be hard-coded as a transition graph `dynamics[s][a][s'][r]`.

Our objective is to compute:

$$
    v_{k+1}(s) = \max_a \sum_{s',r} p (s',r|s,a)(r + \gamma v_k(s')).
$$

