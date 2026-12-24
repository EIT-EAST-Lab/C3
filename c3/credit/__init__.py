# -*- coding: utf-8 -*-
"""C3's credit assignment: from the returns of a rollout tree to one advantage per message.

`materialize.py` groups the messages of a tree by decision point, and `provider.py`
gives every message its credit: the mean return of the continuations below it minus
the mean of its siblings (leave-one-out, the paper's baseline). The credit variant
`reward_only`, which is C3 as the paper defines it, reads nothing else and has no
critic. `scoring.py` and `q_prompt.py` serve the two optional variants that add a
learned Q-critic, `value_assisted` and `value_only`.

`openrlhf/trainer/ppo_utils/experience_maker.py` calls the provider, standardizes the
credit within each question, and broadcasts it to the tokens of the message.
"""
